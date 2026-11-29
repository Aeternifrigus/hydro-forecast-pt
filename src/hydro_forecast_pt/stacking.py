"""Walk-forward MAE stacking of portable generation models."""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .monthly_power import TARGETS, forecast, monthly_scores, train

BASE = ["ridge", "squared", "huber"]
KEYS = ["target", "issued", "due", "lead"]
GRID = np.array([(a, b, 20-a-b) for a in range(21) for b in range(21-a)]) / 20


def residual_inputs(rows, scale):
    """Model shared seasonal bias, lead effects and disagreement with ridge."""
    angle = 2*np.pi*rows.due.dt.day_of_year.to_numpy()/365.25
    lead = (rows.lead.to_numpy()-3.5)/2.5
    ridge = rows.ridge.to_numpy()/scale
    return np.column_stack([np.ones(len(rows)), lead, np.sin(angle), np.cos(angle),
                            ridge-1, lead*(ridge-1), rows.huber.to_numpy()/scale-ridge,
                            rows.squared.to_numpy()/scale-ridge])


def fit_residual(rows):
    scale = max(float(rows.observed.abs().mean()), 1e-8)
    x = residual_inputs(rows, scale)
    y = (rows.observed - rows.ridge).to_numpy()/scale
    coef = np.zeros(x.shape[1])
    # Six leads often share a label. Regularize using effective weekly counts.
    penalty = np.diag([48, 96, 96, 96, 48, 96, 6, 6])
    for _ in range(8):
        error = np.abs(y-x@coef)
        w = np.minimum(1., max(float(np.median(error)), 1e-6)/np.maximum(error, 1e-8))
        coef = np.linalg.solve((x.T*w)@x + penalty, (x.T*w)@y)
    return dict(scale=scale, coef=coef, maximum=float(rows.observed.max()))


def corrected(meta, rows):
    values = np.zeros(len(rows))
    for target, model in meta["corrections"].items():
        mask = rows.target == target
        group = rows[mask]
        delta = residual_inputs(group, model["scale"]) @ model["coef"] * model["scale"]
        # Keep hard zero-output calls when the three models agree on shutdown.
        values[mask] = np.where(group[BASE].max(axis=1) == 0, 0.,
                                np.clip(group.ridge.to_numpy()+delta, 0, model["maximum"]))
    return values


def fit_meta(history, cutoff):
    """Fit convex weights by target and lead, shrinking toward pooled MAE."""
    past = history.loc[(history.due < cutoff) & history.observed.notna()]
    models, corrections = {}, {}
    for target in TARGETS:
        rows = past[past.target == target]
        x = rows[BASE].to_numpy()
        y = rows.observed.to_numpy()
        if len(rows) < 120 or not np.isfinite(x).all():
            raise ValueError(f"Insufficient paired history for {target}")
        corrections[target] = fit_residual(rows)
        errors = np.abs(x @ GRID.T - y[:, None])
        pooled = errors.mean(axis=0)
        for h in range(1, 7):
            subset = errors[rows.lead.to_numpy() == h]
            if len(subset) < 20:
                raise ValueError(f"Too few observations for {target} lead {h}")
            # 26 pseudo-observations stabilize noisy individual leads.
            loss = (subset.sum(axis=0) + 26 * pooled) / (len(subset) + 26)
            loss += 0.02 * pooled.mean() * ((GRID - 1/3)**2).sum(axis=1)
            models[target, h] = GRID[loss.argmin()].copy()
    return dict(cutoff_exclusive=str(cutoff.date()), last_label=str(past.due.max().date()),
                training_rows=len(past), weights=models, corrections=corrections)


def combine(meta, rows):
    weights = np.stack([meta["weights"][t, h] for t, h in zip(rows.target, rows.lead)])
    return (weights * rows[BASE].to_numpy()).sum(axis=1)


def predict_current(folder, table):
    """Load trusted local snapshots and reproduce the latest stacked forecasts."""
    frame = None
    for name in BASE:
        model = pickle.loads((folder / name / "current.pkl").read_bytes())
        values = forecast(model, table).set_index(["target", "lead"]).forecast
        if frame is None:
            frame = values.rename(name).to_frame()
        else:
            frame[name] = values
    frame = frame.reset_index()
    meta = pickle.loads((folder / "meta/current.pkl").read_bytes())
    frame["forecast"] = combine(meta, frame)
    frame["due"] = table.index[-1] + pd.to_timedelta(frame.lead * 7, unit="D")
    frame["corrected"] = corrected(meta, frame)
    return frame


def stack(folder, table):
    meta_dir = folder / "meta"
    meta_dir.mkdir(exist_ok=True)
    paired = None
    for name in BASE:
        data = pd.read_csv(folder / name / "predictions.csv", parse_dates=["issued", "due"])
        data = data.set_index(KEYS, verify_integrity=True).sort_index()
        if paired is None:
            paired = data.rename(columns={"forecast": name})
        elif not paired.observed.equals(data.observed):
            raise ValueError("Mismatched base model outcomes")
        else:
            paired[name] = data.forecast
    paired = paired.reset_index()
    if not np.isfinite(paired[BASE]).all().all():
        raise ValueError("Missing base predictions")
    periods = paired.issued.dt.to_period("M")
    first = periods.min() + 12
    parts = []
    for month in pd.period_range(first, periods.max(), freq="M"):
        meta = fit_meta(paired, month.start_time)
        rows = paired[periods == month].copy()
        rows["forecast"] = combine(meta, rows)
        rows["corrected"] = corrected(meta, rows)
        meta["scores"] = monthly_scores(rows).to_dict("records")
        meta["corrected_scores"] = monthly_scores(rows.assign(forecast=rows.corrected)).to_dict("records")
        (meta_dir / f"{month}.pkl").write_bytes(pickle.dumps(meta))
        parts.append(rows)
    current = fit_meta(paired, table.index[-1] + pd.Timedelta(days=1))
    (meta_dir / "current.pkl").write_bytes(pickle.dumps(current))
    predict_current(folder, table).to_csv(meta_dir / "forecast.csv", index=False)
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(meta_dir / "predictions.csv", index=False)
    monthly_scores(result.assign(forecast=result.corrected)).to_csv(meta_dir / "corrected_scores.csv", index=False)
    scores = monthly_scores(result)
    scores.to_csv(meta_dir / "monthly_scores.csv", index=False)
    selected = pd.period_range(first, periods=12, freq="M")
    checks = scores[scores.month.isin(selected.astype(str))]
    if len(checks) != 60 or not checks.complete.all():
        raise ValueError("Incomplete stack test window")
    tested = result[result.issued.dt.to_period("M").isin(selected)].copy()
    actual = tested.observed
    # Retrospective lower bound only. No observed values enter the combiner.
    tested["convex_floor"] = np.maximum(0, np.maximum(tested[BASE].min(axis=1)-actual,
                                                      actual-tested[BASE].max(axis=1)))
    for name in BASE + ["forecast", "corrected"]:
        tested[name] = (tested[name] - actual).abs()
    tested["observed"] = actual.abs()
    for keys, filename in [(["target"], "comparison"), (["target", "lead"], "horizons")]:
        errors = tested.groupby(keys)[BASE + ["forecast", "corrected", "convex_floor", "observed"]].sum()
        scores_pct = errors.div(errors.pop("observed"), axis=0) * 100
        scores_pct.to_csv(folder / f"{filename}.csv")
    return checks


def run(table, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name in BASE:
        train(table, folder / name, name, warmup_months=12)
    return stack(folder, table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checks = run(pd.read_csv(args.inputs, index_col=0, parse_dates=True), args.output)
    print(f"{checks['pass'].sum()} of {len(checks)} below 10%")
