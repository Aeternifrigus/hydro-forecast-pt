"""Portable monthly generation models. Use only inputs available by each issue week."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .boosting import fit_boosted, predict_boosted
from .availability import adjustment, recovery_curve, zero_age
from .data.operations import operational_features
from .constants import ROR_PLANTS, BASIN_WEATHER_POINTS

TARGETS = ["ror_cf", *["plant_" + p for p in ROR_PLANTS]]


def features(table, target):
    y = table[target]
    x = pd.DataFrame(index=table.index)
    phase = table.index.dayofyear * 2 * np.pi / 365.25
    for k in (1, 2, 3):
        x[f"sin{k}"] = np.sin(k * phase)
        x[f"cos{k}"] = np.cos(k * phase)
    x["current"] = y
    x["change"] = y.diff()
    x["zero_weeks"] = zero_age(y)
    for n in (4, 13):
        x[f"median{n}"] = y.rolling(n, min_periods=n // 2).median()
    x["annual"] = y.shift(52)
    x["national"] = table.ror_cf
    rivers = BASIN_WEATHER_POINTS if target == "ror_cf" else ROR_PLANTS[target[6:]]["rivers"]
    for r in rivers:
        for field in ("temperature_c", "precipitation_mm", "bucket_snow_store", "bucket_total_runoff",
                      "snow_depth_cm", "forecast_rain", "forecast_temp"):
            x[f"{r}_{field}"] = table[f"{r}_{field}"]
        x[f"{r}_rain4"] = table[f"{r}_precipitation_mm"].rolling(4).sum()
    if target.startswith("plant_"):
        for h in range(1, 7):
            key = f"shutdown_{target[6:]}_{h}"
            x[key] = table.get(key, 0.)
    return x.join(operational_features(table, target))


def fit(x, y, cutoff, lead):
    due = y.index + pd.Timedelta(weeks=lead)
    labels = y.shift(-lead)
    keep = (due < cutoff) & labels.notna() & y.notna()
    x = x.drop(columns=x.filter(like="shutdown_").columns)
    a = x.loc[keep].to_numpy()
    b = labels.loc[keep].to_numpy()
    if len(b) < 80:
        raise ValueError("Insufficient training history")
    centre = np.nanmean(a, axis=0)
    scale = np.nanstd(a, axis=0)
    scale[scale < 1e-8] = 1
    z = np.nan_to_num((a - centre) / scale).clip(-4, 4)
    z = np.column_stack([np.ones(len(z)), z])
    age = (cutoff - due[keep]).days.to_numpy()
    recency = np.exp2(-age / 1095)
    coef = np.zeros(z.shape[1])
    coef[0] = np.median(b)
    penalty = np.eye(len(coef)) * 40
    penalty[0, 0] = 0
    penalty[1:7, 1:7] *= 0.25
    # Iteratively reweighted ridge reduces the influence of extreme outage weeks.
    for _ in range(6):
        residual = np.abs(b - z @ coef)
        weights = recency / np.maximum(1, residual / max(np.median(residual), 1e-8))
        weighted = z.T * weights
        coef = np.linalg.solve(weighted @ z + penalty, weighted @ b)
    return dict(columns=list(x), lead=lead, centre=centre, scale=scale, coef=coef, maximum=float(b.max()),
                last_label=str(due[keep].max().date()), rows=len(b))


def predict(model, x):
    fraction = x[model["schedule"]].to_numpy() if model.get("schedule") else 0.
    if "columns" in model:
        x = x[model["columns"]]
    if "trees" in model:
        raw = predict_boosted(model, x)
    else:
        z = np.nan_to_num((x.to_numpy() - model["centre"]) / model["scale"]).clip(-4, 4)
        raw = np.clip(model["coef"][0] + z @ model["coef"][1:], 0, model["maximum"])
    # Model continued outages as a competing scenario. As the forecast horizon
    # increases, allow a higher chance of a return to service.
    duration = x["zero_weeks"].to_numpy()
    if "recovery" in model:
        return raw * adjustment(duration, model["lead"], model["recovery"]) * (1 - fraction)
    return raw * model["lead"] / (model["lead"] + duration)


def forecast(snapshot, table):
    """Predict all six leads at the last Sunday in a weekly input table."""
    rows = []
    for target, models in snapshot["models"].items():
        x = features(table, target).tail(1)
        for lead, model in models.items():
            rows.append((target, lead, predict(model, x)[0]))
    return pd.DataFrame(rows, columns=["target", "lead", "forecast"])


def monthly_scores(rows):
    data = rows.copy()
    data["month"] = data.issued.dt.strftime("%Y-%m")
    data["error"] = (data.forecast - data.observed).abs()
    data["magnitude"] = data.observed.abs()
    scores = data.groupby(["month", "target"]).agg(
        n=("error", "count"), mae=("error", "mean"), mean_abs=("magnitude", "mean")).reset_index()
    scores["nmae_pct"] = 100 * scores.mae / scores.mean_abs.replace(0, np.nan)
    scores["expected"] = scores.month.map(lambda m: len(pd.date_range(m + "-01", pd.Period(m).end_time, freq="W")) * 6)
    scores["complete"] = scores.n == scores.expected
    scores["pass"] = scores.complete & (scores.nmae_pct < 10)
    return scores


def train(table, folder, method="ridge", warmup_months=0):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if not table.index.equals(pd.date_range(table.index[0], table.index[-1], freq="W-SUN")):
        raise ValueError("Expected continuous weekly inputs")
    final = table.index[-1]
    last_full = (final - pd.Timedelta(weeks=6) + pd.Timedelta(days=7)).to_period("M") - 1
    months = pd.period_range(last_full - 11 - warmup_months, final.to_period("M") - 1, freq="M")
    inputs = {t: features(table, t) for t in TARGETS}
    predictions = []
    for period in [*months, None]:
        cutoff = period.start_time if period is not None else final + pd.Timedelta(days=1)
        snapshot = {"cutoff_exclusive": str(cutoff.date()), "models": {}, "scores": []}
        rows = []
        for t, x in inputs.items():
            models = snapshot["models"][t] = {}
            for h in range(1, 7):
                models[h] = (fit(x, table[t], cutoff, h) if method == "ridge"
                             else fit_boosted(x, table[t], cutoff, h, method))
                if t.startswith("plant_"):
                    models[h]["recovery"] = recovery_curve(table, t, cutoff, h)
                    models[h]["schedule"] = f"shutdown_{t[6:]}_{h}"
                if period is None:
                    continue
                issue = table.index[table.index.to_period("M") == period]
                due = issue + pd.Timedelta(weeks=h)
                rows.extend(zip([t]*len(issue), issue, due, [h]*len(issue),
                                predict(models[h], x.loc[issue]), table[t].reindex(due)))
        if rows:
            part = pd.DataFrame(rows, columns=["target", "issued", "due", "lead", "forecast", "observed"])
            predictions.append(part)
            snapshot["scores"] = monthly_scores(part).to_dict("records")
        path = folder / (f"{period}.pkl" if rows else "current.pkl")
        path.write_bytes(pickle.dumps(snapshot, protocol=5))
    all_rows = pd.concat(predictions, ignore_index=True)
    scores = monthly_scores(all_rows)
    scores.to_csv(folder / "monthly_scores.csv", index=False)
    all_rows.to_csv(folder / "predictions.csv", index=False)
    next_rows = forecast(snapshot, table)
    next_rows["due"] = final + pd.to_timedelta(next_rows.lead * 7, unit="D")
    next_rows.to_csv(folder / "forecast.csv", index=False)
    return scores
