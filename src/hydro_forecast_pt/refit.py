"""From-scratch comparison of multi-horizon models, with an earlier selection year."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .monthly_power import TARGETS, monthly_scores
from .neural import prepare, raw_inputs, calendar
from .availability import recovery_curve, zero_age, adjustment

SEEDS = (413, 414, 415)
# Width, dropout, recency half-life (weeks), optimization steps, loss.
CONFIGS = {
    "compact": (24, .20, 260, 100, "mae"),
    "recent": (48, .30, 78, 140, "mae"),
    "smooth": (32, .15, 156, 120, "huber"),
}


class Direct(nn.Module):
    """Learn corrections to a decaying persistence and seasonal baseline."""
    def __init__(self, size, width, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(width, 6))

    def forward(self, x, anchor):
        return anchor + .25*self.net(x)


def design(table, raw, cutoff):
    dates = table.index
    past, future, _, _, closures, ids, y, scale, pos = prepare(raw, dates, cutoff)
    # All dates in the seasonal fit and all labels precede the refit.
    now = np.empty((len(pos), 1))
    typical = np.empty_like(now)
    factor = np.ones((len(pos), 6))
    for j, t in enumerate(TARGETS):
        mask = ids.numpy() == j
        row = pos.numpy()[mask]
        obs = table[t]
        known = (dates < cutoff) & obs.notna()
        season = calendar(dates)
        beta = np.linalg.lstsq(season[known], obs[known].to_numpy(), rcond=None)[0]
        typical[mask, 0] = (season @ beta)[row]
        now[mask, 0] = obs.to_numpy()[row]
        if t != "ror_cf":
            duration = zero_age(obs).to_numpy()[row]
            for h in range(1, 7):
                factor[mask, h-1] = adjustment(duration, h, recovery_curve(table, t, cutoff, h))
    available = torch.tensor(np.isfinite(now[:, 0]))
    deviation = torch.tensor(np.nan_to_num(now-typical), dtype=torch.float32)/scale[:, None]
    leads = torch.arange(1, 7, dtype=torch.float32)
    anchor = future[:, :, 4] + deviation*torch.exp(-leads/2.5)
    x = torch.cat([past[:, -1], past[:, -4:].mean(1), past.mean(1), future[:, 0, 5:],
                   deviation, F.one_hot(ids, len(TARGETS)).float()], dim=1)
    multiplier = torch.tensor(factor, dtype=torch.float32)*(1-closures)
    train = available & torch.isfinite(y).any(1)
    return x, anchor, multiplier, y, ids, pos, scale, train


def fit(batch, name, seed):
    width, dropout, half_life, steps, loss = CONFIGS[name]
    torch.manual_seed(seed)
    x, anchor, multiplier, y, ids, pos, _, train = batch
    model = Direct(x.size(1), width, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0004)
    # Equal weight per site, exponential decay within a site.
    weights = torch.exp2((pos.float()-pos[train].max())/half_life)*train
    weights = weights/torch.bincount(ids, weights=weights)[ids]
    draws = torch.multinomial(weights, steps*128, replacement=True).reshape(steps, 128)
    for idx in draws:
        pred = model(x[idx], anchor[idx])*multiplier[idx]
        valid = torch.isfinite(y[idx])
        output, truth = pred[valid], y[idx][valid]
        objective = (F.l1_loss(output, truth) if loss == "mae" else
                     F.smooth_l1_loss(output, truth, beta=.1))
        opt.zero_grad()
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
    return model.eval()


@torch.no_grad()
def infer(model, batch, mask):
    x, anchor, multiplier, _, _, _, scale, _ = batch
    result = model(x[mask], anchor[mask]).clamp(0, 1.15)*multiplier[mask]*scale[mask, None]
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite forecasts")
    return result.numpy()


def fit_folds(table, folder):
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=True, parents=True)
    dates = table.index
    last = dates[-1]
    last_full = (last-pd.Timedelta(weeks=6)+pd.Timedelta(days=7)).to_period("M")-1
    test_start = (last_full-11).start_time
    raw = raw_inputs(table)
    parts = []
    for month in [*pd.period_range(last_full-23, last.to_period("M")-1, freq="M"), None]:
        cutoff = month.start_time if month else last+pd.Timedelta(days=1)
        batch = design(table, raw, cutoff)
        issues = dates[batch[5].numpy()]
        mask = torch.tensor(issues.to_period("M") == month if month else issues == last)
        selected = np.flatnonzero(mask.numpy())
        rows = []
        for i in selected:
            target = TARGETS[batch[4][i].item()]
            for h in range(1, 7):
                due = issues[i]+pd.Timedelta(weeks=h)
                rows.append((target, issues[i], due, h, table[target].get(due, np.nan)))
        frame = pd.DataFrame(rows, columns=["target","issued","due","lead","observed"])
        states = {}
        for name in CONFIGS:
            for seed in SEEDS:
                model = fit(batch, name, seed)
                key = f"{name}_{seed}"
                states[key] = model.state_dict()
                frame[key] = infer(model, batch, mask).ravel()
            frame[name] = frame[[f"{name}_{s}" for s in SEEDS]].mean(axis=1)
        tag = str(month or "current")
        torch.save(dict(states=states, cutoff=str(cutoff.date()), configs=CONFIGS), folder/f"{tag}.pt")
        frame["fold"] = tag
        parts.append(frame)
        print(tag, flush=True)
    predictions = pd.concat(parts, ignore_index=True)
    predictions.to_csv(folder/"folds.csv", index=False)
    return predictions, test_start


def select_weights(history, test_start):
    """Select once. Exclude every validation target that matures inside the test year."""
    validation = history.loc[(history.due < test_start) & history.observed.notna()]
    records = []
    for target in TARGETS:
        part = validation.loc[validation.target == target]
        errors = part[list(CONFIGS)].sub(part.observed, axis=0).abs()
        for lead in range(1, 7):
            sample = errors[part.lead == lead]
            if len(sample) < 30 or not np.isfinite(sample).all().all():
                raise ValueError(f"Insufficient calibration cases for {target}, lead {lead}")
            # Shrink each lead toward pooled target errors with 26 weeks of prior weight.
            mae = (sample.sum() + 26*errors.mean()) / (len(sample)+26)
            logits = -8 * (mae / max(mae.mean(), 1e-8) - 1)
            w = np.exp(logits - logits.max())
            records.append(dict(target=target, lead=lead, n=len(sample),
                                last_outcome=part.loc[part.lead == lead, "due"].max(),
                                **(w/w.sum()).to_dict()))
    return pd.DataFrame(records)


def mix(rows, weights):
    lookup = weights.set_index(["target", "lead"])[list(CONFIGS)]
    keys = pd.MultiIndex.from_frame(rows[["target", "lead"]])
    w = lookup.reindex(keys).to_numpy()
    values = (rows[list(CONFIGS)].to_numpy()*w).sum(axis=1)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid mixed predictions")
    return values


def compare(rows, test_start, reference, folder):
    weights = select_weights(rows, test_start)
    weights.to_csv(folder/"weights.csv", index=False)
    test_end = test_start + pd.DateOffset(years=1)
    test = rows[(rows.issued >= test_start) & (rows.issued < test_end)].copy()
    test["selected"] = mix(test, weights)
    current = rows.loc[rows.fold == "current"].copy()
    current["selected"] = mix(current, weights)
    current.drop(columns=["observed"]).to_csv(folder/"forecast.csv", index=False)
    keys = ["target", "issued", "due", "lead"]
    prior = pd.read_csv(reference, parse_dates=["issued", "due"])
    cols = ["neural_mean", "lstm", "ridge", "stack"]
    paired = test.merge(prior[keys + ["observed", *cols]], on=keys, how="outer",
                        validate="one_to_one", suffixes=("", "_reference"))
    if not np.allclose(paired.observed, paired.observed_reference):
        raise ValueError("Different outcomes or incomplete paired predictions")
    paired.drop(columns="observed_reference").to_csv(folder/"paired.csv", index=False)
    methods = [*cols, *CONFIGS, "selected"]
    if not np.isfinite(paired[methods].to_numpy()).all():
        raise ValueError("Missing or non-finite forecast")
    monthly = pd.concat([monthly_scores(paired.assign(forecast=paired[m])).assign(method=m)
                         for m in methods], ignore_index=True)
    if not monthly.complete.all() or len(monthly) != 60*len(methods):
        raise ValueError("Incomplete test period")
    monthly.to_csv(folder/"monthly.csv", index=False)
    errors = paired[methods].sub(paired.observed, axis=0).abs()
    errors.groupby(paired.target).mean().to_csv(folder/"mae.csv")
    for group, filename in [([paired.target, paired.lead], "horizons"), ([paired.target], "comparison")]:
        pct = errors.groupby(group).sum().div(paired.observed.abs().groupby(group).sum(), axis=0)*100
        pct.to_csv(folder/f"{filename}.csv")
    report = pd.DataFrame(dict(mean_nmae_pct=pct.mean(),
                               passed=monthly.groupby("method")["pass"].sum()))
    report.to_csv(folder/"summary.csv")
    print(report.round(3).to_string())
    # Sample contiguous eight-week blocks jointly across all sites and leads.
    delta = (errors.selected-errors.neural_mean).groupby([paired.issued, paired.target]).sum().unstack()
    volume = paired.observed.abs().groupby([paired.issued, paired.target]).sum().unstack()
    rng = np.random.default_rng(413)
    n = len(delta)
    starts = rng.integers(0, n, size=(3000, (n+7)//8))
    sample = ((starts[:, :, None]+np.arange(8)) % n).reshape(3000, -1)[:, :n]
    change = (delta.to_numpy()[sample].sum(1)/volume.to_numpy()[sample].sum(1)).mean(1)*100
    comparison = dict(test_start=str(test_start.date()), test_end_exclusive=str(test_end.date()),
                      cases=len(paired), seeds=SEEDS, configurations=CONFIGS,
                      change_points=float((pct.selected-pct.neural_mean).mean()),
                      block_interval_points=np.quantile(change, [.025, .975]).tolist())
    (folder/"experiment.json").write_text(json.dumps(comparison, indent=2))
    print(comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    rows, start = fit_folds(pd.read_csv(args.inputs, index_col=0, parse_dates=True), args.output)
    compare(rows, start, args.reference, args.output)
