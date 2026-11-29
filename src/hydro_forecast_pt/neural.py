"""Small multi-site neural experiments on strictly time-ordered weekly generation data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .constants import ROR_PLANTS, UPSTREAM_GAUGES
from .monthly_power import TARGETS, monthly_scores

METHODS = ("tft", "lstm", "water", "two_stage")
LOOKBACK, STEPS, WIDTH = 12, 160, 16


def calendar(dates):
    a = 2*np.pi*dates.day_of_year.to_numpy()/365.25
    return np.column_stack([np.ones(len(a)), np.sin(a), np.cos(a), np.sin(2*a), np.cos(2*a)])


def raw_inputs(table):
    if not table.index.equals(pd.date_range(table.index.min(), table.index.max(), freq="W-SUN")):
        raise ValueError("Expected uninterrupted Sunday index")
    inputs, closures = [], []
    for target in TARGETS:
        rivers = list(UPSTREAM_GAUGES) if target == "ror_cf" else ROR_PLANTS[target[6:]]["rivers"]
        y = table[target]
        gauges = [f"up_{s}" for r in rivers for s in UPSTREAM_GAUGES[r]]
        def mean(columns):
            return table.reindex(columns=columns).mean(axis=1)
        fields = [mean([f"{r}_{field}" for r in rivers]) for field in
                  ("precipitation_mm", "temperature_c", "bucket_snow_store", "bucket_total_runoff",
                   "forecast_rain", "forecast_temp", "snow_depth_cm")]
        features = [y, *fields, y.diff(), y.rolling(4, min_periods=2).mean(), y.shift(52),
                    table.ror_cf, mean(["gauge_"+r for r in rivers]), mean(gauges),
                    mean(["storage_swiss"]), y.eq(0).astype(float), y.notna().astype(float)]
        inputs.append(np.column_stack(features))
        closures.append(np.column_stack([table.get(f"shutdown_{target[6:]}_{h}", pd.Series(0., index=table.index))
                                         for h in range(1, 7)]))
    return np.stack(inputs), np.stack(closures)


def prepare(raw, dates, cutoff):
    """Fit scalers and seasonal normals inside the fold. Use only archived forward weather."""
    a, closures = raw
    known = dates < cutoff
    cal = calendar(dates)
    future_cal = np.stack([calendar(dates + pd.Timedelta(weeks=h)) for h in range(1, 7)], axis=1)
    batches = []
    for site, values in enumerate(a):
        y = values[:, 0]
        fit = known & np.isfinite(y)
        if fit.sum() < 80:
            raise ValueError("Too little generation history")
        scale = np.nanquantile(y[fit], .99)
        train_values = values[fit].copy()
        train_values[:, ~np.isfinite(train_values).any(axis=0)] = 0.
        mean = np.nanmean(train_values, axis=0)
        std = np.nanstd(train_values, axis=0)
        normalized = np.nan_to_num((values-mean)/np.maximum(std, 1e-5)).clip(-4, 4)
        history = np.column_stack([normalized, cal[:, 1:]])
        xs = np.lib.stride_tricks.sliding_window_view(history, LOOKBACK, axis=0).transpose(0, 2, 1)
        weather_known = known & np.isfinite(values[:, 1:3]).all(axis=1)
        climate = np.linalg.lstsq(cal[weather_known], values[weather_known, 1:3], rcond=None)[0]
        weather = future_cal @ climate
        weather[:, 0] = np.where(np.isfinite(values[:, 5:7]), values[:, 5:7], weather[:, 0])
        weather[:, :, 0] = weather[:, :, 0].clip(min=0)
        normal = future_cal @ np.linalg.lstsq(cal[fit], y[fit]/scale, rcond=None)[0]
        future = np.concatenate([future_cal[:, :, 1:], normal[:, :, None],
                                 (weather - mean[1:3])/np.maximum(std[1:3], .01)], axis=2)
        state = np.nan_to_num(values[:, 3:5]).clip(min=0)
        positions = np.arange(LOOKBACK-1, len(dates))
        due = positions[:, None] + np.arange(1, 7)
        labels = np.full(due.shape, np.nan)
        valid = due < known.sum()
        labels[valid] = y[due[valid]]/scale
        batches.append([xs, future[positions], weather[positions], state[positions], closures[site, positions],
                        np.full(len(positions), site), labels, np.full(len(positions), scale), positions])
    return tuple(torch.tensor(np.concatenate(col), dtype=torch.long if i in (5, 8) else torch.float32)
                 for i, col in enumerate(zip(*batches)))


class GatedResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.ELU(), nn.Dropout(.1),
                                 nn.Linear(width, 2*width), nn.GLU())
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x + self.net(x))


class Selection(nn.Module):
    """Input-dependent soft selection over separately embedded scalar features."""
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(size, WIDTH)*.2)
        self.bias = nn.Parameter(torch.zeros(size, WIDTH))
        self.select = nn.Linear(size+WIDTH, size)
        self.transform = GatedResidual(WIDTH)

    def forward(self, x, context):
        w = self.select(torch.cat([x, context.expand(-1, x.size(1), -1)], dim=-1)).softmax(-1)
        return self.transform((x*w) @ self.weight + w @ self.bias + context)


class TemporalFusion(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.past = Selection(size)
        self.future = Selection(7)
        self.encoder = nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.decoder = nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.enrich = GatedResidual(WIDTH)
        self.attend = nn.MultiheadAttention(WIDTH, 2, dropout=.1, batch_first=True)
        self.output = nn.Sequential(GatedResidual(WIDTH), nn.Linear(WIDTH, 1))
        self.register_buffer("mask", torch.triu(torch.ones(6, LOOKBACK+6, dtype=torch.bool), LOOKBACK+1))

    def forward(self, past, future, site):
        x, z = self.past(past, site), self.future(future, site)
        history, memory = self.encoder(x)
        decoded, _ = self.decoder(z, memory)
        seq = self.enrich(torch.cat([history+x, decoded+z], dim=1)+site)
        query = seq[:, -6:]
        context, _ = self.attend(query, seq, seq, attn_mask=self.mask, need_weights=False)
        return self.output(context+query).squeeze(-1)


class AttentionLSTM(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.lstm = nn.LSTM(size, WIDTH, batch_first=True)
        self.query = nn.Linear(7, WIDTH)
        self.output = nn.Sequential(nn.Linear(3*WIDTH, WIDTH), nn.SiLU(), nn.Dropout(.1), nn.Linear(WIDTH, 1))

    def forward(self, past, future, site):
        seq, _ = self.lstm(past)
        query = self.query(future) + site
        context = ((query @ seq.transpose(1, 2))/WIDTH**.5).softmax(-1) @ seq
        return self.output(torch.cat([context, query, seq[:, -1:].expand_as(query)], dim=-1)).squeeze(-1)


def water_step(snow, soil, rain, temp, params):
    """Snow and liquid stores in mm. Inflow equals storage change plus evaporation and outflow."""
    frozen = rain * torch.sigmoid(-temp)
    melt = torch.minimum(snow+frozen, temp.relu()*(1+28*params[:, 0]))
    available = soil + rain - frozen + melt
    evaporation = torch.minimum(available, temp.relu()*params[:, 1])
    runoff = (available-evaporation)*(.05+.85*params[:, 2])
    return snow+frozen-melt, available-evaporation-runoff, runoff


class WaterBalance(nn.Module):
    def __init__(self):
        super().__init__()
        self.parameters_net = nn.Linear(WIDTH, 4)
        self.power = nn.Sequential(nn.Linear(WIDTH+7+3, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))

    def forward(self, past, future, site, weather, state):
        params = self.parameters_net(site[:, 0]).sigmoid()
        snow, initial_flow = state.unbind(1)
        soil = initial_flow*(1+8*params[:, 3])
        flows = []
        for week in weather.unbind(1):
            snow, soil, flow = water_step(snow, soil, *week.unbind(1), params)
            flows.append(flow)
        x = torch.stack([torch.stack(flows, dim=1).log1p(), past[:, -1, 0:1].expand(-1, 6),
                         past[:, -1, 12:13].expand(-1, 6)], dim=-1)
        return self.power(torch.cat([site.expand(-1, 6, -1), future, x], dim=-1)).squeeze(-1)


class Network(nn.Module):
    def __init__(self, method, size):
        super().__init__()
        self.method = method
        self.site = nn.Embedding(len(TARGETS), WIDTH)
        self.power = (TemporalFusion(size) if method == "tft" else
                      WaterBalance() if method == "water" else AttentionLSTM(size))
        if method == "two_stage":
            self.outage = nn.Sequential(nn.Linear(2*size+len(TARGETS), 16), nn.SiLU(), nn.Linear(16, 6))

    def forward(self, past, future, weather, state, closures, ids):
        site = self.site(ids).unsqueeze(1)
        extra = (weather, state) if self.method == "water" else ()
        residual = self.power(past, future, site, *extra)
        power = future[:, :, 4] + .25*residual
        logits = None
        if self.method == "two_stage":
            logits = self.outage(torch.cat([past[:, -1], past.mean(1), F.one_hot(ids, len(TARGETS)).float()], 1))
        return power, logits


def fit(method, batch, steps=STEPS, seed=413):
    torch.manual_seed(seed)
    model = Network(method, batch[0].size(-1))
    optim = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.02)
    train = torch.where(torch.isfinite(batch[6]).any(1))[0]
    for _ in range(steps):
        sample = train[torch.randint(len(train), (96,))]
        power, logits = model(*(v[sample] for v in batch[:6]))
        y = batch[6][sample]
        valid = torch.isfinite(y)
        keep = valid if logits is None else valid & (y > 0)
        loss = F.smooth_l1_loss(power[keep], y[keep], beta=.05)
        if logits is not None:
            loss = loss + F.binary_cross_entropy_with_logits(logits[valid], (y[valid] == 0).float())
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optim.step()
    return model.eval()


@torch.no_grad()
def infer(model, batch, mask):
    power, logits = model(*(v[mask] for v in batch[:6]))
    probability = torch.zeros_like(power) if logits is None else logits.sigmoid()
    values = power.clamp(0, 1.15)*(1-probability)*(1-batch[4][mask])*batch[7][mask, None]
    if not torch.isfinite(values).all():
        raise ValueError("Invalid neural forecasts")
    return values.numpy(), probability.numpy()


def run(table, folder, seed=413):
    torch.set_num_threads(1)
    dates = table.index
    raw = raw_inputs(table)
    last = dates[-1]
    full = (last-pd.Timedelta(weeks=6)+pd.Timedelta(days=7)).to_period("M")-1
    periods = pd.period_range(full-11, last.to_period("M")-1, freq="M")
    results = {m: [] for m in METHODS}
    for month in [*periods, None]:
        cutoff = month.start_time if month else last+pd.Timedelta(days=1)
        batch = prepare(raw, dates, cutoff)
        issues = dates[batch[8].numpy()]
        mask = torch.tensor(issues.to_period("M") == month if month else issues == last)
        for method in METHODS:
            out = folder/method
            out.mkdir(parents=True, exist_ok=True)
            model = fit(method, batch, seed=seed)
            values, probability = infer(model, batch, mask)
            rows = []
            for i, (date, site) in enumerate(zip(issues[mask.numpy()], batch[5][mask].tolist())):
                target = TARGETS[site]
                for h in range(6):
                    due = date + pd.Timedelta(weeks=h+1)
                    rows.append((target, date, due, h+1, values[i,h], table[target].get(due, np.nan),
                                 probability[i,h] if method == "two_stage" else np.nan))
            frame = pd.DataFrame(rows, columns=["target","issued","due","lead","forecast","observed","zero_probability"])
            torch.save(dict(method=method, seed=seed, cutoff=str(cutoff.date()), state=model.state_dict()),
                       out / (f"{month}.pt" if month else "current.pt"))
            if month:
                results[method].append(frame)
            else:
                frame.to_csv(out/"forecast.csv", index=False)
        print("Finished", month or "current", flush=True)
    for method, frames in results.items():
        rows = pd.concat(frames, ignore_index=True)
        rows.to_csv(folder/method/"predictions.csv", index=False)
        monthly_scores(rows).to_csv(folder/method/"monthly_scores.csv", index=False)


def replay(path, table):
    """Reconstruct preprocessing from the original history and checkpoint cutoff."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    batch = prepare(raw_inputs(table), table.index, pd.Timestamp(saved["cutoff"]))
    model = Network(saved["method"], batch[0].size(-1))
    model.load_state_dict(saved["state"])
    mask = batch[8] == len(table)-1
    return infer(model.eval(), batch, mask)[0]


def compare(folder, baseline):
    keys = ["target", "issued", "due", "lead"]

    def read(path):
        return pd.read_csv(path, parse_dates=["issued", "due"]).set_index(keys, verify_integrity=True).sort_index()

    paired = read(baseline).rename(columns={"forecast": "stack"})
    for method in METHODS:
        data = read(folder/method/"predictions.csv")
        if not data.index.equals(paired.index) or not np.allclose(data.observed, paired.observed, equal_nan=True):
            raise ValueError(f"Unpaired forecast observations for {method}")
        paired[method] = data.forecast
    paired = paired.reset_index()
    methods = ["ridge", "squared", "huber", "stack", "corrected", *METHODS]
    if not np.isfinite(paired[methods]).all().all():
        raise ValueError("Missing or non-finite predictions")
    periods = paired.issued.dt.to_period("M")
    scored = paired.loc[periods < periods.min()+12].copy()
    if scored.observed.isna().any():
        raise ValueError("Incomplete test period")
    scored.to_csv(folder/"paired.csv", index=False)
    monthly = pd.concat([monthly_scores(scored.assign(forecast=scored[m])).assign(method=m)
                         for m in methods], ignore_index=True)
    if len(monthly) != 60*len(methods) or not monthly.complete.all():
        raise ValueError("Missing target-months")
    monthly.to_csv(folder/"monthly.csv", index=False)
    for m in methods:
        scored[m] = (scored[m]-scored.observed).abs()
    scored["observed"] = scored.observed.abs()
    for by, name in [(["target"], "comparison"), (["target", "lead"], "horizons")]:
        groups = scored.groupby(by)[methods+["observed"]].sum()
        pct = groups[methods].div(groups.observed, axis=0)*100
        pct.to_csv(folder/f"{name}.csv")
        if name == "comparison":
            summary = pd.DataFrame({"mean_nmae_pct": pct.mean(),
                                    "months_below_10": monthly.groupby("method")["pass"].sum()})
            summary.to_csv(folder/"summary.csv")
            print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--seed", type=int, default=413)
    args = parser.parse_args()
    run(pd.read_csv(args.inputs, index_col=0, parse_dates=True), args.output, args.seed)
    if args.baseline:
        compare(args.output, args.baseline)
