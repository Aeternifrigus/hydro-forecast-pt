"""Run three fixed seeds, aggregate matched forecasts and retain independent models."""
import argparse
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .neural import METHODS, compare, monthly_scores, run

SEEDS = (413, 414, 415)


def locations(folder):
    return [folder if seed == SEEDS[0] else folder/f"seed_{seed}" for seed in SEEDS]


def summarize(folder):
    paths = locations(folder)
    summaries = [pd.read_csv(p/"summary.csv", index_col=0).mean_nmae_pct.rename(str(seed))
                 for seed, p in zip(SEEDS, paths)]
    pd.concat(summaries, axis=1).to_csv(folder/"seed_scores.csv")
    keys = ["target", "issued", "due", "lead"]
    paired = [pd.read_csv(p/"paired.csv", parse_dates=["issued","due"]).set_index(keys, verify_integrity=True)
              for p in paths]
    if not all(p.observed.equals(paired[0].observed) for p in paired):
        raise ValueError("Mismatched test observations")
    combined = paired[0].copy()
    latest = []
    for method in METHODS:
        combined[method] = np.mean([p[method].to_numpy() for p in paired], axis=0)
        forecasts = [pd.read_csv(p/method/"forecast.csv").set_index(keys).forecast for p in paths]
        if not all(f.index.equals(forecasts[0].index) for f in forecasts):
            raise ValueError("Mismatched live forecasts")
        latest.append(pd.concat(forecasts, axis=1).mean(axis=1).rename(method))
    live = pd.concat(latest, axis=1)
    live["neural_mean"] = live.mean(axis=1)
    live.to_csv(folder/"forecast.csv")
    combined["neural_mean"] = combined[list(METHODS)].mean(axis=1)
    combined.to_csv(folder/"seed_averaged_predictions.csv")
    names = [c for c in combined if c != "observed"]
    scored = combined.reset_index()
    monthly = pd.concat([monthly_scores(scored.assign(forecast=scored[m])).assign(method=m)
                         for m in names], ignore_index=True)
    monthly.to_csv(folder/"seed_averaged_monthly.csv", index=False)
    for by, file in [(["target"], "seed_averaged_comparison"), (["target", "lead"], "seed_averaged_horizons")]:
        errors = combined[names].sub(combined.observed, axis=0).abs()
        pct = errors.groupby(level=by).sum().div(combined.observed.abs().groupby(level=by).sum(), axis=0)*100
        pct.to_csv(folder/f"{file}.csv")
        if file.endswith("comparison"):
            result = pd.DataFrame({"nmae_pct": pct.mean(), "passed": monthly.groupby("method")["pass"].sum()})
            result.to_csv(folder/"seed_averaged_summary.csv")
            print(result.sort_values("nmae_pct").round(3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("stack_zip", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(args.inputs, args.folder/"generation.csv")
    baseline = args.folder/"baseline.csv"
    with zipfile.ZipFile(args.stack_zip) as archive:
        baseline.write_bytes(archive.read("meta/predictions.csv"))
    table = pd.read_csv(args.inputs, index_col=0, parse_dates=True)
    for seed, directory in zip(SEEDS, locations(args.folder)):
        run(table, directory, seed)
        compare(directory, baseline)
    summarize(args.folder)


if __name__ == "__main__":
    main()
