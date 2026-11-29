"""Reproduce the gradient benchmark from a weekly generation CSV."""
import argparse
from pathlib import Path

import pandas as pd

from .monthly_power import monthly_scores, train


def compare(folder, baseline):
    keys = ["target", "issued", "due", "lead"]
    def read(directory):
        frame = pd.read_csv(directory / "predictions.csv", parse_dates=["issued", "due"])
        return frame.set_index(keys, verify_integrity=True).sort_index()

    paired = read(baseline).rename(columns={"forecast": "ridge"})
    methods = ["ridge", "squared", "huber"]
    for method in methods[1:]:
        data = read(folder / method)
        if not data.observed.equals(paired.observed):
            raise ValueError("Unmatched predictions or observations")
        paired[method] = data.forecast
    paired = paired.reset_index()
    if paired[methods].isna().any().any():
        raise ValueError("Missing predictions")
    paired["blend"] = paired[methods].mean(axis=1)
    methods.append("blend")
    scores = pd.concat([monthly_scores(paired.assign(forecast=paired[m])).assign(method=m)
                        for m in methods], ignore_index=True)
    scores.to_csv(folder / "monthly.csv", index=False)
    complete = scores.groupby("month").complete.all()
    months = complete[complete].index[-12:]
    if len(months) != 12:
        raise ValueError("Fewer than 12 complete issue months")
    tested = paired[paired.issued.dt.strftime("%Y-%m").isin(months)].copy()
    tested.to_csv(folder / "paired.csv", index=False)
    for m in methods:
        tested[m] = (tested[m] - tested.observed).abs()
    tested["observed"] = tested.observed.abs()

    def summarize(keys):
        sums = tested.groupby(keys)[[*methods, "observed"]].sum()
        return 100 * sums[methods].div(sums.observed, axis=0)

    scores_by_target = summarize(["target"])
    scores_by_target.to_csv(folder / "comparison.csv")
    summarize(["target", "lead"]).to_csv(folder / "horizons.csv")
    print(scores_by_target.round(3))
    print("Equal-weight target mean", scores_by_target.mean().round(3))
    print("Checks below 10%", scores[scores.month.isin(months)].groupby("method")["pass"].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = pd.read_csv(args.inputs, index_col=0, parse_dates=True)
    for method in ("ridge", "squared", "huber"):
        train(table, args.output / method, method)
    compare(args.output, args.output / "ridge")


if __name__ == "__main__":
    main()
