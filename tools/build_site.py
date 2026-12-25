"""Write docs/data.js, the numbers behind the project page.

    python tools/build_site.py <release folder> <release tag>

The folder holds these files from one training release: generation.csv,
paired_forecasts.csv, forecasts.csv and monthly_scores.csv. Everything else comes
from the repository. Nothing is typed in by hand, so rerun this after a new release.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["ror_cf", "plant_amsteg", "plant_loetschen", "plant_rheinfelden", "plant_laufenburg"]
HISTORY_WEEKS = 26


def nmae(rows, column):
    """Total absolute error as a percentage of total output."""
    return round(100 * (rows[column] - rows.observed).abs().sum() / rows.observed.abs().sum(), 2)


def seasonal_skill():
    """Error cut against seasonal normals, from the table in the monitoring report."""
    text = (ROOT / "monitoring/latest_report.md").read_text(encoding="utf-8")
    section = text.split("## 1-6 weeks ahead")[1].split("###")[0]
    found = re.findall(r"^\| (\w+) \| \d+ \| [\d.]+ \| (-?[\d.]+) \|", section, re.M)
    return {target: float(skill) for target, skill in found}


def main(folder, tag):
    folder = Path(folder)
    paired = pd.read_csv(folder / "paired_forecasts.csv", parse_dates=["issued", "due"])
    ahead = pd.read_csv(folder / "forecasts.csv")
    monthly = pd.read_csv(folder / "monthly_scores.csv")
    weekly = pd.read_csv(folder / "generation.csv", index_col=0, parse_dates=True)
    models = pd.read_csv(ROOT / "experiments/direct_weekly/summary.csv", index_col=0)
    skill = seasonal_skill()

    targets = {}
    for t in TARGETS:
        rows = paired[paired.target == t]
        digits = 4 if t == "ror_cf" else 2
        test = {}
        for lead, part in rows.sort_values("due").groupby("lead"):
            test[int(lead)] = [[f"{r.due:%Y-%m-%d}", round(r.observed, digits), round(r.forecast, digits)]
                               for r in part.itertuples()]
        recent = weekly[t].dropna().tail(HISTORY_WEEKS)
        targets[t] = {
            "nmae": nmae(rows, "forecast"),
            "skill": skill[t],
            "by_lead": [nmae(part, "forecast") for _, part in rows.groupby("lead")],
            "test": test,
            "recent": [[f"{d:%Y-%m-%d}", round(v, digits)] for d, v in recent.items()],
            "ahead": [[r.week_end, *(round(v, digits) for v in (r.forecast, r.low, r.high))]
                      for r in ahead[ahead.target == t].itertuples()],
            "months": {r.month: round(r.nmae_pct, 1) for r in monthly[monthly.target == t].itertuples()},
        }
    gain = (1 - paired.groupby("target").new_mae.mean() / paired.groupby("target").old_mae.mean()) * 100
    data = {
        "release": tag,
        "issued": str(ahead.issued.iloc[0]),
        "cases": len(paired),
        "checks_passed": int(monthly["pass"].sum()),
        "checks": len(monthly),
        "gain_pct": round(gain.mean(), 2),
        "models": {name: round(row.mean_nmae_pct, 2) for name, row in models.iterrows()},
        "targets": targets,
    }
    out = ROOT / "docs/data.js"
    out.write_text("window.SITE_DATA = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n",
                   encoding="utf-8", newline="\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
