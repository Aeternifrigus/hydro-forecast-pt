#!/usr/bin/env python
"""
Retraining: download, check, test month by month, retrain, version, deploy.

Run this by hand. The scheduled GitHub workflow runs train_generation.py instead,
and its generation.joblib is not read by the API.

    python retrain.py              # one full run
    python retrain.py --rollback   # return to the previous version
    python retrain.py --list

Finished test months are cached, so later runs only add the newest one.
They are rebuilt when the model code changes; --rebuild forces it.
"""
import argparse
import hashlib
import os
import sys
import time
from datetime import datetime
from importlib.metadata import version as package_version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hydro_forecast_pt import monthly as mt
from hydro_forecast_pt.data.river_client import RiverClient
from hydro_forecast_pt.data.weekly_dataset import build_weekly_dataset
from hydro_forecast_pt.forecasting import MODEL_PATH, ForecastBundle, TargetForecaster
from hydro_forecast_pt.hourly import HOURLY_PATH, HourlyBundle, RiverForecaster
from hydro_forecast_pt.mlops import monitor
from hydro_forecast_pt.mlops.registry import ModelRegistry
from hydro_forecast_pt.monthly import markdown

MONITORING = ROOT / "monitoring"


def fingerprint(table: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(table).to_numpy().tobytes()).hexdigest()[:16]


def code_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def bad_forecasts(name: str, frame: pd.DataFrame, past: pd.Series) -> list:
    """Forecasts must be finite and within a wide range of what has been observed."""
    value = frame["forecast"]
    if not np.isfinite(value).all() or value.min() < past.min() / 2 or value.max() > past.max() * 2:
        return [f"{name}: implausible forecast {value.round(2).tolist()}"]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--months", type=int, default=12, help="months to report")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--rebuild", action="store_true", help="ignore cached test months")
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)  # data paths are relative; a scheduler may start us anywhere
    registry = ModelRegistry()

    if args.rollback:
        print(f"Deployed version is now {registry.rollback()}")
        return
    if args.list:
        for v in registry.versions():
            print(v, "(deployed)" if v == registry.deployed() else "")
        return

    MONITORING.mkdir(exist_ok=True)
    (MONITORING / "alerts.txt").write_text("", encoding="utf-8")  # never report an old run's problems
    timings, clock = {}, time.perf_counter()

    def lap(step: str) -> None:
        nonlocal clock
        timings[step] = round(time.perf_counter() - clock, 1)
        print(f"{step}: {timings[step]} s", flush=True)
        clock = time.perf_counter()

    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    monday = (now - pd.Timedelta(days=4)).normalize()
    monday -= pd.Timedelta(days=monday.weekday())
    tables = {
        "weekly": build_weekly_dataset(f"{monday:%Y-%m-%d}"),
        "hourly": RiverClient().fetch_hourly("2022-01-01", now.floor("h")),
    }
    lap("Load data")

    problems = mt.data_problems(mt.WEEKLY, tables["weekly"], pd.Timedelta(days=14), now)
    problems += mt.data_problems(mt.HOURLY, tables["hourly"], pd.Timedelta(days=2), now)

    # Judge the deployed models on what happened since they were trained.
    log = MONITORING / "forecast_log.csv"
    live = []
    if MODEL_PATH.exists() and HOURLY_PATH.exists():
        try:
            live += monitor.review_weekly(log, tables["weekly"], joblib.load(MODEL_PATH).scores)
            live += monitor.review_hourly(joblib.load(HOURLY_PATH), tables["hourly"])
        except Exception as error:  # models saved by older code must not block a retrain
            print(f"Deployed models could not be reviewed: {error!r}")
    live, alerts = monitor.report(live)
    lap("Review live accuracy")

    results, picks = {}, {}
    for task in (mt.WEEKLY, mt.HOURLY):
        table = tables[task.name]
        months, reported = mt.months_to_test(task, table, args.months)
        monthly, frozen = mt.run_folds(
            task, table, months, reported, ROOT / "data/processed/monthly", args.jobs, args.rebuild
        )
        results[task.name] = mt.evaluate(task, monthly, frozen, reported)
        picks[task.name] = mt.choose(task, monthly, months[-1] + pd.offsets.MonthBegin(1))
        lap(f"Walk-forward test, {task.name}")

    weekly, hourly = tables["weekly"], tables["hourly"]
    pool = Parallel(n_jobs=args.jobs)
    fitted_weekly = pool(delayed(TargetForecaster.fit)(weekly, t, weekly.index[-1]) for t in mt.WEEKLY.targets)
    fitted_hourly = pool(delayed(RiverForecaster.fit)(hourly, r, hourly.index[-1]) for r in mt.HOURLY.targets)
    lap("Final training")

    version = registry.new_version(f"{datetime.now():%Y-%m-%d}")
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    weekly_bundle = ForecastBundle(
        table=weekly, forecasters=dict(zip(mt.WEEKLY.targets, fitted_weekly)), best=picks["weekly"][0],
        scores=results["weekly"][1].to_dict("records"), trained_at=stamp, version=version, margins=picks["weekly"][1],
    )
    hourly_bundle = HourlyBundle(
        forecasters=dict(zip(mt.HOURLY.targets, fitted_hourly)), best=picks["hourly"][0],
        scores=results["hourly"][1].to_dict("records"), trained_at=stamp,
        data_from=str(hourly.index[0]), data_to=str(hourly.index[-1]), version=version, margins=picks["hourly"][1],
    )
    forecasts = [weekly_bundle.predict(t) for t in mt.WEEKLY.targets]
    for t, frame in zip(mt.WEEKLY.targets, forecasts):
        problems += bad_forecasts(f"weekly {t}", frame, weekly[t])
    for r in mt.HOURLY.targets:
        problems += bad_forecasts(f"hourly {r}", hourly_bundle.predict(hourly, r), hourly[r])

    metadata = {
        "version": version, "trained_at": stamp, "code": code_fingerprint(), "problems": problems, "alerts": alerts,
        "packages": {p: package_version(p) for p in ("numpy", "pandas", "scikit-learn", "lightgbm")},
        "timings_seconds": timings,
        **{
            name: {
                "rows": len(tables[name]), "from": str(tables[name].index[0]), "to": str(tables[name].index[-1]),
                "data": fingerprint(tables[name]), "models": picks[name][0],
                "scores": results[name][1].to_dict("records"),
            } for name in tables
        },
    }
    folder = registry.register(version, weekly_bundle, hourly_bundle, metadata)

    sections = []
    for task, title in ((mt.WEEKLY, "1-6 weeks ahead"), (mt.HOURLY, "River flow 2-3 hours ahead")):
        by_month, overall = results[task.name]
        by_month.to_csv(folder / f"{task.name}_by_month.csv", index=False)
        skill = by_month.pivot(index="month", columns="target", values="skill")[task.targets].reset_index()
        used = by_month.pivot(index="month", columns="target", values="model")[task.targets].reset_index()
        sections.append(
            f"## {title}\n\nSkill is measured against {task.baseline}.\n\n{markdown(overall)}\n\n"
            f"### Skill by month\n\n{markdown(skill, 2)}\n\n### Model used each month\n\n{markdown(used)}\n"
        )
    status = "NOT DEPLOYED:\n\n" + "\n".join(f"- {p}" for p in problems) if problems else "Deployed: all checks passed."
    live_text = markdown(live, 1) if len(live) else "Nothing to compare yet."
    if alerts:
        live_text = "**Alerts:**\n\n" + "\n".join(f"- {a}" for a in alerts) + "\n\n" + live_text
    report = (
        f"# Retraining {version}\n\n{status}\n\n## Live accuracy since the last versions\n\n{live_text}\n\n## How to read the tests\n\n"
        "Each month was forecast by models trained only on earlier data, and the model used was\n"
        "chosen only from earlier results. skill_never_retrained uses the same model types fitted\n"
        "once, before the first test month. Coverage of the 80% range is shown before (coverage_raw)\n"
        "and after calibration.\n\n"
        "error_pct is the mean absolute error as a share of the mean observed value.\n\n" + "\n".join(sections)
    )
    (folder / "report.md").write_text(report, encoding="utf-8")
    (MONITORING / "latest_report.md").write_text(report, encoding="utf-8")
    (MONITORING / "alerts.txt").write_text("\n".join(problems + alerts), encoding="utf-8")
    lap("Save version")
    print("\n" + report)
    if problems:
        print(f"Version {version} saved but not deployed; {registry.deployed()} stays live.")
        sys.exit(1)
    registry.promote(version)
    monitor.record(log, pd.concat(forecasts), version, stamp)
    print(f"Version {version} is live. Report: {folder / 'report.md'}")


if __name__ == "__main__":
    main()
