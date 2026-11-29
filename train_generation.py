"""Weekly Swiss generation forecasts using Aeternus generation and Open-Meteo weather."""
import hashlib
import json
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hydro_forecast_pt import monthly as mt, monthly_power, stacking
from hydro_forecast_pt.generation import GenerationBundle, evaluate, paired, weights_at
from hydro_forecast_pt.constants import ROR_PLANTS
from hydro_forecast_pt.data.entsoe_client import EntsoeClient
from hydro_forecast_pt.data.operations import collect
from hydro_forecast_pt.data.weekly_dataset import HISTORY, attach_weather, generation_observations
from hydro_forecast_pt.forecasting import ForecastBundle, TargetForecaster

TASK = replace(mt.WEEKLY, name="generation", targets=["ror_cf", *[f"plant_{p}" for p in ROR_PLANTS]],
               candidates=[*mt.WEEKLY.candidates, "climatology", "persistence"])
OUT = ROOT / "models/generation"


def validate(table, end):
    problems = mt.data_problems(TASK, table, pd.Timedelta(days=14), end)
    if np.isinf(table.to_numpy()).any() or (table.count() < 104).any():
        problems.append("Invalid readings or fewer than two years of weekly observations")
    if problems:
        raise ValueError("\n".join(problems))


def main():
    now = pd.Timestamp.now(tz="UTC")
    end = now.tz_localize(None).normalize() - pd.Timedelta(days=4)
    end -= pd.Timedelta(days=end.weekday())
    OUT.mkdir(parents=True, exist_ok=True)
    history = OUT / "plants_daily.parquet"
    cached = ROOT / "data/raw/entsoe_generation" / history.name
    shutil.copyfile(cached if cached.exists() else HISTORY / history.name, history)
    client = EntsoeClient()
    table = generation_observations(client, end, history)
    validate(table, end)
    archive = OUT / "weather_forecasts.parquet"
    shutil.copyfile(HISTORY / archive.name, archive)
    weather = attach_weather(table, end, archive)
    weather, audit = collect(weather, end, client)
    (OUT / "outages.json").write_text(json.dumps(audit.pop("events", []), indent=2))
    print(audit, flush=True)
    (OUT / "sources.json").write_text(json.dumps(audit, indent=2))
    data = OUT / "generation.csv"
    weather.to_csv(data)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    print(f"Validated {len(table)} weeks through {table.index[-1]}, SHA256 {digest}", flush=True)

    with tempfile.TemporaryDirectory() as work:
        portable = Path(work)
        stack_checks = stacking.run(weather, portable)
        shutil.make_archive(str(OUT / "monthly_power"), "zip", portable / "ridge")
        shutil.make_archive(str(OUT / "stacking"), "zip", portable)
        stack_scores = pd.read_csv(portable / "comparison.csv")
        stack_scores.to_csv(OUT / "stack_comparison.csv", index=False)
    # Allow all six lead weeks to mature before qualifying a month.
    months, candidates = mt.months_to_test(TASK, table, 14)
    reported = [m for m in candidates if pd.date_range(
        m, m + pd.offsets.MonthEnd(0), freq="W-SUN")[-1] + pd.Timedelta(weeks=6) <= table.index[-1]][-12:]
    if len(reported) != 12:
        raise ValueError("Need twelve fully observed months")

    def fit(inputs, name):
        task = replace(TASK, name=name)
        monthly, _ = mt.run_folds(task, inputs, months, reported, ROOT / "data/processed", 2, rebuild=True)
        best, margins = mt.choose(task, monthly, end)
        models = {t: TargetForecaster.fit(inputs, t, inputs.index[-1]) for t in TASK.targets}
        return monthly, ForecastBundle(inputs, models, best, trained_at=now.isoformat(),
                                       version=digest[:16], margins=margins)

    original, power_bundle = fit(table, "generation")
    enhanced, weather_bundle = fit(weather, "weather_generation")
    frame = paired(original, enhanced)
    trials, scores, horizons = evaluate(frame, reported, weather)
    if len(horizons) != 6 * len(TASK.targets) or horizons.n.min() < 30:
        raise ValueError("Insufficient held-out data")
    trials.to_csv(OUT / "paired_forecasts.csv", index=False)
    horizons.to_csv(OUT / "horizons.csv", index=False)
    gain = scores.reduction_pct.mean()
    monthly = monthly_power.monthly_scores(trials)
    monthly.to_csv(OUT / "monthly_scores.csv", index=False)
    qualified = len(monthly) == 12 * len(TASK.targets) and monthly["pass"].all()
    passed = gain > 10 and scores.reduction_pct.min() >= 0 and qualified
    weights = {t: weights_at(frame[frame.target == t], end)[1] for t in TASK.targets}
    radii = {t: trials[trials.target == t].groupby("lead").new_mae.quantile(
        0.8, interpolation="higher").to_dict() for t in TASK.targets}
    bundle = GenerationBundle(power_bundle, weather_bundle, weights, radii)
    (OUT / "weights.json").write_text(json.dumps(weights, indent=2))
    forecasts = pd.concat([bundle.predict(t) for t in TASK.targets])
    if not np.isfinite(forecasts[["forecast", "low", "high"]]).all().all() or (forecasts.forecast < 0).any():
        raise ValueError("Invalid generation forecasts")
    forecasts.to_csv(OUT / "forecasts.csv", index=False)
    status = "Qualified" if passed else "Experimental"
    report = (
        f"# {status} Swiss generation model through {table.index[-1].date()}\n\n"
        f"Trained {now.isoformat()} with ENTSO-E via Aeternus and Open-Meteo.\n\n"
        f"Operational inputs {audit}\n\n"
        f"Weekly input SHA256 `{digest}`\n\n"
        f"Mean relative MAE reduction across five targets {gain:.3f}%. "
        "Qualification also requires over 10% reduction, no target regression and every ensemble target-month below 10% normalized MAE.\n\n"
        "Twelve-month paired walk-forward comparison with the generation-only selector. "
        "National MAE is in capacity-factor units and plant MAE in MW. "
        "Ranges use the 80th percentile of held-out absolute errors per horizon.\n\n"
        f"Ensemble monthly checks passed {monthly['pass'].sum()} of {len(monthly)}. See monthly_scores.csv.\n\n"
        f"Experimental weighted stack passed {stack_checks['pass'].sum()} of 60 monthly checks. "
        "Stacking results are separate from release qualification.\n\n"
        f"{mt.markdown(stack_scores, 3)}\n\n## Primary ensemble\n\n"
        f"{mt.markdown(scores, 5)}\n\n## By lead week\n\n{mt.markdown(horizons, 5)}\n"
    )
    joblib.dump(bundle, OUT / "generation.joblib", compress=3)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    (OUT / "status.txt").write_text(status)
    shutil.copyfile(history, cached)
    print(report)


if __name__ == "__main__":
    main()
