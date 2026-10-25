"""
Monthly walk-forward training.

For each test month, every candidate is fitted on data from before that month and
then forecasts the month. The candidate that counts as "the model" for a month is
chosen from results already known when the month began, so the reported scores
carry no selection bias. Interval widths are corrected the same way.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .forecasting import BLEND, TARGETS, TRAINED, TargetForecaster, interval_scale, widen
from .hourly import MODELS as HOURLY_MODELS
from .hourly import RIVERS, RiverForecaster

COLUMNS = ["target", "model", "lead", "issued", "due", "forecast", "low", "high"]
COVERAGE = 0.8


def code_version() -> str:
    """Fingerprint of the code that determines a fold's forecasts."""
    package = Path(__file__).parent
    files = [package / n for n in ("constants.py", "forecasting.py", "hourly.py", "snow_model.py")]
    files += sorted((package / "models").glob("*.py"))
    return hashlib.sha256(b"".join(f.read_bytes().replace(b"\r", b"") for f in files)).hexdigest()[:12]


def markdown(frame: pd.DataFrame, digits: int = 3) -> str:
    def cell(value):
        if isinstance(value, float):
            return "" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value)

    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def _weekly_fold(table: pd.DataFrame, target: str, fit_month: pd.Timestamp, stop: pd.Timestamp) -> pd.DataFrame:
    """Fit on weeks that ended before ``fit_month``; forecast from each week up to ``stop``."""
    issues = table.index[(table.index >= fit_month) & (table.index < stop)]
    model = TargetForecaster.fit(table, target, table.index[table.index < fit_month][-1])
    out = model.predict(table, issues)
    return out.rename(columns={"horizon": "lead", "week_end": "due"})[COLUMNS]


def _hourly_fold(flows: pd.DataFrame, river: str, fit_month: pd.Timestamp, stop: pd.Timestamp) -> pd.DataFrame:
    """Fit on hours before ``fit_month``; forecast from each measured hour up to ``stop``."""
    hours = flows.index[(flows.index >= fit_month) & (flows.index < stop)]
    model = RiverForecaster.fit(flows, river, fit_month - pd.Timedelta(hours=1))
    out = pd.concat([model.predict(flows, hours, n) for n in ["persistence", "same_as_yesterday", *HOURLY_MODELS]])
    return out.rename(columns={"measured": "issued", "hour": "due"})[COLUMNS]


@dataclass(frozen=True)
class Task:
    """One forecasting problem and how it is evaluated."""

    name: str
    targets: List[str]
    baseline: str  # skill is measured against this
    candidates: List[str]
    fold: Callable
    warmup_months: int = 3  # tested before the reported months, only to make selections
    first_month: Optional[str] = None  # use a fixed start instead of warmup_months
    selection_months: Optional[int] = None  # how far back selections look; None is everything


# A month holds only 4-5 weekly forecasts, so picking on recent months is mostly
# noise. This rule (trained models only, all history) was chosen on December 2024
# to November 2025, before being scored on later months.
WEEKLY = Task("weekly", TARGETS, "climatology", [*TRAINED, BLEND], _weekly_fold, first_month="2024-06-01")
HOURLY = Task(
    "hourly", RIVERS, "persistence", ["persistence", "same_as_yesterday", *HOURLY_MODELS], _hourly_fold,
    selection_months=3,
)


def months_to_test(task: Task, table: pd.DataFrame, report: int) -> Tuple[List[pd.Timestamp], List[pd.Timestamp]]:
    """All complete months to test, and the last ``report`` of them, which get reported."""
    this_month = table.index[-1].to_period("M").to_timestamp()
    reported = list(pd.date_range(end=this_month, periods=report + 1, freq="MS"))[:-1]
    earliest = reported[0] - pd.DateOffset(months=task.warmup_months)
    if task.first_month:
        earliest = min(earliest, pd.Timestamp(task.first_month))
    return list(pd.date_range(earliest, reported[-1], freq="MS")), reported


def run_folds(
    task: Task, table: pd.DataFrame, months: List[pd.Timestamp], reported: List[pd.Timestamp],
    cache: Path, jobs: int, rebuild: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Forecasts for every month, and for the reported months from models fitted once at their start."""
    folder = cache / code_version() / task.name  # new model code never reuses old results
    folder.mkdir(parents=True, exist_ok=True)
    paths = {m: folder / f"{m:%Y-%m}.parquet" for m in months}
    todo = [m for m in months if rebuild or not paths[m].exists()]
    first, stop = reported[0], reported[-1] + pd.offsets.MonthBegin(1)
    calls = [(t, m, m + pd.offsets.MonthBegin(1)) for m in todo for t in task.targets]
    calls += [(t, first, stop) for t in task.targets]
    parts = Parallel(n_jobs=jobs)(delayed(task.fold)(table, *call) for call in calls)
    for i, month in enumerate(todo):
        n = len(task.targets)
        pd.concat(parts[i * n:(i + 1) * n]).to_parquet(paths[month], index=False)
    monthly = pd.concat([pd.read_parquet(paths[m]) for m in months], ignore_index=True)
    frozen = pd.concat(parts[len(todo) * len(task.targets):], ignore_index=True)
    return tuple(_with_observations(f, table) for f in (monthly, frozen))


def _with_observations(predictions: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    observed = table[list(predictions["target"].unique())]
    observed = observed.where((observed > 0) | observed.columns.str.startswith("plant_")).stack().rename("observed").rename_axis(["due", "target"])
    out = predictions.merge(observed.reset_index(), on=["due", "target"], how="left")
    out["month"] = out["issued"].dt.to_period("M").dt.to_timestamp()
    return out.dropna(subset=["forecast", "observed"])


def choose(task: Task, history: pd.DataFrame, now: pd.Timestamp) -> Tuple[Dict[str, str], Dict[tuple, float]]:
    """Best model per target and interval corrections, using only outcomes known before ``now``."""
    recent = history[history["due"] < now]
    if task.selection_months:
        recent = recent[recent["month"] >= now - pd.DateOffset(months=task.selection_months)]
    error = (recent["forecast"] - recent["observed"]) ** 2
    mean = error.groupby([recent["target"], recent["model"]]).mean().unstack()
    best = mean[task.candidates].idxmin(axis=1).to_dict()
    margins = {}
    banded = recent[recent["low"].notna()]
    for key, f in banded.groupby(["target", "model", "lead"]):
        miss = np.maximum(f["low"] - f["observed"], f["observed"] - f["high"]) / interval_scale(f)
        if len(miss) >= 20:
            margins[key] = float(np.quantile(miss, min(1.0, COVERAGE * (1 + 1 / len(miss)))))
    return best, margins


def _summary(chosen: pd.DataFrame, baseline: pd.DataFrame, frozen: pd.DataFrame) -> dict:
    keys = ["lead", "issued"]
    joined = chosen.merge(baseline[[*keys, "forecast"]], on=keys, suffixes=("", "_base"))
    joined = joined.merge(frozen[[*keys, "forecast"]], on=keys, suffixes=("", "_frozen"))
    y = joined["observed"]

    def mse(column):
        return ((joined[column] - y) ** 2).mean()

    banded = joined[joined["low"].notna()]  # baselines have no interval

    def inside(low, high):
        return banded["observed"].between(banded[low], banded[high]).mean()

    return {
        "n": len(joined),
        "error_pct": (joined["forecast"] - y).abs().mean() / y.mean() * 100,
        "skill": 1 - mse("forecast") / mse("forecast_base"),
        "skill_never_retrained": 1 - mse("forecast_frozen") / mse("forecast_base"),
        "coverage_raw": inside("raw_low", "raw_high"),
        "coverage": inside("low", "high"),
    }


def evaluate(task: Task, monthly: pd.DataFrame, frozen: pd.DataFrame, reported: List[pd.Timestamp]):
    """Scores of the model that would have been live, per month and over all months."""
    live = []
    for month in reported:
        best, margins = choose(task, monthly, month)
        this = monthly[monthly["month"] == month]
        for target, name in best.items():
            rows = this[(this["target"] == target) & (this["model"] == name)]
            rows = rows.assign(raw_low=rows["low"], raw_high=rows["high"])
            live.append(widen(rows, margins, "lead"))
    live = pd.concat(live, ignore_index=True)

    def summarise(rows: pd.DataFrame) -> dict:
        target = rows["target"].iloc[0]
        window = rows["month"].unique()
        base = monthly[(monthly["target"] == target) & (monthly["model"] == task.baseline) & monthly["month"].isin(window)]
        old = frozen[(frozen["target"] == target) & frozen["month"].isin(window)]
        used = rows[["month", "model"]].drop_duplicates()
        return _summary(rows, base, old.merge(used, on=["month", "model"]))

    by_month = [
        {"target": t, "month": f"{m:%Y-%m}", "model": g["model"].iloc[0], **summarise(g)}
        for (t, m), g in live.groupby(["target", "month"], sort=False)
    ]
    overall = [{"target": t, **summarise(g)} for t, g in live.groupby("target", sort=False)]
    return pd.DataFrame(by_month), pd.DataFrame(overall)


def data_problems(task: Task, table: pd.DataFrame, max_age: pd.Timedelta, now: pd.Timestamp) -> List[str]:
    """Reasons not to deploy models trained on this table."""
    problems = []
    recent = table.loc[table.index[-1] - pd.Timedelta(days=90):, task.targets]
    for target in task.targets:
        last = table[target].last_valid_index()
        if last is None or now - last > max_age:
            problems.append(f"{task.name} {target}: latest value is {last}")
        if recent[target].isna().mean() > 0.10:
            problems.append(f"{task.name} {target}: over 10% missing in the last 90 days")
        # A plant can stand still for a week; a river cannot.
        if (table[target] < 0).any() or (not target.startswith("plant_") and (table[target] == 0).any()):
            problems.append(f"{task.name} {target}: zero or negative values")
        if recent[target].nunique() < 5:
            problems.append(f"{task.name} {target}: values are stuck")
    return problems
