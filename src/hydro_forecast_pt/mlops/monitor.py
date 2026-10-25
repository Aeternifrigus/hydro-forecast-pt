"""
Compare forecasts that were really issued with what then happened.

Every retraining adds its weekly forecasts to monitoring/forecast_log.csv. Once the
weeks have passed, their errors are compared with the errors expected from testing.
"""
from pathlib import Path
from typing import List, Tuple

import pandas as pd

ALERT_RATIO = 1.5  # alert when live errors exceed the tested ones by this factor
MIN_WEEKLY = 12  # forecasts needed before judging a weekly target
MIN_HOURLY = 48
RECENT = pd.Timedelta(weeks=12)
COLUMNS = ["made_at", "version", "target", "model", "horizon", "issued", "week_end", "forecast", "low", "high"]


def record(path: Path, forecasts: pd.DataFrame, version: str, made_at: str) -> None:
    """Append forecasts to the log. A log entry is never changed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = forecasts.assign(version=version, made_at=made_at)[COLUMNS]
    rows.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.6g")


def _judge(rows: pd.DataFrame, expected: dict, kind: str, minimum: int) -> List[dict]:
    out = []
    for target, f in rows.groupby("target"):
        error = (f["forecast"] - f["observed"]).abs().mean() / f["observed"].mean() * 100
        usual = expected.get(target)
        if len(f) < minimum or usual is None:
            status = "too few yet"
        else:
            status = "ALERT" if error > ALERT_RATIO * usual else "ok"
        out.append({"kind": kind, "target": target, "forecasts": len(f), "error_pct": error,
                    "tested_error_pct": usual, "status": status})
    return out


def review_weekly(path: Path, table: pd.DataFrame, scores: List[dict]) -> List[dict]:
    """Errors of logged forecasts whose week has since been observed."""
    if not path.exists():
        return []
    log = pd.read_csv(path, parse_dates=["issued", "week_end"])
    log = log[log["week_end"] > table.index[-1] - RECENT].drop_duplicates(["target", "horizon", "issued"], keep="last")
    observed = table[list(log["target"].unique())].stack().rename("observed").rename_axis(["week_end", "target"])
    known = log.merge(observed.reset_index(), on=["week_end", "target"])
    return _judge(known, {s["target"]: s["error_pct"] for s in scores}, "weekly", MIN_WEEKLY)


def review_hourly(bundle, flows: pd.DataFrame) -> List[dict]:
    """Errors of the deployed 2-3 hour models on hours measured after they were trained."""
    hours = flows.index[flows.index > pd.Timestamp(bundle.data_to)]
    if not len(hours):
        return []
    parts = []
    for river, forecaster in bundle.forecasters.items():
        f = forecaster.predict(flows, hours, bundle.best[river])
        parts.append(f.assign(observed=flows[river].reindex(f["hour"]).to_numpy()))
    rows = pd.concat(parts).dropna(subset=["forecast", "observed"])
    return _judge(rows, {s["target"]: s["error_pct"] for s in bundle.scores}, "hourly", MIN_HOURLY)


def report(rows: List[dict]) -> Tuple[pd.DataFrame, List[str]]:
    alerts = [f"{r['kind']} {r['target']}: live error {r['error_pct']:.1f}%, tested {r['tested_error_pct']:.1f}%"
              for r in rows if r["status"] == "ALERT"]
    return pd.DataFrame(rows), alerts
