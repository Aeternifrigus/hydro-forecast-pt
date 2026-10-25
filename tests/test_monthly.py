"""Monthly training: honest selection, calibration, checks, and the registry."""
import json

import numpy as np
import pandas as pd
import pytest

from hydro_forecast_pt import monthly as mt
from hydro_forecast_pt.forecasting import widen
from hydro_forecast_pt.mlops import monitor
from hydro_forecast_pt.mlops.registry import ModelRegistry


@pytest.fixture(scope="module")
def flows():
    rng = np.random.default_rng(0)
    hours = pd.date_range("2025-01-01", "2025-06-10", freq="h")
    walk = np.exp(rng.normal(0, 0.03, (len(hours), len(mt.RIVERS))).cumsum(axis=0) * 0.3) * 100
    return pd.DataFrame(walk, index=hours, columns=mt.RIVERS)


def test_fold_ignores_everything_from_the_test_month_on(flows):
    """Forecasts issued in the month's first hour cannot depend on any later hour."""
    month = pd.Timestamp("2025-05-01")
    changed = flows.copy()
    changed.loc[changed.index > month] *= 5
    a, b = (mt._hourly_fold(f, "aare", month, month + pd.Timedelta(hours=1)) for f in (flows, changed))
    pd.testing.assert_frame_equal(a, b)


def history(now):
    """'good' wins on results known before ``now``; 'late' wins only afterwards."""
    rows = []
    for i, due in enumerate(pd.date_range(now - pd.Timedelta(days=60), now + pd.Timedelta(days=60), freq="D")):
        past = due < now
        for model, error in (("good", 1 if past else 50), ("late", 10 if past else 0)):
            rows.append({"target": "aare", "model": model, "lead": 2, "due": due, "month": due.to_period("M").to_timestamp(),
                         "forecast": 100.0 + error, "observed": 100.0, "low": 99.0 + error, "high": 101.0 + error})
    return pd.DataFrame(rows)


def test_choice_and_calibration_use_only_known_results():
    now = pd.Timestamp("2025-05-01")
    task = mt.Task("t", ["aare"], "good", ["good", "late"], None)
    best, margins = mt.choose(task, history(now), now)
    assert best == {"aare": "good"}
    known = history(now)
    assert margins == mt.choose(task, known[known["due"] < now], now)[1]


def test_calibrated_range_reaches_target_coverage():
    rng = np.random.default_rng(1)
    observed = rng.normal(100, 10, 600)
    now = pd.Timestamp("2026-01-01")
    due = pd.date_range(end=now - pd.Timedelta(hours=1), periods=600, freq="h")
    f = pd.DataFrame({"target": "x", "model": "m", "lead": 1, "due": due, "month": due.to_period("M").to_timestamp(),
                      "forecast": 100.0, "observed": observed, "low": 98.0, "high": 102.0})
    margins = mt.choose(mt.Task("t", ["x"], "m", ["m"], None), f, now)[1]
    out = widen(f, margins, "lead")
    inside = (out["observed"] >= out["low"]) & (out["observed"] <= out["high"])
    assert inside.mean() == pytest.approx(0.8, abs=0.02)


def test_data_checks_catch_bad_tables(flows):
    now = flows.index[-1]
    day = pd.Timedelta(days=2)
    assert mt.data_problems(mt.HOURLY, flows, day, now) == []
    assert mt.data_problems(mt.HOURLY, flows, day, now + pd.Timedelta(days=5))
    assert mt.data_problems(mt.HOURLY, flows.assign(inn=5.0), day, now)
    gap = flows.copy()
    gap.iloc[-900:-10, 0] = np.nan
    assert mt.data_problems(mt.HOURLY, gap, day, now)


def test_registry_promotes_and_rolls_back(tmp_path):
    registry = ModelRegistry(tmp_path)
    for text in ("one", "two"):
        version = registry.new_version("2026-01-05")
        registry.register(version, text, text, {"version": version})
        registry.promote(version)
    assert registry.versions() == ["2026-01-05", "2026-01-05.2"]
    import joblib

    assert joblib.load(tmp_path / "current.joblib") == "two"
    assert registry.rollback() == "2026-01-05"
    assert joblib.load(tmp_path / "hourly.joblib") == "one"
    assert json.loads((tmp_path / "registry/deployed.json").read_text()) == ["2026-01-05"]
    with pytest.raises(ValueError):
        registry.rollback()


def test_monitoring_raises_an_alert_only_for_bad_live_errors(tmp_path):
    weeks = pd.date_range("2026-01-04", periods=20, freq="W-SUN", name="week_end")
    table = pd.DataFrame({"good": 100.0, "bad": 100.0}, index=weeks)
    log = tmp_path / "log.csv"
    for issued in weeks[8:18]:
        rows = pd.DataFrame({"target": ["good", "bad"], "model": "m", "issued": issued, "forecast": [101.0, 160.0],
                             "low": 0.0, "high": 200.0})
        monitor.record(log, pd.concat([rows.assign(horizon=h, week_end=issued + pd.Timedelta(weeks=h)) for h in (1, 2)]),
                       "v", "now")
    scores = [{"target": "good", "error_pct": 10.0}, {"target": "bad", "error_pct": 10.0}]
    frame, alerts = monitor.report(monitor.review_weekly(log, table, scores))
    assert dict(zip(frame["target"], frame["status"])) == {"good": "ok", "bad": "ALERT"}
    assert len(alerts) == 1 and "bad" in alerts[0]
    assert monitor.review_weekly(tmp_path / "none.csv", table, scores) == []


def test_registry_ignores_deleted_versions(tmp_path):
    registry = ModelRegistry(tmp_path)
    for version in ("a", "b", "c"):
        registry.register(version, version, version, {})
        registry.promote(version)
    (tmp_path / "registry/b/metadata.json").unlink()
    assert registry.rollback() == "a"
