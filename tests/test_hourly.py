"""2-3 hour forecasts: no look-ahead, correct alignment, and live API behaviour."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hydro_forecast_pt import api
from hydro_forecast_pt.constants import UPSTREAM_GAUGES
from hydro_forecast_pt.hourly import LEADS, RIVERS, HourlyBundle, RiverForecaster


@pytest.fixture(scope="module")
def flows():
    rng = np.random.default_rng(0)
    end = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h") - pd.Timedelta(hours=1)
    hours = pd.date_range(end=end, periods=900, freq="h")
    columns = RIVERS + [f"up_{s}" for gauges in UPSTREAM_GAUGES.values() for s in gauges]
    walk = np.exp(rng.normal(0, 0.05, (900, len(columns))).cumsum(axis=0)) * 100
    return pd.DataFrame(walk, index=hours, columns=columns)


@pytest.fixture(scope="module")
def bundle(flows):
    fitted = {r: RiverForecaster.fit(flows, r, flows.index[-1]) for r in RIVERS}
    return HourlyBundle(fitted, dict.fromkeys(RIVERS, "lightgbm"), [], "now", "", "")


@pytest.mark.parametrize("name", ["ridge", "lightgbm", "same_as_yesterday"])
def test_future_readings_change_nothing(flows, name):
    until = flows.index[800]
    changed = flows.copy()
    changed.loc[changed.index > until] *= 9
    a, b = (
        RiverForecaster.fit(f, "rhone", until).predict(f, pd.DatetimeIndex([until]), name)
        for f in (flows, changed)
    )
    pd.testing.assert_frame_equal(a, b)


def test_targets_are_the_hours_they_claim(flows):
    """A river that grows exactly 1% an hour must be forecast 2% and 3% higher."""
    steady = flows.copy()
    steady["inn"] = 10 * 1.01 ** np.arange(len(flows))
    out = RiverForecaster.fit(steady, "inn", flows.index[-1]).predict(steady, flows.index[-1:], "lightgbm")
    assert list(out["lead"]) == LEADS
    assert np.allclose(out["forecast"] / out["last"], [1.01**2, 1.01**3], rtol=1e-3)
    assert list(out["hour"] - out["measured"]) == [pd.Timedelta(hours=h) for h in LEADS]


@pytest.fixture
def client(flows, bundle, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "hourly_store", api.BundleStore(bundle.save(tmp_path / "hourly.joblib")))
    live = api.LiveFlows()
    live._client = type("Fake", (), {"recent_hourly": lambda self: flows.iloc[-216:]})()
    monkeypatch.setattr(api, "live_flows", live)
    monkeypatch.setattr(api, "limiter", api.RateLimiter())
    return TestClient(api.app, client=("127.0.0.1", 1))


def test_live_matches_the_model_on_a_short_history(client, flows, bundle):
    """Nine days of readings must give the same forecast as the full history."""
    body = client.get("/live/ticino").json()
    expected = bundle.predict(flows, "ticino")
    assert np.allclose([p["forecast"] for p in body["points"]], expected["forecast"])
    assert [p["lead_hours"] for p in body["points"]] == LEADS
    assert client.get("/live/danube").status_code == 404
    assert client.get("/live/inn?model=magic").status_code == 422


def test_live_refuses_missing_or_old_readings(client, flows, monkeypatch):
    def broken(self):
        raise ConnectionError

    api.live_flows._client = type("Broken", (), {"recent_hourly": broken})()
    assert client.get("/live/inn").status_code == 503
    old = flows.shift(freq="-10h")
    api.live_flows._client = type("Old", (), {"recent_hourly": lambda self: old})()
    assert client.get("/live/inn").status_code == 503
