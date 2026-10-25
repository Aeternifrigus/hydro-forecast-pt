"""API tests on models fitted to random data."""
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hydro_forecast_pt import api
from hydro_forecast_pt.data.weekly_dataset import WEATHER_COLUMNS
from hydro_forecast_pt.forecasting import RIVERS, TARGETS, ForecastBundle, TargetForecaster


@pytest.fixture(scope="module")
def bundle():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-07", periods=120, freq="W-SUN", name="week_end")
    data = {t: rng.uniform(0.2, 0.6, 120) for t in TARGETS if not t.startswith("flow_")}
    for river in RIVERS:
        data[f"flow_{river}"] = rng.uniform(50, 500, 120)
        data.update({f"{river}_{c}": rng.uniform(0, 10, 120) for c in [*WEATHER_COLUMNS, "forecast_rain", "forecast_temp"]})
    table = pd.DataFrame(data, index=dates)
    best = dict.fromkeys(TARGETS, "ridge") | {"flow_rhine": "persistence"}
    return ForecastBundle(
        table=table, best=best, trained_at="first", scores=[{"target": "ror_cf", "coverage": np.nan}],
        forecasters={t: TargetForecaster.fit(table, t, dates[-1]) for t in TARGETS},
    )


@pytest.fixture
def client(bundle, tmp_path, monkeypatch):
    path = bundle.save(tmp_path / "current.joblib")
    monkeypatch.setattr(api, "store", api.BundleStore(path))
    monkeypatch.setattr(api, "limiter", api.RateLimiter())
    return TestClient(api.app, client=("127.0.0.1", 1))


def test_forecast_matches_the_model(client, bundle):
    body = client.get("/forecast/ror_cf").json()
    expected = bundle.predict("ror_cf")
    assert body["model"] == "ridge" and body["unit"] == "capacity_factor"
    assert [p["horizon_weeks"] for p in body["points"]] == [1, 2, 3, 4, 5, 6]
    assert np.allclose([p["forecast"] for p in body["points"]], expected["forecast"])
    assert all(p["low"] <= p["high"] for p in body["points"])


def test_all_targets_and_null_intervals(client):
    body = {f["target"]: f for f in client.get("/forecast").json()}
    assert list(body) == TARGETS
    assert body["flow_rhine"]["points"][0]["low"] is None
    assert client.get("/scores").json()[0]["coverage"] is None


@pytest.mark.parametrize("model", ["random_forest", "lightgbm", "blend", "climatology", "seasonal_persistence"])
def test_model_can_be_chosen(client, model):
    assert client.get("/forecast/flow_aare", params={"model": model}).json()["model"] == model


def test_errors(client, tmp_path, monkeypatch):
    assert client.get("/forecast/danube").status_code == 404
    assert client.get("/forecast/ror_cf?model=magic").status_code == 422
    monkeypatch.setattr(api, "store", api.BundleStore(tmp_path / "missing.joblib"))
    assert client.get("/health").status_code == 503


def test_retrain_is_picked_up_and_clears_the_cache(client, bundle):
    before = client.get("/forecast/flow_rhine").json()["points"][0]["forecast"]
    changed = ForecastBundle(
        table=bundle.table.assign(flow_rhine=bundle.table["flow_rhine"] * 2),
        forecasters=bundle.forecasters, best=bundle.best, trained_at="second",
    )
    path = changed.save(api.store.path)
    os.utime(path, ns=(1, 1))  # differs from the first file whatever the clock resolution
    after = client.get("/forecast/flow_rhine").json()["points"][0]["forecast"]
    assert after == pytest.approx(2 * before)
    assert client.get("/health").json()["trained_at"] == "second"


def test_key_is_required_once_set(client, monkeypatch):
    remote = TestClient(api.app, client=("10.0.0.9", 1))
    assert client.get("/health").status_code == 200
    assert remote.get("/health").status_code == 403
    monkeypatch.setenv("HYDRO_API_KEY", "secret")
    assert remote.get("/health").status_code == 401
    assert client.get("/health", headers={"X-API-Key": "wrong"}).status_code == 401
    assert remote.get("/health", headers={"X-API-Key": "secret"}).status_code == 200


def test_rate_limit_is_per_caller(client, monkeypatch):
    monkeypatch.setenv("HYDRO_RATE_LIMIT", "3")
    assert [client.get("/health").status_code for _ in range(4)] == [200, 200, 200, 429]
    assert TestClient(api.app, client=("::1", 1)).get("/health").status_code == 200
