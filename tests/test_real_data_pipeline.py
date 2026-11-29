"""Offline tests for the scraper client, weekly dataset and backtest."""
import numpy as np
import pandas as pd
import pytest

from hydro_forecast_pt.data import entsoe_client as ec
from hydro_forecast_pt.data import weather_forecasts as wf
from hydro_forecast_pt.data.weekly_dataset import WEATHER_COLUMNS, capacity_factor, update_plants
from hydro_forecast_pt.forecasting import RIVERS, TARGETS, TargetForecaster, next_week_weather


def payload(start, values, code="B11", resolution="PT60M"):
    return {"instanceList": [{
        "businessDimensionMap": {"PRODUCTION_TYPE": code},
        "curveData": {"periodList": [{
            "timeInterval": {"from": start, "to": start}, "resolution": resolution,
            "pointMap": {str(i): [v] for i, v in enumerate(values)},
        }]},
    }]}


def test_parse_generation_keeps_hydro_and_skips_missing():
    frame = ec.parse_generation(payload("2026-06-09T22:00:00Z", ["10.5", None, "12", "", "N/A", "-", []]))
    assert list(frame["hydro_run_of_river"]) == [10.5, 12.0]
    assert frame.index[1] == pd.Timestamp("2026-06-10T00:00:00Z")
    assert ec.parse_generation(payload("2026-06-09T22:00:00Z", ["1"], code="B16")).empty


class FakeScraper:
    failures = 1
    calls = 0

    def _post(self, endpoint, start, end):
        type(self).calls += 1
        if type(self).calls <= self.failures:
            raise TimeoutError("slow")
        hours = int((end - start).total_seconds() // 3600)
        body = payload(pd.Timestamp(start).isoformat(), ["100"] * hours)
        return type("Response", (), {"status_code": 200, "json": lambda self: body})()


def test_client_retries_caches_and_handles_clock_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "_load_scraper_class", lambda: FakeScraper)
    monkeypatch.setattr(ec.time, "sleep", lambda s: None)
    client = ec.EntsoeClient(cache_dir=tmp_path, workers=1)
    # Two weeks around the March 2024 clock change.
    weekly = client.weekly_hydro("2024-03-25", "2024-04-08")
    assert list(weekly.index) == [pd.Timestamp("2024-03-31"), pd.Timestamp("2024-04-07")]
    assert (weekly["hydro_run_of_river"] == 100).all()
    calls = FakeScraper.calls
    client.weekly_hydro("2024-03-25", "2024-04-08")
    assert FakeScraper.calls == calls


def test_capacity_factor_uses_each_reporting_period():
    dates = pd.to_datetime(["2024-12-29", "2025-01-05", "2025-01-12"])
    cf = capacity_factor(pd.Series([302.25, 900.0, 2125.0], index=dates))
    assert cf.iloc[0] == pytest.approx(0.5)
    assert np.isnan(cf.iloc[1])  # week contains the change
    assert cf.iloc[2] == pytest.approx(0.5)


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2022-01-09", periods=200, freq="W-SUN")
    data = {t: rng.uniform(0.2, 0.6, 200) for t in TARGETS if not t.startswith("flow_")}
    for river in RIVERS:
        data[f"flow_{river}"] = rng.uniform(50, 500, 200)
        for column in [*WEATHER_COLUMNS, "forecast_rain", "forecast_temp"]:
            data[f"{river}_{column}"] = rng.uniform(0, 10, 200)
    table = pd.DataFrame(data, index=pd.DatetimeIndex(dates, name="week_end"))
    table.loc[table.index < "2024-01-28", [f"{r}_forecast_{n}" for r in RIVERS for n in ("rain", "temp")]] = np.nan
    return table


@pytest.mark.parametrize("target", ["ror_cf", "flow_aare", "plant_amsteg"])
def test_forecasts_do_not_use_the_future(table, target):
    refit = table.index[180]
    issue = table.index[180:181]
    changed = table.copy()
    changed.iloc[181:] *= 7
    a, b = (TargetForecaster.fit(t, target, refit).predict(t, issue) for t in (table, changed))
    assert set(a["model"]) >= {"ridge", "random_forest", "lightgbm", "blend"}
    pd.testing.assert_frame_equal(a, b)


def test_forecast_rows_line_up_with_weeks(table):
    out = TargetForecaster.fit(table, "ror_cf", table.index[180]).predict(table, table.index[180:182])
    assert ((out["week_end"] - out["issued"]).dt.days == 7 * out["horizon"]).all()
    persistence = out[out["model"] == "persistence"]
    assert np.allclose(persistence["forecast"], table["ror_cf"].loc[persistence["issued"]])


def test_next_week_weather_uses_forecasts_once_archived(table):
    """From the first archived forecast on, the weather that really followed must not appear."""
    changed = table.copy()
    row = table.index[150]
    changed.loc[row + pd.Timedelta(weeks=1), "aare_precipitation_mm"] += 100
    a, b = (next_week_weather(t, "aare", table.index[140]).loc[row] for t in (table, changed))
    pd.testing.assert_series_equal(a, b)


def test_weather_forecast_takes_each_day_from_the_run_before_the_issue(monkeypatch):
    issue = pd.DatetimeIndex(["2026-06-07"])
    hours = pd.date_range("2026-06-08", periods=168, freq="h")
    lead = (hours.normalize() - issue[0]).days
    # Right answers are 1 mm an hour and 10 degrees; every other run holds 999.
    hourly = pd.DataFrame({
        f"{v}_previous_day{k}": np.where(lead == k, right, 999.0)
        for v, right in (("precipitation", 1.0), ("temperature_2m", 10.0)) for k in range(1, 8)
    }, index=hours)
    monkeypatch.setattr(wf, "_download", lambda *args: hourly)
    out = wf.next_week_forecast(issue).iloc[0]
    assert out["rhine_forecast_rain"] == pytest.approx(168) and out["inn_forecast_temp"] == pytest.approx(10)


def test_plants_are_parsed_and_merged(tmp_path):
    unit = payload("2026-06-09T22:00:00Z", ["10", "20"] * 12)
    unit["instanceList"][0]["businessDimensionMap"]["GENERATION_UNIT"] = "12W-0000000209-2"
    assert ec.parse_plants(unit)["amsteg"] == 15 and np.isnan(ec.parse_plants(unit)["laufenburg"])

    path = tmp_path / "plants.parquet"
    days = pd.date_range("2026-01-01", "2026-03-31", name="date")
    pd.DataFrame(1.0, index=days, columns=["amsteg"]).to_parquet(path)
    fake = type("Fake", (), {"fetch_plants": lambda self, a, b: pd.DataFrame(
        2.0, index=pd.date_range(a, b, inclusive="left", name="date"), columns=["amsteg"])})()
    merged = update_plants(fake, pd.Timestamp("2026-04-10"), path)
    assert merged.index.is_unique and len(merged) == 99
    assert merged["amsteg"].iloc[0] == 1 and (merged["amsteg"].loc["2026-03-04":] == 2).all()


def test_generation_only_forecaster(table):
    generation = table[["ror_cf", *[c for c in table if c.startswith("plant_")]]]
    issue = generation.index[180:181]
    model = TargetForecaster.fit(generation, "ror_cf", issue[0])
    predictions = model.predict(generation, issue)
    assert np.isfinite(predictions["forecast"]).all()
    assert set(predictions["horizon"]) == set(range(1, 7))
    changed = generation.copy()
    changed.iloc[181:] *= 10
    pd.testing.assert_frame_equal(predictions, model.predict(changed, issue))


def test_weather_generation_uses_only_archived_forecasts(table):
    from hydro_forecast_pt.forecasting import build_features

    inputs = table.drop(columns=[c for c in table if c.startswith("flow_")])
    issue = inputs.index[160]
    features = build_features(inputs, "ror_cf", issue)
    assert features["aare_next_temp"].iloc[:50].isna().all()
    assert features.loc[issue, "aare_next_temp"] == inputs.loc[issue, "aare_forecast_temp"]
    inputs.loc[inputs.index > issue] *= 5
    later = build_features(inputs, "ror_cf", issue)
    pd.testing.assert_frame_equal(features.loc[:issue], later.loc[:issue])
