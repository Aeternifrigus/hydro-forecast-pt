"""Offline checks for scraper-only ingestion. No network or model artifacts."""
import numpy as np
import pandas as pd
import pytest

from hydro_forecast_pt.constants import ROR_PLANTS
from hydro_forecast_pt.data import weekly_dataset as weekly
from hydro_forecast_pt.data.entsoe_client import parse_plants


def test_quarter_hour_coverage():
    points = {str(i): [12] for i in range(79)}
    period = {"resolution": "PT15M", "pointMap": points}
    payload = {"instanceList": [{
        "businessDimensionMap": {"GENERATION_UNIT": ROR_PLANTS["amsteg"]["unit"]},
        "curveData": {"periodList": [period]},
    }]}
    assert np.isnan(parse_plants(payload)["amsteg"])
    points["79"] = [12]
    assert parse_plants(payload)["amsteg"] == 12


@pytest.mark.parametrize("missing", [None, "amsteg", "national"])
def test_generation_requires_latest_measurements(monkeypatch, missing):
    end = pd.Timestamp("2026-03-16")
    days = pd.date_range(end - pd.Timedelta(days=14), periods=14)
    plants = pd.DataFrame(10., index=days, columns=list(ROR_PLANTS))
    if missing == "amsteg":
        plants.loc[days[-2:], "amsteg"] = np.nan
    monkeypatch.setattr(weekly, "update_plants", lambda *args: plants)

    class Client:
        def weekly_hydro(self, start, stop):
            values = [425., np.nan if missing == "national" else 850.]
            return pd.DataFrame({"hydro_run_of_river": values}, index=days[6::7])

    if missing:
        with pytest.raises(ValueError, match="Incomplete scraped"):
            weekly.generation_observations(Client(), end, None)
    else:
        table = weekly.generation_observations(Client(), end, None)
        assert table.shape == (2, 5)
        assert table.ror_cf.tolist() == [0.1, 0.2]


@pytest.mark.parametrize("missing", [False, True])
def test_weather_join_requires_recent_forecast(monkeypatch, missing):
    days = pd.date_range("2026-01-05", periods=84)
    weekly_index = days[6::7]
    observed = pd.DataFrame({"precipitation_mm": 1., "temperature_c": 4.,
                             "snow_depth_cm": 2., "snowfall_mm": 0.}, index=days)
    empty = observed.iloc[:0].rename_axis("date").reset_index().assign(basin_id="aare")
    monkeypatch.setattr(pd, "read_parquet", lambda path: empty)
    monkeypatch.setattr(weekly.WeatherClient, "daily", lambda *args: observed)
    forecasts = pd.DataFrame(1., index=weekly_index, columns=[
        f"{r}_forecast_{v}" for r in weekly.RIVER_GAUGES for v in ("rain", "temp")])
    if missing:
        forecasts.iloc[-1, 0] = np.nan
    monkeypatch.setattr(weekly, "update_forecasts", lambda *args: forecasts)
    power = pd.DataFrame({"ror_cf": 0.5}, index=weekly_index)
    if missing:
        with pytest.raises(ValueError, match="Open-Meteo"):
            weekly.attach_weather(power, "2026-03-30")
    else:
        result = weekly.attach_weather(power, "2026-03-30")
        assert result["inn_precipitation_mm"].eq(7).all()
        assert result["aare_forecast_temp"].eq(1).all()
