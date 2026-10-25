"""Weather download, weekly totals and the snow model."""
import numpy as np
import pandas as pd
import pytest

from hydro_forecast_pt.data.weather_client import HOURLY, WeatherClient, to_weekly
from hydro_forecast_pt.snow_model import simulate


def test_daily_weather_converts_units_and_is_cached(tmp_path, monkeypatch):
    client, calls = WeatherClient(tmp_path), []

    def download(basin, start, end):
        calls.append(basin)
        hours = pd.date_range(start, end + pd.Timedelta(hours=23), freq="h")
        return pd.DataFrame(1.0, index=hours, columns=HOURLY)

    monkeypatch.setattr(client, "_download", download)
    daily = client.daily("inn", "2026-06-01", "2026-06-14")
    pd.testing.assert_frame_equal(daily, client.daily("inn", "2026-06-01", "2026-06-14"), check_freq=False)
    assert calls == ["inn"]
    first = daily.iloc[0]
    assert first["precipitation_mm"] == 24 and first["temperature_c"] == 1 and first["snow_depth_cm"] == 100
    assert first["snowfall_mm"] == pytest.approx(24 / 0.7)
    weekly = to_weekly(daily)
    assert list(weekly.index) == [pd.Timestamp("2026-06-07"), pd.Timestamp("2026-06-14")]
    assert weekly["precipitation_mm"].iloc[0] == 168 and weekly["temperature_c"].iloc[0] == 1


def test_snow_is_stored_in_winter_and_runs_off_in_spring():
    cold, warm = np.full(10, -5.0), np.full(5, 8.0)
    out = simulate(np.full(15, 20.0), np.concatenate([cold, warm]), np.concatenate([np.full(10, 20.0), np.zeros(5)]))
    assert out["bucket_snow_store"].iloc[9] == pytest.approx(200)
    assert out["bucket_snow_store"].iloc[-1] == 0
    assert out["bucket_total_runoff"].iloc[10] > out["bucket_total_runoff"].iloc[9]
