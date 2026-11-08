"""Past weather (ERA5) at one headwater point per basin, from open-meteo.com. No key needed."""
import time
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import requests

from ..constants import BASIN_WEATHER_POINTS, RAW_DATA

URL = "https://archive-api.open-meteo.com/v1/era5"
HOURLY = ["precipitation", "temperature_2m", "snowfall", "snow_depth", "shortwave_radiation"]


class WeatherClient:
    def __init__(self, cache_dir: Optional[Union[str, Path]] = None, timeout: int = 90):
        self.cache_dir = Path(cache_dir or RAW_DATA) / "weather"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    def _download(self, basin: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        lon, lat = BASIN_WEATHER_POINTS[basin]
        params = {"latitude": lat, "longitude": lon, "start_date": f"{start:%Y-%m-%d}",
                  "end_date": f"{end:%Y-%m-%d}", "hourly": ",".join(HOURLY), "timezone": "UTC"}
        for attempt in range(1, 6):
            try:
                response = requests.get(URL, params=params, timeout=self.timeout)
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(15 * attempt)  # the free service limits requests per minute
        hourly = pd.DataFrame(response.json()["hourly"])
        hourly.index = pd.to_datetime(hourly.pop("time"))
        return hourly.astype(float)

    def daily(self, basin: str, start, end) -> pd.DataFrame:
        """Daily weather from ``start`` to ``end``, both included."""
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        path = self.cache_dir / f"{basin}_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        days = self._download(basin, start, end).resample("D")
        daily = pd.DataFrame({
            "precipitation_mm": days["precipitation"].sum(min_count=20),
            "temperature_c": days["temperature_2m"].mean(),
            "snowfall_mm": days["snowfall"].sum(min_count=20) / 0.7,  # reported as cm of snow; 7 cm hold 10 mm of water
            "snow_depth_cm": days["snow_depth"].max() * 100,  # reported in m
            "solar_radiation_wm2": days["shortwave_radiation"].mean(),
        }).rename_axis("date")
        expected = pd.date_range(start, end)
        if not daily.index.equals(expected) or daily.iloc[:, :4].isna().any().any():
            raise ValueError(f"Incomplete ERA5 observations for {basin}")
        daily.to_parquet(path)
        return daily


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Totals of rain and snow, mean temperature and largest snow depth, per week ending Sunday."""
    return daily.resample("W-SUN").agg({
        "precipitation_mm": "sum", "snowfall_mm": "sum", "temperature_c": "mean", "snow_depth_cm": "max",
    }).rename_axis("week_end")
