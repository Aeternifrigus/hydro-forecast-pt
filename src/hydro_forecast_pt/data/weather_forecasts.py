"""
Archived weather forecasts, as they were issued, from open-meteo.com (no key).

For each valid day the archive holds the run made 1 to 7 days earlier. The weekly
models use these, never the weather that followed, so backtests see only what was
known at the time.
"""
import time

import pandas as pd
import requests

from ..constants import BASIN_WEATHER_POINTS

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
SOURCES = ["gfs_seamless", "ecmwf_ifs025"]
FIRST_DAY = "2024-01-29"  # rain is not archived before this
VARIABLES = {"rain": "precipitation", "temp": "temperature_2m"}


def _download(basin: str, source: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    lon, lat = BASIN_WEATHER_POINTS[basin]
    hourly = [f"{v}_previous_day{k}" for v in VARIABLES.values() for k in range(1, 8)]
    params = {"latitude": lat, "longitude": lon, "hourly": ",".join(hourly), "models": source,
              "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}", "timezone": "UTC"}
    for attempt in range(1, 6):
        try:
            response = requests.get(URL, params=params, timeout=90)
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(15 * attempt)  # the free service limits requests per minute
    table = pd.DataFrame(response.json()["hourly"])
    table.index = pd.to_datetime(table.pop("time"))
    return table.astype(float)


def next_week_forecast(issues: pd.DatetimeIndex) -> pd.DataFrame:
    """Rain total and mean temperature forecast on each Sunday for the seven days after it."""
    out = {}
    first, last = issues[0] + pd.Timedelta(days=1), issues[-1] + pd.Timedelta(days=7)
    for basin in BASIN_WEATHER_POINTS:
        parts = {name: [] for name in VARIABLES}
        for source in SOURCES:
            hourly = _download(basin, source, first, last)
            for name, variable in VARIABLES.items():
                days = pd.DataFrame({
                    # Day k after the issue, from the run made k days before it.
                    k: hourly[f"{variable}_previous_day{k}"].resample("D").mean()
                    .reindex(issues + pd.Timedelta(days=k)).to_numpy() for k in range(1, 8)
                }, index=issues)
                mean = days.mean(axis=1).where(days.notna().sum(axis=1) >= 6)
                parts[name].append(mean * 24 * 7 if name == "rain" else mean)
        for name, series in parts.items():
            out[f"{basin}_forecast_{name}"] = pd.concat(series, axis=1).mean(axis=1)
    return pd.DataFrame(out).rename_axis("week_end")
