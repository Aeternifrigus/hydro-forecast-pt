"""
Weekly table of real observations: generation, discharge, weather, weather forecasts.

River flow and weather start in 1991, plants in 2016 and national output in 2022.
Older data is stored in data/history; anything newer is downloaded.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import ROR_CAPACITY_MW, ROR_PLANTS, ROR_REPORTING_CHANGE, RIVER_GAUGES
from ..snow_model import simulate
from .entsoe_client import EntsoeClient
from .river_client import RiverClient
from .weather_client import WeatherClient, to_weekly
from .weather_forecasts import FIRST_DAY, next_week_forecast

HISTORY = Path(__file__).resolve().parents[3] / "data" / "history"
RECENT_START = "2022-01-03"  # a Monday; data/history ends the day before
WEATHER_COLUMNS = [
    "precipitation_mm", "temperature_c", "snow_depth_cm", "bucket_snow_store", "bucket_total_runoff",
]


def capacity_factor(generation_mw: pd.Series) -> pd.Series:
    """Scale each reporting period by its own fleet. The week spanning the change is NaN."""
    change = pd.Timestamp(ROR_REPORTING_CHANGE)
    week_end = generation_mw.index
    week_start = week_end - pd.Timedelta(days=6)
    capacity = np.where(week_start >= change, ROR_CAPACITY_MW["after"], ROR_CAPACITY_MW["before"])
    straddles = (week_start < change) & (week_end >= change)
    return (generation_mw / capacity).where(~straddles)


def weekly_mean(daily: pd.DataFrame, min_days: int) -> pd.DataFrame:
    groups = daily.resample("W-SUN")
    return groups.mean().where(groups.count() >= min_days).rename_axis("week_end")


def update_plants(client: EntsoeClient, end: pd.Timestamp, path: Path = HISTORY / "plants_daily.parquet"):
    """Add new days to the stored plant history. The last four weeks are fetched again."""
    stored = pd.read_parquet(path)
    start = min(stored.index[-1] + pd.Timedelta(days=1), end) - pd.Timedelta(days=28)
    daily = pd.concat([stored[stored.index < start], client.fetch_plants(start, end)])
    daily.to_parquet(path)
    return daily


def update_forecasts(issues: pd.DatetimeIndex, path: Path = HISTORY / "weather_forecasts.parquet"):
    """Add new Sundays to the stored weather forecasts. Stored ones never change."""
    issues = issues[issues >= pd.Timestamp(FIRST_DAY) - pd.Timedelta(days=1)]
    stored = pd.read_parquet(path) if path.exists() else None
    missing = issues if stored is None else issues.difference(stored.dropna().index)
    if len(missing):
        fresh = next_week_forecast(pd.date_range(missing[0], missing[-1], freq="W-SUN"))
        stored = fresh if stored is None else fresh.combine_first(stored)
        stored.rename_axis("week_end").to_parquet(path)
    return stored.reindex(issues)


def build_weekly_dataset(end: str) -> pd.DataFrame:
    """One row per week ending Sunday, up to the Monday ``end`` (exclusive)."""
    entsoe = EntsoeClient()
    flows = pd.concat([pd.read_parquet(HISTORY / "river_daily.parquet"), RiverClient().fetch_daily(RECENT_START, end)])
    table = weekly_mean(flows, 5).add_prefix("flow_")

    national = entsoe.weekly_hydro(RECENT_START, end)["hydro_run_of_river"]
    table["ror_mw"] = national
    table["ror_cf"] = capacity_factor(national)
    plants = update_plants(entsoe, pd.Timestamp(end))
    table = table.join(weekly_mean(plants[plants.index < end], 6)[list(ROR_PLANTS)].add_prefix("plant_"))

    weather = WeatherClient()
    old = pd.read_parquet(HISTORY / "weather_daily.parquet")
    last_day = pd.Timestamp(end) - pd.Timedelta(days=1)
    for basin in RIVER_GAUGES:
        before = old[old["basin_id"] == basin].drop(columns="basin_id").set_index("date")
        weekly = to_weekly(pd.concat([before, weather.daily(basin, RECENT_START, last_day)]))
        balance = simulate(weekly["precipitation_mm"], weekly["temperature_c"], weekly["snowfall_mm"])
        weekly = weekly.join(balance.set_index(weekly.index))
        table = table.join(weekly[WEATHER_COLUMNS].add_prefix(f"{basin}_"))
    return table.join(update_forecasts(table.index))
