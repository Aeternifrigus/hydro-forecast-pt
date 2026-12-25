"""
ENTSO-E client backed by the Aeternus scraper.

The scraper is vendored in vendor/aeternus. It has no function for actual generation per
production type, so this module calls that endpoint through the scraper's own
``_post`` method and adds chunking, retries, parsing and a per-week disk cache.

Reporting break: from January 2025 the Swiss run-of-river series covers most of
the national fleet; before that it covers only ~600 MW of plants. The two
periods must not be compared in MW. See ``ROR_CAPACITY_MW``.

Hourly run-of-river values since 2025 are not hourly measurements: on 98% of days
they follow a smooth curve, with a step at local midnight, so they appear to be
filled in from daily figures. Use them for daily or weekly means only.
"""
import importlib
import logging
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from ..constants import RAW_DATA, ROR_PLANTS, ROR_REPORTING_FAULTS

logger = logging.getLogger(__name__)

GENERATION_ENDPOINT = "generation/actual/perType/generation"
PLANT_ENDPOINT = "generation/actual/perUnit"  # one day per request
LOCAL_TZ = "Europe/Zurich"
MAX_DAYS_PER_REQUEST = 7  # 31 days is rejected by the site

HYDRO_CODES = {
    "B10": "hydro_pumped_storage",
    "B11": "hydro_run_of_river",
    "B12": "hydro_reservoir",
}

DateLike = Union[str, pd.Timestamp]


def _load_scraper_class():
    """Import ``Scraper`` from vendor/aeternus, or from AETERNUS_SCRAPER_DIR."""
    default = Path(__file__).resolve().parents[3] / "vendor" / "aeternus"
    root = Path(os.environ.get("AETERNUS_SCRAPER_DIR", default))
    if not (root / "scraper" / "scraper.py").exists():
        raise FileNotFoundError(
            f"Aeternus scraper not found in {root}. Set AETERNUS_SCRAPER_DIR to the "
            "folder that contains scraper/scraper.py."
        )
    if str(root) not in sys.path:
        sys.path.append(str(root))
    return importlib.import_module("scraper.scraper").Scraper


def parse_generation(payload: dict) -> pd.DataFrame:
    """Convert a scraper response to an UTC-indexed frame, one column per hydro type."""
    series = {}
    for instance in payload.get("instanceList", []):
        name = HYDRO_CODES.get(instance["businessDimensionMap"].get("PRODUCTION_TYPE"))
        if name is None:
            continue
        for period in instance["curveData"]["periodList"]:
            start = pd.Timestamp(period["timeInterval"]["from"])
            step = pd.Timedelta(period["resolution"])
            for index, values in period["pointMap"].items():
                # Hours not yet published come back as null, blank or a text marker.
                try:
                    value = float(values[0])
                except (TypeError, ValueError, IndexError):
                    continue
                if math.isfinite(value):
                    series.setdefault(name, {})[start + int(index) * step] = value
    frame = pd.DataFrame(series, columns=list(HYDRO_CODES.values()), dtype=float)
    frame.index = pd.DatetimeIndex(frame.index, name="datetime")
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    return frame.sort_index()


def parse_plants(payload: dict) -> pd.Series:
    """Mean MW of each run-of-river plant over the response. Under 20 hours gives NaN."""
    names = {plant["unit"]: name for name, plant in ROR_PLANTS.items()}
    means = dict.fromkeys(ROR_PLANTS, float("nan"))
    for instance in payload.get("instanceList", []):
        name = names.get(instance["businessDimensionMap"].get("GENERATION_UNIT"))
        if name is None:
            continue
        values = []
        hours = 0.0
        for period in instance["curveData"]["periodList"]:
            duration = pd.Timedelta(period["resolution"]) / pd.Timedelta(hours=1)
            for point in period["pointMap"].values():
                try:
                    value = float(point[0])
                    if math.isfinite(value):
                        values.append(value * duration)
                        hours += duration
                except (TypeError, ValueError, IndexError):
                    continue
        if hours >= 20:
            means[name] = sum(values) / hours
    return pd.Series(means, dtype=float)


class EntsoeClient:
    """Swiss hydro generation from the ENTSO-E transparency site."""

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        workers: int = 3,
        retries: int = 4,
    ):
        root = Path(cache_dir or RAW_DATA)
        self.cache_dir = root / "entsoe_generation"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.retries = retries
        self._scraper_class = _load_scraper_class()
        self._local = threading.local()

    def _request(self, start: pd.Timestamp, end: pd.Timestamp, endpoint: str = GENERATION_ENDPOINT) -> dict:
        for attempt in range(1, self.retries + 1):
            try:
                if not hasattr(self._local, "scraper"):
                    self._local.scraper = self._scraper_class()
                response = self._local.scraper._post(
                    endpoint, start.to_pydatetime(), end.to_pydatetime()
                )
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code}")
                return response.json()
            except Exception as error:
                self._local.__dict__.pop("scraper", None)
                if attempt == self.retries:
                    raise RuntimeError(f"ENTSO-E request for {start} failed: {error}") from error
                logger.warning("ENTSO-E %s attempt %d failed: %s", start.date(), attempt, error)
                time.sleep(2 * attempt)

    def _week(self, monday: pd.Timestamp) -> pd.DataFrame:
        """One Monday-Sunday week in Swiss local time."""
        end = monday + pd.DateOffset(days=MAX_DAYS_PER_REQUEST)
        path = self.cache_dir / f"{monday:%Y-%m-%d}.parquet"
        # Recent weeks are still being revised, so they are always fetched again.
        settled_at = end + pd.Timedelta(weeks=4)
        settled = settled_at < pd.Timestamp.now(tz=LOCAL_TZ)
        # A file saved before the week settled may be incomplete, so it is not reused.
        if settled and path.exists() and path.stat().st_mtime >= settled_at.timestamp():
            return pd.read_parquet(path)
        frame = parse_generation(self._request(monday.tz_convert("UTC"), end.tz_convert("UTC")))
        if settled and not frame.empty:
            frame.to_parquet(path)
        return frame

    def fetch_plants(self, start: DateLike, end: DateLike) -> pd.DataFrame:
        """Daily mean MW per run-of-river plant, from ``start`` to before ``end`` (Swiss days)."""
        days = pd.date_range(start, end, inclusive="left", name="date")

        def one(day: pd.Timestamp) -> pd.Series:
            edges = [(day + pd.Timedelta(days=n)).tz_localize(LOCAL_TZ).tz_convert("UTC") for n in (0, 1)]
            return parse_plants(self._request(*edges, PLANT_ENDPOINT))

        with ThreadPoolExecutor(self.workers) as pool:
            return pd.DataFrame(list(pool.map(one, days)), index=days, columns=list(ROR_PLANTS))

    def fetch_hydro(self, start: DateLike, end: DateLike) -> pd.DataFrame:
        """Hourly MW per hydro type for every full week from ``start`` to before ``end``."""
        first = pd.Timestamp(start).normalize()
        first -= pd.Timedelta(days=first.weekday())
        mondays = pd.date_range(first, pd.Timestamp(end), freq="7D", inclusive="left")
        mondays = [day.tz_localize(LOCAL_TZ) for day in mondays]
        with ThreadPoolExecutor(self.workers) as pool:
            frames: List[pd.DataFrame] = list(pool.map(self._week, mondays))
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            raise RuntimeError("ENTSO-E returned no hydro generation")
        combined = pd.concat(frames)
        combined = combined[~combined.index.duplicated()].sort_index()
        for first_hour, last_hour in ROR_REPORTING_FAULTS:
            hours = combined.index
            faulty = (hours >= pd.Timestamp(first_hour, tz="UTC")) & (hours < pd.Timestamp(last_hour, tz="UTC"))
            combined.loc[faulty, "hydro_run_of_river"] = float("nan")
        return combined

    def weekly_hydro(self, start: DateLike, end: DateLike, min_hours: int = 144) -> pd.DataFrame:
        """Weekly mean MW, indexed by Sunday. Weeks under ``min_hours`` are NaN."""
        hourly = self.fetch_hydro(start, end)
        hourly.index = hourly.index.tz_convert(LOCAL_TZ).tz_localize(None)
        # Collapse any 15-minute data, and the repeated autumn hour, to one value per hour.
        hourly = hourly.groupby(hourly.index.floor("h")).mean()
        groups = hourly.resample("W-SUN")
        weekly = groups.mean().where(groups.count() >= min_hours)
        weekly.index.name = "week_end"
        return weekly
