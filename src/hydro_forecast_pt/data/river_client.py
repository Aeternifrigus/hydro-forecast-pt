"""
Observed river discharge (m3/s) from FOEN/BAFU gauges.

History comes from the public api.existenz.ch archive. Its read-only token is
published at https://api.existenz.ch for this use.
"""
import io
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import requests

from ..constants import RAW_DATA, RIVER_GAUGES, UPSTREAM_GAUGES

logger = logging.getLogger(__name__)

INFLUX_URL = "https://influx.konzept.space/api/v2/query"
DOCS_URL = "https://api.existenz.ch/"


class RiverClient:
    """Discharge of the project's rivers, and of gauges upstream."""

    def __init__(self, cache_dir: Optional[Union[str, Path]] = None, timeout: int = 90):
        self.cache_dir = Path(cache_dir or RAW_DATA) / "river_flow"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self._session = requests.Session()
        self._cached_token: Optional[str] = None
        self.stations = {gauge: river for river, gauge in RIVER_GAUGES.items()}
        self.upstream = {s: f"up_{s}" for stations in UPSTREAM_GAUGES.values() for s in stations}

    def _token(self) -> str:
        token = os.environ.get("EXISTENZ_INFLUX_TOKEN")
        if token:
            return token
        page = requests.get(DOCS_URL, timeout=self.timeout)
        page.raise_for_status()
        match = re.search(r"[A-Za-z0-9_-]{86}==", page.text)
        if not match:
            raise RuntimeError(f"No archive token on {DOCS_URL}; set EXISTENZ_INFLUX_TOKEN")
        return match.group(0)

    def _query(self, start: pd.Timestamp, end: pd.Timestamp, every: str, upstream: bool = False) -> pd.DataFrame:
        """Mean discharge per ``every`` interval (UTC), one column per river or gauge."""
        wanted = {**self.stations, **self.upstream} if upstream else self.stations
        stations = " or ".join(f'r.loc == "{s}"' for s in wanted)
        query = (
            f'from(bucket: "existenzApi") |> range(start: {start:%Y-%m-%dT%H:%M:%SZ}, '
            f"stop: {end:%Y-%m-%dT%H:%M:%SZ}) "
            f'|> filter(fn: (r) => r._measurement == "hydro" and r._field == "flow" and ({stations})) '
            f'|> aggregateWindow(every: {every}, fn: mean, createEmpty: false, timeSrc: "_start") '
            '|> keep(columns: ["_time", "_value", "loc"])'
        )
        for attempt in range(1, 4):
            try:
                if self._cached_token is None:
                    self._cached_token = self._token()
                response = self._session.post(
                    INFLUX_URL,
                    params={"org": "api.existenz.ch"},
                    headers={
                        "Authorization": f"Token {self._cached_token}",
                        "Content-Type": "application/vnd.flux",
                        "Accept": "application/csv",
                    },
                    data=query.encode(),
                    timeout=(5, self.timeout),
                )
                response.raise_for_status()
                break
            except requests.RequestException as error:
                if attempt == 3:
                    raise
                logger.warning("Gauge archive attempt %d failed: %s", attempt, error)
                time.sleep(attempt)
        if not response.text.strip():
            raise RuntimeError(f"No gauge data from {start} to {end}")
        raw = pd.read_csv(io.StringIO(response.text), dtype={"loc": str})
        raw["date"] = pd.to_datetime(raw["_time"]).dt.tz_localize(None)
        table = raw.pivot_table(index="date", columns="loc", values="_value")
        return table.rename(columns=wanted).reindex(columns=list(wanted.values()))

    def fetch_daily(self, start, end) -> pd.DataFrame:
        """Daily mean discharge, one column per river. ``end`` is exclusive."""
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        path = self.cache_dir / f"{start:%Y%m%d}_{end:%Y%m%d}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        daily = self._query(start, end, "1d")
        daily.to_parquet(path)
        return daily

    def upstream_daily(self, start, end) -> pd.DataFrame:
        """Refresh daily means for all gauges, bypassing older hourly cache entries."""
        return self._query(pd.Timestamp(start), pd.Timestamp(end), "1d", upstream=True)

    def fetch_hourly(self, start, end) -> pd.DataFrame:
        """Hourly mean discharge (UTC, labelled by start), rivers and upstream gauges."""
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        edges = [start, *pd.date_range(start, end, freq="QS", inclusive="neither"), end]
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
        parts = []
        for left, right in zip(edges, edges[1:]):
            path = self.cache_dir / f"hourly_upstream_{left:%Y%m%d}_{right:%Y%m%d}.parquet"
            if path.exists():
                parts.append(pd.read_parquet(path))
                continue
            part = self._query(left, right, "1h", upstream=True)
            if right < now - pd.Timedelta(days=2):
                part.to_parquet(path)
            parts.append(part)
        table = pd.concat(parts)
        return table[~table.index.duplicated()].asfreq("h")

    def recent_hourly(self, days: int = 9) -> pd.DataFrame:
        """Complete hours up to now, never cached."""
        end = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")
        return self._query(end - pd.Timedelta(days=days), end, "1h", upstream=True).asfreq("h")
