"""
HTTP API for the weekly forecasts.

    python -m uvicorn hydro_forecast_pt.api:app --app-dir src --port 8000

/forecast: 1-6 weeks ahead, from models/current.joblib.
/live: 2 and 3 hours ahead, from models/hourly.joblib and gauge
readings downloaded at request time, at most once every LIVE_SECONDS.

Set HYDRO_API_KEY to open the API to other machines; callers then send it in the
X-API-Key header. Without it, only this machine is answered. Each caller may make
HYDRO_RATE_LIMIT requests a minute (default 300).

A retrain is picked up on the next request, without a restart.
"""
import hmac
import math
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .data.river_client import RiverClient
from .forecasting import MODEL_PATH, TARGETS, ForecastBundle
from .hourly import HOURLY_PATH, RIVERS, HourlyBundle

LIVE_SECONDS = 300
MAX_READING_AGE_HOURS = 6


class Point(BaseModel):
    horizon_weeks: int
    week_end: str
    forecast: float
    low: Optional[float]  # 10% quantile; null for models without intervals
    high: Optional[float]  # 90% quantile


class Forecast(BaseModel):
    target: str
    unit: str
    model: str
    issued: str
    points: List[Point]


class LivePoint(BaseModel):
    lead_hours: int
    hour_start_utc: str
    forecast: float
    low: Optional[float]
    high: Optional[float]


class LiveForecast(BaseModel):
    river: str
    unit: str = "m3/s"
    model: str
    last_measured_hour_utc: str
    last_measured: float
    points: List[LivePoint]


@dataclass
class Loaded:
    """A bundle and its computed forecasts, which stay valid until the next retrain."""

    bundle: Union[ForecastBundle, HourlyBundle]
    forecasts: Dict[Tuple[str, str], Forecast] = field(default_factory=dict)


class BundleStore:
    """Holds the loaded models and reloads them when the file changes."""

    def __init__(self, path: Path, script: str = "retrain.py"):
        self.path = path
        self.script = script
        self._lock = threading.Lock()
        self._stamp = None
        self._loaded: Optional[Loaded] = None

    def get(self) -> Loaded:
        try:
            stamp = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            raise HTTPException(503, f"No trained models. Run: python {self.script}") from None
        with self._lock:
            if stamp != self._stamp:
                self._loaded = Loaded(joblib.load(self.path))
                self._stamp = stamp
            return self._loaded


class LiveFlows:
    """Recent gauge readings, shared by all requests for LIVE_SECONDS."""

    def __init__(self):
        self._lock = threading.Lock()
        self._client: Optional[RiverClient] = None
        self._flows: Optional[pd.DataFrame] = None
        self._fetched = 0.0

    def get(self) -> pd.DataFrame:
        with self._lock:
            if self._flows is None or time.monotonic() - self._fetched > LIVE_SECONDS:
                try:
                    if self._client is None:
                        self._client = RiverClient(timeout=15)
                    self._flows = self._client.recent_hourly()
                except Exception as error:
                    # Never fall back to old or made-up readings.
                    self._flows = None
                    raise HTTPException(503, f"Gauge readings unavailable: {type(error).__name__}") from error
                self._fetched = time.monotonic()
            return self._flows


store = BundleStore(Path(os.environ.get("HYDRO_MODEL_PATH", MODEL_PATH)))
hourly_store = BundleStore(Path(os.environ.get("HYDRO_HOURLY_PATH", HOURLY_PATH)))
live_flows = LiveFlows()
app = FastAPI(title="Swiss hydro forecast", version="0.2.0")


class RateLimiter:
    """Allows ``limit`` requests per caller in any 60 seconds."""

    def __init__(self):
        self._calls = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, caller: str, limit: int) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._calls) > 10_000:  # forget idle callers
                self._calls = defaultdict(deque, {k: v for k, v in self._calls.items() if v and now - v[-1] < 60})
            calls = self._calls[caller]
            while calls and now - calls[0] >= 60:
                calls.popleft()
            if len(calls) >= limit:
                return False
            calls.append(now)
            return True


limiter = RateLimiter()


@app.middleware("http")
async def guard(request: Request, call_next):
    caller = request.client.host if request.client else ""
    if not limiter.allow(caller, int(os.environ.get("HYDRO_RATE_LIMIT", 300))):
        return JSONResponse({"detail": "Too many requests"}, 429, headers={"Retry-After": "60"})
    key = os.environ.get("HYDRO_API_KEY")
    if key:
        if not hmac.compare_digest(request.headers.get("x-api-key", "").encode(), key.encode()):
            return JSONResponse({"detail": "Missing or wrong X-API-Key"}, 401)
    elif caller not in ("127.0.0.1", "::1"):
        return JSONResponse({"detail": "Set HYDRO_API_KEY to serve other machines"}, 403)
    return await call_next(request)


def _number(value) -> Optional[float]:
    return None if value is None or math.isnan(value) else float(value)


def _compute(bundle: ForecastBundle, target: str, model: str) -> Forecast:
    frame = bundle.predict(target, model)
    return Forecast(
        target=target,
        unit={"ror": "capacity_factor", "plant": "MW"}.get(target.split("_")[0], "m3/s"),
        model=model,
        issued=f"{frame['issued'].iloc[0]:%Y-%m-%d}",
        points=[
            Point(horizon_weeks=r.horizon, week_end=f"{r.week_end:%Y-%m-%d}",
                  forecast=float(r.forecast), low=_number(r.low), high=_number(r.high))
            for r in frame.itertuples()
        ],
    )


def _forecast(loaded: "Loaded", target: str, model: Optional[str]) -> Forecast:
    bundle = loaded.bundle
    if target not in bundle.forecasters:
        raise HTTPException(404, f"Unknown target '{target}'. Available: {list(bundle.forecasters)}")
    available = bundle.forecasters[target].names
    if model is not None and model not in available:
        raise HTTPException(422, f"Unknown model '{model}'. Available: {available}")
    key = (target, model or bundle.best[target])
    if key not in loaded.forecasts:
        loaded.forecasts[key] = _compute(bundle, *key)
    return loaded.forecasts[key]


@app.get("/health")
def health() -> dict:
    bundle = store.get().bundle
    last = bundle.table.index[-1]
    return {
        "status": "ok",
        "version": bundle.version,
        "trained_at": bundle.trained_at,
        "data_through": f"{last:%Y-%m-%d}",
        "data_age_days": (pd.Timestamp.now().normalize() - last).days,
    }


@app.get("/targets")
def targets() -> dict:
    bundle = store.get().bundle
    return {
        t: {"default_model": bundle.best[t], "models": bundle.forecasters[t].names}
        for t in TARGETS
    }


@app.get("/scores")
def scores() -> List[dict]:
    """Backtest scores over all horizons."""
    return [
        {k: _number(v) if isinstance(v, float) else v for k, v in row.items()}
        for row in store.get().bundle.scores
    ]


@app.get("/forecast")
def forecast_all() -> List[Forecast]:
    loaded = store.get()
    return [_forecast(loaded, t, None) for t in TARGETS]


@app.get("/forecast/{target}")
def forecast_one(target: str, model: Optional[str] = None) -> Forecast:
    return _forecast(store.get(), target, model)


@app.get("/live/{river}")
def live(river: str, model: Optional[str] = None) -> LiveForecast:
    """Discharge 2 and 3 hours after the last complete measured hour."""
    if river not in RIVERS:
        raise HTTPException(404, f"Unknown river '{river}'. Available: {RIVERS}")
    bundle = hourly_store.get().bundle
    available = list(bundle.forecasters[river].models)
    if model is not None and model not in available:
        raise HTTPException(422, f"Unknown model '{model}'. Available: {available}")
    flows = live_flows.get()
    latest = flows[river].last_valid_index()
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if latest is None or now - latest > pd.Timedelta(hours=MAX_READING_AGE_HOURS):
        raise HTTPException(503, f"No {river} reading in the last {MAX_READING_AGE_HOURS} hours")
    frame = bundle.predict(flows, river, model)
    return LiveForecast(
        river=river,
        model=frame["model"].iloc[0],
        last_measured_hour_utc=f"{latest:%Y-%m-%dT%H:%MZ}",
        last_measured=float(frame["last"].iloc[0]),
        points=[
            LivePoint(lead_hours=r.lead, hour_start_utc=f"{r.hour:%Y-%m-%dT%H:%MZ}",
                      forecast=float(r.forecast), low=_number(r.low), high=_number(r.high))
            for r in frame.itertuples()
        ],
    )
