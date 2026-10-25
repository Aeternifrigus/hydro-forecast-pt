#!/usr/bin/env python
"""
Measure training time and API latency. Takes under a minute.

    python benchmark.py

Starts its own server on a free port, sends real HTTP requests, and stops it.
"""
import argparse
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hydro_forecast_pt.forecasting import TARGETS, TRAINED, ForecastBundle, TargetForecaster
from hydro_forecast_pt.hourly import HOURLY_PATH


def summary(label: str, seconds, wall: float) -> None:
    p50, p95, p99 = np.percentile(np.asarray(seconds) * 1000, [50, 95, 99])
    print(f"{label:<44}{len(seconds):>5}{p50:>9.1f}{p95:>9.1f}{p99:>9.1f}{len(seconds) / wall:>9.1f}")


def timed_get(client: httpx.Client, path: str) -> float:
    started = time.perf_counter()
    client.get(path).raise_for_status()
    return time.perf_counter() - started


def training() -> None:
    started = time.perf_counter()
    table = ForecastBundle.load().table
    print(f"Loading saved models: {time.perf_counter() - started:.2f} s\n")
    fits = {}
    started = time.perf_counter()
    for target in TARGETS:
        fits[target] = TargetForecaster.fit(table, target, table.index[-1]).fit_seconds
    total = time.perf_counter() - started
    print("Training seconds, one process, all 6 horizons")
    print(pd.DataFrame(fits).T.round(2).to_string())
    print(f"Total: {total:.1f} s\n")

    bundle = ForecastBundle.load()
    print(f"{'Model compute, no HTTP or cache (ms)':<44}{'n':>5}{'p50':>9}{'p95':>9}{'p99':>9}{'per s':>9}")
    for name in TRAINED:
        times, wall = [], time.perf_counter()
        for _ in range(30):
            started = time.perf_counter()
            bundle.predict("ror_cf", name)
            times.append(time.perf_counter() - started)
        summary(f"ror_cf {name}", times, time.perf_counter() - wall)
    print()


def hourly() -> None:
    from hydro_forecast_pt.data.river_client import RiverClient

    if not HOURLY_PATH.exists():
        print("No hourly models; run retrain.py\n")
        return
    bundle = joblib.load(HOURLY_PATH)
    print("2-3 hour models: training seconds")
    print(pd.DataFrame({r: f.fit_seconds for r, f in bundle.forecasters.items()}).T.round(2).to_string())
    client, fetches = RiverClient(), []
    for _ in range(5):
        started = time.perf_counter()
        flows = client.recent_hourly()
        fetches.append(time.perf_counter() - started)
    print(f"\n{'2-3 hour forecast, by step (ms)':<44}{'n':>5}{'p50':>9}{'p95':>9}{'p99':>9}{'per s':>9}")
    summary("download gauge readings", fetches, sum(fetches))
    for name in ("ridge", "lightgbm"):
        times = []
        for _ in range(50):
            started = time.perf_counter()
            bundle.predict(flows, "rhone", name)
            times.append(time.perf_counter() - started)
        summary(f"compute {name}", times, sum(times))
    print()


def serving(requests: int) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command = [sys.executable, "-m", "uvicorn", "hydro_forecast_pt.api:app",
               "--app-dir", str(ROOT / "src"), "--port", str(port), "--log-level", "warning"]
    started = time.perf_counter()
    env = {k: v for k, v in os.environ.items() if k != "HYDRO_API_KEY"} | {"HYDRO_RATE_LIMIT": "1000000"}
    server = subprocess.Popen(command, cwd=ROOT, env=env)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
            while True:
                try:
                    client.get("/health").raise_for_status()
                    break
                except httpx.TransportError:
                    if server.poll() is not None or time.perf_counter() - started > 60:
                        raise RuntimeError("API did not start")
                    time.sleep(0.1)
            print(f"Server start to first response: {time.perf_counter() - started:.1f} s\n")
            print(f"{'Request latency (ms)':<44}{'n':>5}{'p50':>9}{'p95':>9}{'p99':>9}{'req/s':>9}")
            paths = ["/health", "/forecast/ror_cf", "/forecast/ror_cf?model=ridge",
                     "/forecast/ror_cf?model=lightgbm", "/forecast", "/live/rhone", "/live/rhone?model=ridge"]
            first = {path: timed_get(client, path) * 1000 for path in paths}
            for path in paths:
                t = time.perf_counter()
                times = [timed_get(client, path) for _ in range(requests)]
                summary(path, times, time.perf_counter() - t)
            with ThreadPoolExecutor(8) as pool:
                for path in ("/forecast/ror_cf", "/live/rhone"):
                    t = time.perf_counter()
                    times = list(pool.map(lambda _: timed_get(client, path), range(requests)))
                    summary(f"{path}, 8 at once", times, time.perf_counter() - t)
            print("\nFirst request after a retrain (ms): "
                  + ", ".join(f"{p} {ms:.0f}" for p, ms in first.items() if p != "/health"))
    finally:
        server.terminate()
        server.wait(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()
    training()
    hourly()
    serving(args.requests)
