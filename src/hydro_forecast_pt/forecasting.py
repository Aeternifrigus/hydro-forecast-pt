"""Fit, save and apply the weekly forecast models. Used by training and by the API."""
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from .data.operations import operational_features
from .constants import ROR_PLANTS, RIVER_GAUGES
from .models import create_model

HORIZONS = [1, 2, 3, 4, 5, 6]
COLUMNS = [f"target_cf_h{h}w" for h in HORIZONS]
RIVERS = list(RIVER_GAUGES)
TARGETS = ["ror_cf"] + [f"plant_{p}" for p in ROR_PLANTS] + [f"flow_{r}" for r in RIVERS]
BASELINES = {"climatology": {"window": 2}, "persistence": {}, "seasonal_persistence": {}}
TRAINED = ["ridge", "random_forest", "lightgbm"]
BLEND = "blend"  # mean of BLENDED
BLENDED = ["ridge", "random_forest"]
# For rivers, ridge and the baselines see only recent years, because the climate and
# the seasonal cycle have shifted; the tree models use everything since 1991.
RECENT_FROM = pd.Timestamp("2022-01-03")
RECENT_ONLY = ["ridge", *BASELINES]
WEEK = pd.Timedelta(weeks=1)
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "current.joblib"


def season(dates: pd.DatetimeIndex) -> np.ndarray:
    angle = 2 * np.pi * dates.day_of_year.to_numpy() / 365.25
    return np.column_stack([f(k * angle) for k in (1, 2) for f in (np.sin, np.cos)])


class AnnualCycle:
    """Smooth seasonal mean, fitted on training weeks only."""

    def fit(self, series: pd.Series) -> "AnnualCycle":
        known = series.dropna()
        design = np.column_stack([np.ones(len(known)), season(known.index)])
        self.coef = np.linalg.lstsq(design, known.to_numpy(), rcond=None)[0]
        return self

    def at(self, dates: pd.DatetimeIndex) -> np.ndarray:
        return np.column_stack([np.ones(len(dates)), season(dates)]) @ self.coef


def next_week_weather(table: pd.DataFrame, river: str, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Forecast rain and temperature, corrected with forecasts already verified by ``cutoff``.

    The correction pulls unreliable forecasts towards the average, so models trained on
    real weather do not trust them too much.
    """
    out = pd.DataFrame(index=table.index)
    for name, column in (("rain", "precipitation_mm"), ("temp", "temperature_c")):
        actual = table[f"{river}_{column}"].shift(-1).where(table.index + WEEK <= cutoff)
        forecast = table[f"{river}_forecast_{name}"]
        if name == "rain":
            actual, forecast = np.log1p(actual), np.log1p(forecast)
        archived = forecast.first_valid_index()
        verified = forecast.notna() & actual.notna()
        slope, offset = np.polyfit(forecast[verified], actual[verified], 1) if verified.sum() >= 20 else (1.0, 0.0)
        before = actual if archived is None else actual.where(table.index < archived)
        out[f"{river}_next_{name}"] = (slope * forecast + offset).fillna(before)
    return out


def build_features(table: pd.DataFrame, target: str, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Everything here is known at the end of week t, except next week's weather before
    2024: no forecasts are archived, so training rows use the weather that followed."""
    if target == "ror_cf":
        rivers = RIVERS
    elif target.startswith("plant_"):
        rivers = ROR_PLANTS[target.removeprefix("plant_")]["rivers"]
    else:
        rivers = [target.removeprefix("flow_")]
    out = pd.DataFrame(season(table.index), index=table.index, columns=["s1", "c1", "s2", "c2"])
    if set(table.columns) == {"ror_cf", *(f"plant_{p}" for p in ROR_PLANTS)}:
        # Generation-only training has no gauge or weather observations.
        out["mean_4w"] = table[target].rolling(4, min_periods=2).mean()
        out["lag_52w"] = table[target].shift(52)
        return out
    if "flow_rhine" not in table:
        # Weather-enhanced generation path. Never backfill missing forecasts
        # with next week's realised weather, including before the archive.
        power = table[target]
        for window in (4, 13):
            rolling = power.rolling(window, min_periods=window // 2)
            out[f"median_{window}w"] = rolling.median()
            out[f"range_{window}w"] = rolling.max() - rolling.min()
        out["lag_52w"] = power.shift(52)
        out["national_change"] = table["ror_cf"].diff()
        for r in rivers:
            rain = table[f"{r}_precipitation_mm"]
            temp = table[f"{r}_temperature_c"]
            snow = table[f"{r}_bucket_snow_store"]
            out[f"{r}_rain"] = np.log1p(rain)
            out[f"{r}_rain_4w"] = np.log1p(rain.rolling(4).sum())
            out[f"{r}_temp"] = temp
            out[f"{r}_snow"] = snow
            out[f"{r}_depth"] = table[f"{r}_snow_depth_cm"]
            out[f"{r}_runoff"] = table[f"{r}_bucket_total_runoff"]
            out[f"{r}_next_rain"] = np.log1p(table[f"{r}_forecast_rain"])
            future_temp = table[f"{r}_forecast_temp"]
            out[f"{r}_next_temp"] = future_temp
            out[f"{r}_melt"] = np.minimum(snow, 21 * future_temp.clip(lower=0))
        return out.join(operational_features(table, target))
    for r in rivers:
        flow = np.log(table[f"flow_{r}"]).ffill(limit=2)
        out[f"{r}_flow"] = flow
        out[f"{r}_flow_change"] = flow.diff()
        out[f"{r}_flow_4w"] = flow.rolling(4, min_periods=2).mean()
        out[f"{r}_rain"] = table[f"{r}_precipitation_mm"]
        out[f"{r}_rain_4w"] = table[f"{r}_precipitation_mm"].rolling(4, min_periods=2).sum()
        out[f"{r}_temp"] = table[f"{r}_temperature_c"]
        out[f"{r}_snow_depth"] = table[f"{r}_snow_depth_cm"]
        out[f"{r}_snow_store"] = table[f"{r}_bucket_snow_store"]
        out[f"{r}_runoff"] = table[f"{r}_bucket_total_runoff"]
        out = out.join(next_week_weather(table, r, cutoff))
    return out


def _modelled(observed: pd.Series, target: str) -> pd.Series:
    """Discharge is modelled in log space, output is not."""
    return np.log(observed) if target.startswith("flow_") else observed


def _inputs(table: pd.DataFrame, target: str, cycle: AnnualCycle, cutoff: pd.Timestamp):
    """Model features, and the calendar keys the baselines use."""
    observed = table[target]
    anomaly = (_modelled(observed, target) - cycle.at(table.index)).ffill(limit=2)
    features = build_features(table, target, cutoff)
    features["anomaly"] = anomaly
    features["anomaly_change"] = anomaly.diff()
    iso = table.index.isocalendar()
    keys = pd.DataFrame(
        {"basin_id": target, "week_end": table.index, "year": iso.year.astype(int),
         "week": iso.week.astype(int), "current_value": observed.ffill()},
        index=table.index,
    )
    return features, keys


@dataclass
class TargetForecaster:
    """Every fitted model for one target."""

    target: str
    refit: pd.Timestamp
    cycles: Dict[str, AnnualCycle]  # per model; None for baselines
    models: Dict[str, object]
    largest: float  # highest value observed, a cap for plants
    fit_seconds: Dict[str, float]

    @classmethod
    def fit(cls, table: pd.DataFrame, target: str, refit: pd.Timestamp) -> "TargetForecaster":
        """Fit using only values observed by ``refit``."""
        observed = table[target]
        modelled = _modelled(observed, target)
        past = table.index[(table.index <= refit) & (table.index >= observed.first_valid_index())]
        recent = past[past >= RECENT_FROM] if target.startswith("flow_") else past
        seen = pd.DataFrame({c: table.index + h * WEEK <= refit for h, c in zip(HORIZONS, COLUMNS)}, index=table.index)
        ahead = pd.DataFrame({c: observed.shift(-h) for h, c in zip(HORIZONS, COLUMNS)}).where(seen)

        prepared = {}
        for rows in (past, recent):
            if len(rows) in prepared:
                continue
            cycle = AnnualCycle().fit(modelled[rows])
            features, keys = _inputs(table, target, cycle, refit)
            anomaly = pd.DataFrame({
                c: modelled.shift(-h) - cycle.at(table.index + h * WEEK) for h, c in zip(HORIZONS, COLUMNS)
            }).where(seen)
            prepared[len(rows)] = (cycle, features, keys, anomaly)

        models, cycles, seconds = {}, {}, {}
        for name in [*BASELINES, *TRAINED]:
            started = time.perf_counter()
            rows = recent if name in RECENT_ONLY else past
            cycle, features, keys, anomaly = prepared[len(rows)]
            if name in BASELINES:
                model = create_model(name, **BASELINES[name]).fit(keys.loc[rows], ahead.loc[rows])
            else:
                model = create_model(name, horizons=HORIZONS).fit(features.loc[rows], anomaly.loc[rows])
            models[name], cycles[name], seconds[name] = model, cycle, time.perf_counter() - started
        return cls(target, refit, cycles, models, float(observed[past].max()), seconds)

    @property
    def names(self) -> List[str]:
        return [*self.models, BLEND]

    def _bounded(self, values: np.ndarray) -> np.ndarray:
        if self.target.startswith("flow_"):
            return np.exp(values)
        return np.clip(values, 0, self.largest)

    def predict(
        self, table: pd.DataFrame, issue: pd.DatetimeIndex, names: Optional[Sequence[str]] = None
    ) -> pd.DataFrame:
        """Forecast every horizon from each ``issue`` week."""
        names = list(names or self.names)
        inputs, results = {}, {}
        for name in dict.fromkeys(n for m in names for n in (BLENDED if m == BLEND else [m])):
            cycle, model = self.cycles[name], self.models[name]
            if id(cycle) not in inputs:
                inputs[id(cycle)] = _inputs(table, self.target, cycle, self.refit)
            features, keys = (frame.loc[issue] for frame in inputs[id(cycle)])
            if name in BASELINES:
                point = model.predict(keys)
                results[name] = point, np.full_like(point, np.nan), np.full_like(point, np.nan)
            else:
                seasonal = np.column_stack([cycle.at(issue + h * WEEK) for h in HORIZONS])
                bands = model.predict_quantiles(features, [0.1, 0.9])
                results[name] = tuple(
                    self._bounded(v + seasonal) for v in (model.predict(features), bands[0.1], bands[0.9])
                )
        if BLEND in names:
            results[BLEND] = tuple(np.mean([results[m][i] for m in BLENDED], axis=0) for i in range(3))
        return pd.concat([
            pd.DataFrame({
                "target": self.target, "model": name, "horizon": h, "issued": issue, "week_end": issue + h * WEEK,
                "forecast": results[name][0][:, j], "low": results[name][1][:, j], "high": results[name][2][:, j],
            }) for name in names for j, h in enumerate(HORIZONS)
        ], ignore_index=True)


def interval_scale(frame: pd.DataFrame) -> np.ndarray:
    """River errors grow with the flow; output errors are measured in the target's own unit."""
    output = (frame["target"] == "ror_cf") | frame["target"].str.startswith("plant_")
    return np.where(output, 1.0, frame["forecast"].abs())


def widen(frame: pd.DataFrame, margins: Dict[tuple, float], lead: str) -> pd.DataFrame:
    """Move interval bounds outwards by the margin for (target, model, lead)."""
    keys = zip(frame["target"], frame["model"], frame[lead])
    shift = np.array([margins.get(key, 0.0) for key in keys]) * interval_scale(frame)
    low = np.minimum(frame["low"] - shift, frame["forecast"]).clip(lower=0)
    return frame.assign(low=low, high=np.maximum(frame["high"] + shift, frame["forecast"]))


@dataclass
class ForecastBundle:
    """What the API needs: fitted models, the data they run on, and backtest scores."""

    table: pd.DataFrame
    forecasters: Dict[str, TargetForecaster]
    best: Dict[str, str]
    scores: List[dict] = field(default_factory=list)
    trained_at: str = ""
    version: str = "manual"
    margins: Dict[tuple, float] = field(default_factory=dict)  # (target, model, horizon) -> interval correction

    def save(self, path: Path = MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        joblib.dump(self, partial, compress=3)
        os.replace(partial, path)  # a running API never sees a half-written file
        return path

    @staticmethod
    def load(path: Path = MODEL_PATH) -> "ForecastBundle":
        return joblib.load(path)

    def predict(self, target: str, model: Optional[str] = None) -> pd.DataFrame:
        """Forecast from the latest week, with the best backtested model by default."""
        name = model or self.best[target]
        frame = self.forecasters[target].predict(self.table, self.table.index[-1:], [name])
        return widen(frame, self.margins, "horizon")
