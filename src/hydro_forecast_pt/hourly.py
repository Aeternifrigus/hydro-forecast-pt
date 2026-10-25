"""
River discharge 2 and 3 hours ahead, from hourly gauge readings here and upstream.

Lead h is the hourly mean for the hour that ends h hours after the last complete
measured hour. Models predict the change in log discharge from that last hour.
"""
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from .constants import RIVER_GAUGES, UPSTREAM_GAUGES
from .forecasting import widen
from .models import create_model

LEADS = [2, 3]
RIVERS = list(RIVER_GAUGES)
COLUMNS = [f"target_cf_h{h}h" for h in LEADS]
HOURLY_PATH = Path(__file__).resolve().parents[2] / "models" / "hourly.joblib"
MODELS = {
    "ridge": {},
    "lightgbm": {"n_estimators": 200, "num_leaves": 31, "min_child_samples": 100},
}


def build_features(flows: pd.DataFrame, river: str) -> pd.DataFrame:
    """Everything here is known once hour t has been measured."""
    logs = np.log(flows.where(flows > 0))
    own = logs[river]
    out = pd.DataFrame(index=flows.index)
    out["level"] = own
    for lag in (1, 2, 3, 6, 12, 24):
        out[f"change_{lag}h"] = own - own.shift(lag)
    out["versus_day_mean"] = own - own.rolling(24, min_periods=18).mean()
    for h in LEADS:
        out[f"yesterday_{h}h"] = own.shift(24 - h) - own.shift(24)
        out[f"last_week_{h}h"] = own.shift(168 - h) - own.shift(168)
    for other in RIVERS:
        if other != river:
            out[f"{other}_change_3h"] = logs[other] - logs[other].shift(3)
    for station in UPSTREAM_GAUGES[river]:
        name = f"up_{station}"
        above = logs[name] if name in logs else pd.Series(np.nan, index=flows.index)
        for lag in (1, 2, 3, 6):
            out[f"{name}_change_{lag}h"] = above - above.shift(lag)
        out[f"{name}_gap"] = above - own
        out[f"{name}_versus_day_mean"] = above - above.rolling(24, min_periods=18).mean()
    local = flows.index.tz_localize("UTC").tz_convert("Europe/Zurich")
    for k in (1, 2):
        angle = 2 * np.pi * k * local.hour.to_numpy() / 24
        out[f"hour_sin{k}"], out[f"hour_cos{k}"] = np.sin(angle), np.cos(angle)
    out["weekend"] = (local.day_of_week >= 5).astype(float)
    year = 2 * np.pi * local.day_of_year.to_numpy() / 365.25
    out["year_sin"], out["year_cos"] = np.sin(year), np.cos(year)
    return out


@dataclass
class RiverForecaster:
    river: str
    models: Dict[str, object]
    fit_seconds: Dict[str, float]
    rows: int

    @classmethod
    def fit(cls, flows: pd.DataFrame, river: str, until: pd.Timestamp) -> "RiverForecaster":
        """Fit using only hours measured up to ``until``."""
        known = flows.loc[:until]
        features = build_features(known, river)
        own = features["level"]
        targets = pd.DataFrame({c: own.shift(-h) - own for h, c in zip(LEADS, COLUMNS)})
        usable = own.notna() & targets.notna().any(axis=1)
        models, seconds = {}, {}
        for name, params in MODELS.items():
            started = time.perf_counter()
            models[name] = create_model(name, horizons=LEADS, **params).fit(features[usable], targets[usable])
            seconds[name] = time.perf_counter() - started
        return cls(river, models, seconds, int(usable.sum()))

    def predict(self, flows: pd.DataFrame, hours: pd.DatetimeIndex, name: str) -> pd.DataFrame:
        """Forecast from each measured hour in ``hours``. Unmeasured hours give NaN."""
        features = build_features(flows, self.river).loc[hours]
        last = flows[self.river].where(flows[self.river] > 0).loc[hours].to_numpy()
        if name == "persistence":
            point = np.repeat(last[:, None], len(LEADS), axis=1)
            low = high = np.full_like(point, np.nan)
        elif name == "same_as_yesterday":
            change = features[[f"yesterday_{h}h" for h in LEADS]].fillna(0).to_numpy()
            point = last[:, None] * np.exp(change)
            low = high = np.full_like(point, np.nan)
        else:
            model = self.models[name]
            bands = model.predict_quantiles(features, [0.1, 0.9])
            point = last[:, None] * np.exp(model.predict(features))
            low, high = (last[:, None] * np.exp(bands[q]) for q in (0.1, 0.9))
        return pd.concat([
            pd.DataFrame({
                "target": self.river, "model": name, "lead": h, "measured": hours,
                "hour": hours + pd.Timedelta(hours=h),
                "forecast": point[:, j], "low": low[:, j], "high": high[:, j], "last": last,
            }) for j, h in enumerate(LEADS)
        ], ignore_index=True)


@dataclass
class HourlyBundle:
    forecasters: Dict[str, RiverForecaster]
    best: Dict[str, str]
    scores: List[dict]
    trained_at: str
    data_from: str
    data_to: str
    version: str = "manual"
    margins: Dict[tuple, float] = field(default_factory=dict)  # (river, model, lead) -> interval correction

    def save(self, path: Path = HOURLY_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        joblib.dump(self, partial, compress=3)
        partial.replace(path)
        return path

    def predict(self, flows: pd.DataFrame, river: str, model: Optional[str] = None) -> pd.DataFrame:
        """Forecast from the river's latest measured hour."""
        latest = flows[river].last_valid_index()
        if latest is None:
            raise ValueError(f"No recent measurements for {river}")
        name = model or self.best[river]
        frame = self.forecasters[river].predict(flows, pd.DatetimeIndex([latest]), name)
        return widen(frame, self.margins, "lead")
