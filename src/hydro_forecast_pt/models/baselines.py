"""Reference forecasts that any trained model has to beat."""
from typing import Dict

import numpy as np
import pandas as pd

from .base import BaseModel


def _require(X: pd.DataFrame, *columns: str) -> None:
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


class ClimatologyModel(BaseModel):
    """Mean for the calendar week, averaged over +/- ``window`` neighbouring weeks."""

    name = "climatology"

    def __init__(self, window: int = 0):
        super().__init__(window=window)

    def _fit(self, X, y):
        _require(X, "basin_id", "week")
        window = self.config["window"]
        parts = []
        for shift in range(-window, window + 1):
            part = y[self.targets_].copy()
            part["basin_id"] = X["basin_id"].to_numpy()
            part["week"] = (X["week"].to_numpy().astype(int) - 1 + shift) % 52 + 1
            if window == 0:
                part["week"] = X["week"].to_numpy().astype(int)
            parts.append(part)
        data = pd.concat(parts)
        self._by_basin = data.groupby(["basin_id", "week"])[self.targets_].mean()
        self._by_week = data.groupby("week")[self.targets_].mean()
        self._mean = y[self.targets_].mean()
        first = self.targets_[0]
        self.climatology: Dict = self._by_basin[first].to_dict()
        self.global_climatology: Dict = self._by_week[first].to_dict()
        self.overall_mean = float(self._mean[first])

    def _predict(self, X):
        _require(X, "basin_id", "week")
        weeks = X["week"].astype(int)
        weeks = weeks.where(weeks.isin(self._by_week.index), weeks.clip(upper=52))
        keys = pd.MultiIndex.from_arrays([X["basin_id"], weeks])
        out = self._by_basin.reindex(keys).to_numpy()
        out = np.where(np.isnan(out), self._by_week.reindex(weeks).to_numpy(), out)
        return np.where(np.isnan(out), self._mean.to_numpy(), out)


class PersistenceModel(BaseModel):
    """Repeat the latest observation: X['current_value'] if given, else the last one trained on."""

    name = "persistence"

    def _fit(self, X, y):
        _require(X, "basin_id", "week_end")
        first = self.targets_[0]
        data = pd.DataFrame(
            {"basin": X["basin_id"], "date": X["week_end"], "value": y[first]}
        ).dropna().sort_values("date")
        self.last_values: Dict = data.groupby("basin")["value"].last().to_dict()
        self.global_last = float(data["value"].iloc[-1])

    def _predict(self, X):
        if "current_value" in X.columns:
            values = X["current_value"].to_numpy(dtype=float)
        else:
            values = X["basin_id"].map(self.last_values).fillna(self.global_last).to_numpy()
        return np.repeat(values[:, None], len(self.targets_), axis=1)


class SeasonalPersistenceModel(BaseModel):
    """Repeat the value from the same week one year earlier."""

    name = "seasonal_persistence"

    def _fit(self, X, y):
        _require(X, "basin_id", "year", "week")
        keys = list(zip(X["basin_id"], X["year"].astype(int), X["week"].astype(int)))
        self._rows = dict(zip(keys, y[self.targets_].to_numpy(dtype=float)))
        self.history: Dict = {key: row[0] for key, row in self._rows.items()}
        self._fallback = ClimatologyModel().fit(X, y)

    def _predict(self, X):
        out = self._fallback.predict(X)
        for i, key in enumerate(zip(X["basin_id"], X["year"].astype(int), X["week"].astype(int))):
            row = self._rows.get((key[0], key[1] - 1, key[2]))
            if row is not None:
                out[i] = np.where(np.isnan(row), out[i], row)
        return out
