"""Shared model interface. Row t of X predicts target_cf_h{h}w, the value at t+h weeks."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np
import pandas as pd

METADATA_COLUMNS = ("basin_id", "week_end", "year", "week", "date")


def target_columns(y: pd.DataFrame) -> List[str]:
    return [c for c in y.columns if c.startswith("target_cf_")]


class BaseModel(ABC):
    name = "base"

    def __init__(self, **config: Any):
        self.config: Dict[str, Any] = config
        self.is_fitted = False
        self.targets_: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "BaseModel":
        if len(X) == 0:
            raise ValueError("Cannot fit on empty data")
        self.targets_ = target_columns(y)
        if not self.targets_:
            raise ValueError("y has no target_cf_* columns")
        self._fit(X.reset_index(drop=True), y.reset_index(drop=True))
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return an array of shape (rows, horizons)."""
        if not self.is_fitted:
            raise ValueError(f"{self.name} is not fitted")
        return self._predict(X.reset_index(drop=True))

    @abstractmethod
    def _fit(self, X: pd.DataFrame, y: pd.DataFrame) -> None: ...

    @abstractmethod
    def _predict(self, X: pd.DataFrame) -> np.ndarray: ...


def get_model_class(model_type: str) -> type:
    from . import MODELS

    if model_type not in MODELS:
        raise ValueError(f"Unknown model '{model_type}'. Available: {sorted(MODELS)}")
    return MODELS[model_type]
