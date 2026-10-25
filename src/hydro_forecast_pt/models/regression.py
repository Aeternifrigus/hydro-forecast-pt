"""Trained models. Each fits one regressor per forecast horizon."""
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import METADATA_COLUMNS, BaseModel


class PerHorizonModel(BaseModel):
    """Rows with a missing target are dropped separately for each horizon."""

    def __init__(self, horizons: Sequence[int] = (1, 2, 3, 4, 5, 6), **config):
        super().__init__(**config)
        self.horizons = list(horizons)

    def _matrix(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.features_].astype(float).fillna(self._fill)

    def _fit(self, X, y):
        self.features_ = [
            c for c in X.columns
            if c not in METADATA_COLUMNS and pd.api.types.is_numeric_dtype(X[c])
        ]
        self._fill = X[self.features_].astype(float).median().fillna(0.0)
        matrix = self._matrix(X)
        self.estimators_ = []
        for column in self.targets_:
            keep = y[column].notna()
            self.estimators_.append(
                self._fit_one(matrix[keep], y.loc[keep, column].to_numpy(dtype=float))
            )

    def _predict(self, X):
        matrix = self._matrix(X)
        return np.column_stack([self._predict_one(e, matrix) for e in self.estimators_])

    def predict_quantiles(self, X, quantiles: Sequence[float] = (0.1, 0.5, 0.9)) -> Dict[float, np.ndarray]:
        if not self.is_fitted:
            raise ValueError(f"{self.name} is not fitted")
        matrix = self._matrix(X)
        stacked = np.stack(
            [self._quantiles_one(e, matrix, list(quantiles)) for e in self.estimators_], axis=1
        )  # rows, horizons, quantiles
        stacked = np.sort(stacked, axis=2)
        return {q: stacked[:, :, i] for i, q in enumerate(quantiles)}

    def _predict_one(self, estimator, matrix):
        return estimator["model"].predict(matrix)


class RidgeModel(PerHorizonModel):
    """Linear model. Intervals come from cross-validated residuals."""

    name = "ridge"

    def _fit_one(self, matrix, target):
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 13)))
        residuals = target - cross_val_predict(model, matrix, target, cv=KFold(5))
        return {"model": model.fit(matrix, target), "residuals": residuals}

    def _quantiles_one(self, estimator, matrix, quantiles):
        centre = estimator["model"].predict(matrix)
        return centre[:, None] + np.quantile(estimator["residuals"], quantiles)[None, :]


class RandomForestModel(PerHorizonModel):
    """Random forest. Intervals are quantile-forest intervals over training targets."""

    name = "random_forest"

    def _fit_one(self, matrix, target):
        params = dict(n_estimators=200, min_samples_leaf=5, max_features=0.5, random_state=42, n_jobs=1)
        params.update(self.config)
        model = RandomForestRegressor(**params).fit(matrix, target)
        return {"model": model, "leaves": model.apply(matrix).astype(np.int32), "target": target}

    def _quantiles_one(self, estimator, matrix, quantiles):
        order = np.argsort(estimator["target"])
        target, leaves = estimator["target"][order], estimator["leaves"][order]
        out = np.empty((len(matrix), len(quantiles)))
        for i, row in enumerate(estimator["model"].apply(matrix)):
            same = leaves == row
            cumulative = np.cumsum((same / same.sum(axis=0)).mean(axis=1))
            picks = np.searchsorted(cumulative, np.asarray(quantiles) - 1e-9)
            out[i] = target[np.minimum(picks, len(target) - 1)]
        return out


class LightGBMModel(PerHorizonModel):
    """Gradient boosting: one squared-error model plus one model per quantile."""

    name = "lightgbm"
    QUANTILES: List[float] = [0.1, 0.5, 0.9]

    def _params(self):
        params = dict(
            n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
            random_state=42, n_jobs=1, verbose=-1,
        )
        params.update({k: v for k, v in self.config.items() if k not in ("quantiles", "objective")})
        return params

    def _fit_one(self, matrix, target):
        params = self._params()
        return {
            "model": LGBMRegressor(**params).fit(matrix, target),
            "quantiles": {
                q: LGBMRegressor(objective="quantile", alpha=q, **params).fit(matrix, target)
                for q in self.QUANTILES
            },
        }

    def _quantiles_one(self, estimator, matrix, quantiles):
        unknown = set(quantiles) - set(self.QUANTILES)
        if unknown:
            raise ValueError(f"LightGBMModel was not trained for quantiles {sorted(unknown)}")
        return np.column_stack([estimator["quantiles"][q].predict(matrix) for q in quantiles])
