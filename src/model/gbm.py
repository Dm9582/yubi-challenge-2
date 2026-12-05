"""Gradient-boosted spread model with economically signed monotonic constraints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FEATURE_NAMES


def monotonic_constraints(feature_names: tuple[str, ...] = FEATURE_NAMES) -> list[int]:
    """Sign map: worse rating, longer tenor, subordination and callability raise spread."""

    signs = {
        "rating_score": 1,
        "tenor_years": 1,
        "log_size": -1,
        "own_n_trades": -1,
        "seniority_rank": 1,
        "callable": 1,
        "putable": -1,
    }
    return [signs.get(name, 0) for name in feature_names]


@dataclass
class SpreadGBM:
    max_iter: int = 300
    learning_rate: float = 0.05
    max_depth: int = 6
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    random_state: int = 42
    quantile: float | None = None
    model: HistGradientBoostingRegressor | None = field(default=None, repr=False)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> SpreadGBM:
        kwargs: dict[str, Any] = {
            "loss": "quantile" if self.quantile is not None else "squared_error",
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "l2_regularization": self.l2_regularization,
            "early_stopping": False,
            "random_state": self.random_state,
            "monotonic_cst": monotonic_constraints(tuple(X.columns)),
        }
        if self.quantile is not None:
            kwargs["quantile"] = self.quantile
        self.model = HistGradientBoostingRegressor(**kwargs)
        self.model.fit(X.to_numpy(dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("GBM is not fitted")
        return np.asarray(self.model.predict(X.to_numpy(dtype=float)), dtype=float)
