"""Regularized structural spread model.

The structural leg is deliberately transparent: a ridge regression on
economically signed features plus sector one-hots.  It provides a stable
fallback when an instrument has no peers and a coefficient-level explanation
that the GBM cannot offer.  Sector one-hots are all zero for an unseen sector,
so the model falls back to the intercept rather than extrapolating an arbitrary
ordinal code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .features import NUMERIC_MODEL_FEATURES


@dataclass
class StructuralSpreadModel:
    alpha: float = 1.0
    numeric_features: tuple[str, ...] = NUMERIC_MODEL_FEATURES
    sector_features: tuple[str, ...] = tuple(f"sector_{i}" for i in range(8))
    medians: np.ndarray = field(default_factory=lambda: np.zeros(0))
    means: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stds: np.ndarray = field(default_factory=lambda: np.ones(0))
    coef: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fitted: bool = False

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> StructuralSpreadModel:
        numeric = X.loc[:, list(self.numeric_features)].to_numpy(dtype=float)
        self.medians = np.nanmedian(numeric, axis=0)
        self.medians = np.where(np.isfinite(self.medians), self.medians, 0.0)
        numeric = np.where(np.isnan(numeric), self.medians, numeric)
        self.means = numeric.mean(axis=0)
        self.stds = numeric.std(axis=0)
        self.stds = np.where(self.stds > 1e-12, self.stds, 1.0)
        numeric_std = (numeric - self.means) / self.stds
        sectors = X.loc[:, list(self.sector_features)].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(X)), numeric_std, sectors])
        penalty = self.alpha * np.eye(design.shape[1])
        penalty[0, 0] = 0.0
        self.coef = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        self.fitted = True
        return self

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("structural model is not fitted")
        numeric = X.loc[:, list(self.numeric_features)].to_numpy(dtype=float)
        numeric = np.where(np.isnan(numeric), self.medians, numeric)
        numeric_std = (numeric - self.means) / self.stds
        sectors = X.loc[:, list(self.sector_features)].to_numpy(dtype=float)
        return np.column_stack([np.ones(len(X)), numeric_std, sectors])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._design(X) @ self.coef, dtype=float)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-row additive contributions (excluding intercept) by feature name."""

        design = self._design(X)
        values = design[:, 1:] * self.coef[1:]
        names = list(self.numeric_features) + list(self.sector_features)
        return pd.DataFrame(values, columns=names, index=X.index)

    def top_drivers(self, X: pd.DataFrame, row: int = 0, k: int = 3) -> list[dict[str, Any]]:
        contributions = self.contributions(X.iloc[[row]]).iloc[0]
        ranked = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
        drivers = []
        for name, value in ranked.head(k).items():
            drivers.append(
                {
                    "name": str(name),
                    "contribution": float(value),
                    "direction": "UP" if value >= 0 else "DOWN",
                    "detail": f"structural coefficient contribution {value:+.1f} bps",
                }
            )
        return drivers
