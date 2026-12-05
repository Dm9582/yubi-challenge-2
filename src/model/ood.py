"""Out-of-distribution detection for abstention.

A robust Mahalanobis distance is computed on a small, economically meaningful
feature subset.  The detector is fitted only on training rows.  A high score,
an unusually wide interval, or a very large normalized sigma triggers a
``LOW_CONFIDENCE`` flag; the point estimate is still returned but explicitly
marked as indicative.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import OOD_FEATURES


@dataclass
class OODDetector:
    features: tuple[str, ...] = OOD_FEATURES
    medians: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cov_inv: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    threshold: float = 4.0
    train_scores: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def fit(self, X: pd.DataFrame, threshold: float = 4.0) -> OODDetector:
        values = X.loc[:, list(self.features)].to_numpy(dtype=float)
        self.medians = np.nanmedian(values, axis=0)
        self.medians = np.where(np.isfinite(self.medians), self.medians, 0.0)
        values = np.where(np.isnan(values), self.medians, values)
        self.mean = values.mean(axis=0)
        centered = values - self.mean
        covariance = np.cov(centered, rowvar=False)
        covariance = np.atleast_2d(covariance)
        covariance += np.eye(covariance.shape[0]) * 1e-6
        self.cov_inv = np.linalg.pinv(covariance)
        self.train_scores = self.score(X)
        empirical = float(np.quantile(self.train_scores, 0.99))
        self.threshold = max(float(threshold), empirical)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        values = X.loc[:, list(self.features)].to_numpy(dtype=float)
        values = np.where(np.isnan(values), self.medians, values)
        centered = values - self.mean
        squared = np.einsum("ij,jk,ik->i", centered, self.cov_inv, centered)
        return np.asarray(np.sqrt(np.maximum(squared, 0.0)), dtype=float)
