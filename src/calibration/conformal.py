"""Distribution-free uncertainty calibration.

The primary interval engine is split conformal prediction with normalized,
locally adaptive scores and Mondrian (rating/liquidity) calibration.  For a
calibration set of size ``n`` and target coverage ``1-alpha`` the finite-sample
quantile uses the ``ceil((n+1)(1-alpha))``-th smallest score; this is the
standard split-conformal correction that gives

    P(Y in C(X)) >= 1-alpha

under exchangeability.  We also implement plain conformal, Gaussian ensemble
intervals and quantile-regression intervals as honest baselines, plus adaptive
conformal inference (ACI) for the regime-shifted stress set.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from ..config import DEFAULT_LEVELS, EPS


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal order statistic, with the (n+1) finite-sample correction."""

    values = np.sort(np.asarray(scores, dtype=float))
    n = len(values)
    if n == 0:
        return math.inf
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return math.inf
    return float(values[rank - 1])


@dataclass
class ConformalCalibrator:
    levels: tuple[float, ...] = DEFAULT_LEVELS
    min_group_size: int = 20
    normalized: bool = True
    q_global: dict[float, float] = field(default_factory=dict)
    q_rating: dict[tuple[float, str], float] = field(default_factory=dict)
    q_liquidity: dict[tuple[float, str], float] = field(default_factory=dict)
    counts_rating: dict[str, int] = field(default_factory=dict)
    counts_liquidity: dict[str, int] = field(default_factory=dict)
    n_calibration: int = 0
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0))
    abs_scores: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def fit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sigma: np.ndarray,
        rating_bucket: Iterable[str],
        liquidity_bucket: Iterable[str],
    ) -> ConformalCalibrator:
        y = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
        scale = np.maximum(np.asarray(sigma, dtype=float), EPS) if self.normalized else np.ones_like(y)
        scores = np.abs(y - pred) / scale
        if not np.isfinite(scores).all():
            raise ValueError("non-finite conformal scores")
        ratings = np.asarray(list(rating_bucket), dtype=object)
        liquidity = np.asarray(list(liquidity_bucket), dtype=object)
        if len(ratings) != len(scores) or len(liquidity) != len(scores):
            raise ValueError("bucket arrays must align with calibration targets")
        self.scores = scores
        self.abs_scores = np.abs(y - pred)
        self.n_calibration = len(scores)
        self.q_global = {}
        self.q_rating = {}
        self.q_liquidity = {}
        self.counts_rating = {str(k): int(v) for k, v in zip(*np.unique(ratings, return_counts=True), strict=False)}
        self.counts_liquidity = {
            str(k): int(v) for k, v in zip(*np.unique(liquidity, return_counts=True), strict=False)
        }

        previous = 0.0
        for level in sorted(self.levels):
            alpha = 1.0 - level
            q = finite_sample_quantile(scores, alpha)
            q = max(q, previous)
            previous = q
            self.q_global[level] = q
            for bucket in np.unique(ratings):
                subset = scores[ratings == bucket]
                if len(subset) >= self.min_group_size:
                    q_group = finite_sample_quantile(subset, alpha)
                else:
                    q_group = q
                self.q_rating[(level, str(bucket))] = q_group
            for bucket in np.unique(liquidity):
                subset = scores[liquidity == bucket]
                if len(subset) >= self.min_group_size:
                    q_group = finite_sample_quantile(subset, alpha)
                else:
                    q_group = q
                self.q_liquidity[(level, str(bucket))] = q_group
        return self

    def q_for(self, level: float, rating_bucket: str, liquidity_bucket: str) -> float:
        if level not in self.q_global:
            raise KeyError(f"calibration level {level} was not fitted")
        q = self.q_global[level]
        q = max(q, self.q_rating.get((level, rating_bucket), q))
        q = max(q, self.q_liquidity.get((level, liquidity_bucket), q))
        return float(q)

    def half_width(self, level: float, sigma: float, rating_bucket: str, liquidity_bucket: str) -> float:
        q = self.q_for(level, rating_bucket, liquidity_bucket)
        return q * max(float(sigma), EPS) if self.normalized else q

    def interval(
        self,
        level: float,
        pred: float,
        sigma: float,
        rating_bucket: str,
        liquidity_bucket: str,
    ) -> tuple[float, float]:
        half = self.half_width(level, sigma, rating_bucket, liquidity_bucket)
        return float(pred - half), float(pred + half)


@dataclass
class GaussianIntervals:
    levels: tuple[float, ...] = DEFAULT_LEVELS

    def interval(self, level: float, pred: float, sigma: float) -> tuple[float, float]:
        z = float(norm.ppf(0.5 + level / 2.0))
        half = z * max(float(sigma), EPS)
        return float(pred - half), float(pred + half)


@dataclass
class AdaptiveConformal:
    """Online adaptive conformal inference (Gibbs & Candes style).

    Unlike the static calibrator, the score buffer is updated with every
    realized residual.  Under a persistent regime shift the buffer fills with
    post-shift scores and alpha adapts downward, so the interval widens until
    long-run coverage returns to target.  Absolute scores are the default
    because the sigma model is itself untrustworthy under shift.
    """

    scores: np.ndarray
    target_alpha: float = 0.10
    gamma: float = 0.02
    alpha_min: float = 0.01
    alpha_max: float = 0.40
    normalized: bool = False
    window: int | None = 300
    current_alpha: float | None = None
    history: list[float] = field(default_factory=list)
    coverage_history: list[bool] = field(default_factory=list)
    score_buffer: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.current_alpha is None:
            self.current_alpha = self.target_alpha
        initial = np.asarray(self.scores, dtype=float)
        initial = initial[np.isfinite(initial)]
        if len(initial) == 0:
            raise ValueError("adaptive conformal requires at least one finite score")
        self.score_buffer = [float(value) for value in initial]
        self.history = [float(self.current_alpha)]
        self.coverage_history = []

    def q(self) -> float:
        assert self.current_alpha is not None
        return finite_sample_quantile(np.asarray(self.score_buffer, dtype=float), self.current_alpha)

    def interval(self, pred: float, sigma: float) -> tuple[float, float]:
        half = self.q() * (max(float(sigma), EPS) if self.normalized else 1.0)
        return float(pred - half), float(pred + half)

    def observe(self, y_true: float, pred: float, sigma: float) -> tuple[bool, float, float]:
        """Form the interval, observe the outcome, then update alpha and scores."""

        low, high = self.interval(pred, sigma)
        covered = bool(low <= float(y_true) <= high)
        scale = max(float(sigma), EPS) if self.normalized else 1.0
        self.score_buffer.append(abs(float(y_true) - float(pred)) / scale)
        if self.window is not None and len(self.score_buffer) > self.window:
            self.score_buffer = self.score_buffer[-self.window :]
        assert self.current_alpha is not None
        error = 0.0 if covered else 1.0
        updated = self.current_alpha + self.gamma * (self.target_alpha - error)
        self.current_alpha = float(np.clip(updated, self.alpha_min, self.alpha_max))
        self.history.append(self.current_alpha)
        self.coverage_history.append(covered)
        return covered, low, high

    def update(self, covered: bool) -> None:
        """Backward-compatible alpha update without a new score observation."""

        assert self.current_alpha is not None
        error = 0.0 if covered else 1.0
        updated = self.current_alpha + self.gamma * (self.target_alpha - error)
        self.current_alpha = float(np.clip(updated, self.alpha_min, self.alpha_max))
        self.history.append(self.current_alpha)
        self.coverage_history.append(bool(covered))


def coverage_by_bucket(
    covered: np.ndarray,
    buckets: Iterable[str],
) -> dict[str, dict[str, float]]:
    labels = np.asarray(list(buckets), dtype=object)
    covered = np.asarray(covered, dtype=bool)
    result: dict[str, dict[str, float]] = {}
    for bucket in np.unique(labels):
        mask = labels == bucket
        result[str(bucket)] = {
            "n": int(mask.sum()),
            "coverage": float(covered[mask].mean()),
        }
    return result
