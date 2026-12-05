"""Calibration and point-forecast metrics with finite-sample uncertainty bands."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    p = successes / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return (max(0.0, center - half), min(1.0, center + half))


def coverage_summary(
    covered: Iterable[bool],
    target: float,
    tolerance: float = 0.05,
) -> dict[str, float | int | bool]:
    values = np.asarray(list(covered), dtype=bool)
    n = int(len(values))
    if n == 0:
        return {
            "n": 0,
            "coverage": math.nan,
            "wilson_low": math.nan,
            "wilson_high": math.nan,
            "p_value": math.nan,
            "passes": False,
        }
    successes = int(values.sum())
    observed = successes / n
    low, high = wilson_interval(successes, n)
    p_value = float(binomtest(successes, n, p=target, alternative="less").pvalue)
    passes = bool(observed >= target - tolerance and p_value > 0.01)
    return {
        "n": n,
        "coverage": observed,
        "wilson_low": low,
        "wilson_high": high,
        "p_value": p_value,
        "passes": passes,
    }


def interval_score(
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    level: float,
) -> np.ndarray:
    alpha = 1.0 - level
    width = upper - lower
    penalty_low = (2.0 / alpha) * np.maximum(lower - y, 0.0)
    penalty_high = (2.0 / alpha) * np.maximum(y - upper, 0.0)
    return np.asarray(width + penalty_low + penalty_high, dtype=float)


def pinball_loss(y: np.ndarray, quantile_prediction: np.ndarray, quantile: float) -> float:
    y = np.asarray(y, dtype=float)
    q = np.asarray(quantile_prediction, dtype=float)
    loss = np.where(y >= q, quantile * (y - q), (1.0 - quantile) * (q - y))
    return float(np.mean(loss))


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-9)
    z = (np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sigma
    value = sigma * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    return float(np.mean(value))


def mae(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(prediction) - np.asarray(truth))))


def rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(prediction) - np.asarray(truth)) ** 2)))


def mape(prediction: np.ndarray, truth: np.ndarray, floor: float = 1.0) -> float:
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    denominator = np.maximum(np.abs(truth), floor)
    return float(np.mean(np.abs(prediction - truth) / denominator))


def r2(prediction: np.ndarray, truth: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    denominator = np.sum((truth - truth.mean()) ** 2)
    if denominator <= 0:
        return math.nan
    return float(1.0 - np.sum((truth - prediction) ** 2) / denominator)


def reliability_curve(
    y: np.ndarray,
    predictions: np.ndarray,
    levels: Iterable[float],
    lower: np.ndarray,
    upper: np.ndarray,
) -> list[dict[str, float]]:
    """Coverage at each nominal level, using arrays shaped (n, n_levels)."""

    curve = []
    for j, level in enumerate(levels):
        covered = (y >= lower[:, j]) & (y <= upper[:, j])
        curve.append(
            {
                "nominal": float(level),
                "empirical": float(np.mean(covered)),
                "n": int(len(y)),
            }
        )
    return curve


def coverage_by_group(
    frame: pd.DataFrame,
    level: float,
    group_column: str,
    target: float,
    tolerance: float = 0.05,
) -> list[dict[str, float | int | bool | str]]:
    key = f"covered_{int(round(level * 100))}"
    rows = []
    for group, subset in frame.groupby(group_column, dropna=False):
        summary = coverage_summary(subset[key].to_numpy(dtype=bool), target, tolerance)
        rows.append({"group": str(group), **summary})
    return rows


__all__ = [
    "coverage_by_group",
    "coverage_summary",
    "crps_gaussian",
    "interval_score",
    "mae",
    "mape",
    "pinball_loss",
    "r2",
    "reliability_curve",
    "rmse",
    "wilson_interval",
]
