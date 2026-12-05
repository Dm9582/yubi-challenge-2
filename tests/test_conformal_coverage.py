"""Invariant 4: finite-sample conformal coverage checked with binomial bands."""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration.conformal import ConformalCalibrator, finite_sample_quantile
from src.metrics.calibration_metrics import coverage_summary


def test_finite_sample_quantile_uses_the_n_plus_one_order_statistic() -> None:
    scores = np.arange(1.0, 11.0)
    assert finite_sample_quantile(scores, 0.10) == 10.0
    assert finite_sample_quantile(scores, 0.20) == 9.0
    assert finite_sample_quantile(scores, 0.01) == np.inf
    assert finite_sample_quantile(np.zeros(0), 0.10) == np.inf
    with pytest.raises(ValueError):
        finite_sample_quantile(scores, 0.0)


def _synthetic_sample(
    rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = rng.normal(size=n)
    pred = 2.0 + 3.0 * x
    sigma = 1.0 + 0.5 * np.abs(x)
    y = pred + sigma * rng.standard_t(df=5, size=n) / np.sqrt(5.0 / 3.0)
    ratings = rng.choice(["AAA_AA", "A", "BBB", "BB"], size=n, p=[0.2, 0.35, 0.3, 0.15])
    liquidity = rng.choice(["ILLIQUID", "LIQUID"], size=n, p=[0.6, 0.4])
    return y, pred, sigma, ratings, liquidity


def test_normalized_conformal_achieves_nominal_coverage() -> None:
    rng = np.random.default_rng(2025)
    levels = (0.50, 0.80, 0.90, 0.95)
    y_cal, pred_cal, sigma_cal, rating_cal, liq_cal = _synthetic_sample(rng, 5000)
    calibrator = ConformalCalibrator(levels=levels, min_group_size=30, normalized=True).fit(
        y_cal, pred_cal, sigma_cal, rating_cal, liq_cal
    )
    y_test, pred_test, sigma_test, rating_test, liq_test = _synthetic_sample(rng, 5000)
    widths: list[float] = []
    for level in levels:
        covered = []
        level_widths = []
        for i in range(len(y_test)):
            low, high = calibrator.interval(
                level,
                float(pred_test[i]),
                float(sigma_test[i]),
                str(rating_test[i]),
                str(liq_test[i]),
            )
            covered.append(low <= y_test[i] <= high)
            level_widths.append(high - low)
        summary = coverage_summary(covered, level, tolerance=0.05)
        assert summary["passes"], (level, summary)
        assert 0.0 <= float(summary["coverage"]) <= 1.0
        assert float(summary["wilson_low"]) <= float(summary["coverage"]) <= float(
            summary["wilson_high"]
        )
        widths.append(float(np.mean(level_widths)))
    assert widths == sorted(widths)


def test_normalized_widths_track_local_uncertainty() -> None:
    rng = np.random.default_rng(11)
    y_cal, pred_cal, sigma_cal, rating_cal, liq_cal = _synthetic_sample(rng, 3000)
    calibrator = ConformalCalibrator(levels=(0.9,), min_group_size=20, normalized=True).fit(
        y_cal, pred_cal, sigma_cal, rating_cal, liq_cal
    )
    widths = np.array(
        [
            calibrator.half_width(0.9, float(s), "A", "LIQUID") * 2.0
            for s in np.linspace(0.5, 3.0, 50)
        ]
    )
    assert np.all(np.diff(widths) > 0.0)
    assert calibrator.q_for(0.9, "A", "LIQUID") >= calibrator.q_global[0.9]


def test_mondrian_quantiles_are_never_below_the_global_quantile() -> None:
    rng = np.random.default_rng(77)
    y_cal, pred_cal, sigma_cal, rating_cal, liq_cal = _synthetic_sample(rng, 2500)
    calibrator = ConformalCalibrator(
        levels=(0.8, 0.9, 0.95), min_group_size=25, normalized=True
    ).fit(y_cal, pred_cal, sigma_cal, rating_cal, liq_cal)
    for level in (0.8, 0.9, 0.95):
        for bucket in ("AAA_AA", "A", "BBB", "BB"):
            assert calibrator.q_for(level, bucket, "LIQUID") >= calibrator.q_global[level]
        assert calibrator.q_global[0.8] <= calibrator.q_global[0.9] <= calibrator.q_global[0.95]


def test_integration_intervals_pass_binomial_bands(system) -> None:
    intervals = system.metrics["test"]["intervals"]
    for key, level in (("50", 0.50), ("80", 0.80), ("90", 0.90), ("95", 0.95)):
        summary = intervals[key]["coverage"]
        assert summary["passes"], (key, summary)
        assert summary["coverage"] >= level - 0.05
        assert summary["coverage"] <= 1.0
        assert summary["wilson_low"] <= summary["coverage"] <= summary["wilson_high"]
        assert intervals[key]["mean_width_bps"] > 0.0
    widths = [intervals[key]["mean_width_bps"] for key in ("50", "80", "90", "95")]
    assert widths == sorted(widths)
    for key in ("90", "95"):
        assert intervals[key]["coverage_by_rating"]
        assert intervals[key]["coverage_by_liquidity"]
        for row in intervals[key]["coverage_by_rating"] + intervals[key][
            "coverage_by_liquidity"
        ]:
            assert row["n"] > 0
            assert 0.0 <= row["coverage"] <= 1.0
