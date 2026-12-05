"""Invariant 9: regime shift detection, honest static failure and ACI recovery."""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration.conformal import AdaptiveConformal


def test_adaptive_conformal_recovers_after_a_level_shift() -> None:
    rng = np.random.default_rng(5)
    initial = np.abs(rng.normal(loc=0.0, scale=1.0, size=200))
    aci = AdaptiveConformal(
        scores=initial,
        target_alpha=0.10,
        gamma=0.02,
        alpha_min=0.01,
        alpha_max=0.40,
        normalized=False,
        window=200,
    )
    covered = []
    for _ in range(600):
        truth = 8.0 + rng.normal(0.0, 1.0)
        is_covered, low, high = aci.observe(truth, 0.0, 1.0)
        covered.append(is_covered)
        assert low <= 0.0 <= high
    second_half = float(np.mean(covered[300:]))
    assert aci.current_alpha is not None
    assert aci.current_alpha <= 0.15
    assert aci.current_alpha >= 0.01
    assert second_half > 0.75
    assert len(aci.score_buffer) == 200
    assert len(aci.history) == 601
    assert np.isfinite(aci.q())


def test_regime_gate_is_derived_from_the_training_distribution(system) -> None:
    bundle = system.bundle
    stats = bundle.train_stats
    assert bundle.regime_threshold_bps == pytest.approx(stats["market_level_p99_bps"])
    assert stats["market_level_median_bps"] < bundle.regime_threshold_bps
    assert stats["market_level_max_bps"] >= bundle.regime_threshold_bps
    assert bundle.regime_fallback == "comparables"


def test_stress_market_is_flagged_and_uses_the_fallback(system) -> None:
    stress = system.metrics["stress"]
    assert stress["regime"]["shift_share"] == 1.0
    assert stress["regime"]["shift_count"] == stress["n"]
    assert stress["regime"]["point_sources"] == {
        "comparables_regime_fallback": stress["n"]
    }
    assert stress["confidence"]["abstain_rate"] == 1.0
    assert stress["confidence"]["high"] == 0
    assert stress["point"]["spread_mae_bps"] < 120.0
    assert stress["point"]["spread_r2"] > 0.5


def test_gate_ablation_shows_the_ungated_failure(system) -> None:
    ablation = system.metrics["stress_ablation"]
    gated = ablation["gated"]
    ungated = ablation["ungated"]
    assert gated["mae_bps"] < 0.75 * ungated["mae_bps"]
    assert gated["r2"] > 0.5
    assert ungated["r2"] < 0.2
    assert gated["static_coverage_90"] > ungated["static_coverage_90"]
    assert gated["abstain_rate"] == 1.0
    assert ungated["abstain_rate"] < 0.5


def test_static_conformal_fails_under_stress_and_aci_restores_coverage(system) -> None:
    adaptive = system.metrics["adaptive_conformal"]
    static = adaptive["static_coverage"]
    aci = adaptive["aci_coverage"]
    assert static["passes"] is False
    assert static["coverage"] < 0.80
    assert aci["passes"] is True
    assert aci["coverage"] >= 0.85
    assert adaptive["coverage_improvement"] > 0.10
    assert adaptive["aci_mean_width_bps"] > adaptive["static_mean_width_bps"]
    assert adaptive["alpha_final"] < adaptive["alpha_start"]
    assert adaptive["alpha_final"] >= system.bundle.config.calibration.aci_alpha_min
    assert adaptive["alpha_final"] <= system.bundle.config.calibration.aci_alpha_max
    assert adaptive["score_buffer_size"] <= adaptive["window"]
    assert adaptive["first_half_coverage"]["coverage"] > 0.75
    assert (
        adaptive["second_half_coverage"]["coverage"]
        >= adaptive["first_half_coverage"]["coverage"] - 0.05
    )
