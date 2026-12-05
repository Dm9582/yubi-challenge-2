"""Invariant 10: the model responds to fundamentals, not instrument identifiers."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import numpy as np

from src.data.generator import GeneratorConfig, generate_dataset
from src.model.features import FEATURE_NAMES
from tests.helpers import make_request


def _spread(system, request) -> float:
    return system.engine.predict_requests([request])[0].point.spread_bps


def test_rating_is_monotone_in_the_final_engine(system) -> None:
    base = make_request(instrument_id="SENS-RATING")
    spreads = [
        _spread(system, base.model_copy(update={"rating": rating}))
        for rating in ("AAA", "AA", "A", "BBB", "BB")
    ]
    assert spreads == sorted(spreads)
    assert spreads[-1] - spreads[0] > 20.0


def test_fundamentals_change_the_prediction(system) -> None:
    base = make_request(instrument_id="SENS-BASE")
    larger = base.model_copy(update={"total_assets_cr": base.total_assets_cr * 20.0})
    longer = base.model_copy(update={"maturity_date": date(2045, 1, 15)})
    energy = base.model_copy(update={"sector": "Energy"})
    subordinated = base.model_copy(update={"seniority": "SUBORDINATED"})
    reference = _spread(system, base)
    assert abs(_spread(system, larger) - reference) > 0.5
    assert abs(_spread(system, longer) - reference) > 0.5
    assert abs(_spread(system, energy) - reference) > 0.5
    assert abs(_spread(system, subordinated) - reference) > 0.5


def test_instrument_identifier_is_not_a_feature(system) -> None:
    first = make_request(instrument_id="ARBITRARY-A")
    second = first.model_copy(update={"instrument_id": "ARBITRARY-B"})
    left = system.engine.predict_requests([first])[0]
    right = system.engine.predict_requests([second])[0]
    assert left.point.spread_bps == right.point.spread_bps
    assert left.point.dirty_price == right.point.dirty_price


def test_model_learns_rather_than_memorises(system) -> None:
    point = system.metrics["test"]["point"]
    target_std = system.bundle.train_stats["target_std_bps"]
    assert point["spread_r2"] > 0.5
    assert point["spread_mae_bps"] < 0.5 * target_std
    importance = system.bundle.feature_importance
    assert len(importance) >= 5
    assert all(name in FEATURE_NAMES for name in importance)
    assert sum(value > 0.0 for value in importance.values()) >= 5


def test_generator_is_seeded_and_not_a_fixed_table(tmp_path: Path) -> None:
    def run(seed: int, name: str) -> str:
        target = tmp_path / name
        generate_dataset(
            GeneratorConfig(seed=seed, n_issuers=40, output_dir=str(target))
        )
        payload = (target / "trades.csv").read_bytes()
        return hashlib.sha256(payload).hexdigest()

    first = run(101, "first")
    second = run(101, "second")
    different = run(202, "different")
    assert first == second
    assert first != different
    assert (tmp_path / "first" / "hidden" / "truth.csv").exists()
    assert not (tmp_path / "first" / "trades.csv").read_text(encoding="utf-8").__contains__(
        "true_spread_bps"
    )


def test_prediction_is_not_a_constant(system) -> None:
    predictions = system.test_predictions["spread_bps"].to_numpy(dtype=float)
    assert np.std(predictions) > 10.0
    assert len(np.unique(np.round(predictions, 6))) > 0.9 * len(predictions)
