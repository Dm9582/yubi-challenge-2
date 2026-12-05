"""Invariant 5: deterministic training, artifact round-trip, batch = single, order-free."""

from __future__ import annotations

import random
from datetime import date

import numpy as np
import pytest

from src.config import set_global_seed
from src.model.ensemble import load_bundle, save_bundle
from src.model.gbm import SpreadGBM
from src.model.recalibration import fit_affine_recalibrator
from tests.helpers import make_request


def _requests():
    return [
        make_request(
            instrument_id=f"DET-{i}",
            issuer_id=f"DET-ISS-{i}",
            rating=rating,
            sector=sector,
            total_assets_cr=1000.0 * (i + 1),
            coupon_rate=5.0 + i,
            maturity_date=date(2032 + i, 1, 15),
        )
        for i, (rating, sector) in enumerate(
            [("AAA", "Technology"), ("A", "Industrials"), ("BBB", "Energy")]
        )
    ]


def _point(response) -> dict[str, float]:
    return {
        "spread": response.point.spread_bps,
        "yield": response.point.yield_pct,
        "clean": response.point.clean_price,
        "dirty": response.point.dirty_price,
        "sigma": response.sigma_bps,
        "ood": response.ood_score,
    }


def _assert_same_point(left, right, atol: float = 1e-9) -> None:
    a, b = _point(left), _point(right)
    for key in a:
        assert a[key] == pytest.approx(b[key], abs=atol), (key, a[key], b[key])


def test_repeated_prediction_is_identical(system) -> None:
    request = _requests()[0]
    first = system.engine.predict_requests([request])[0]
    second = system.engine.predict_requests([request])[0]
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_batch_matches_single_and_is_order_invariant(system) -> None:
    requests = _requests()
    batch = system.engine.predict_requests(requests)
    singles = [system.engine.predict_requests([request])[0] for request in requests]
    for left, right in zip(batch, singles, strict=False):
        _assert_same_point(left, right)

    reordered = system.engine.predict_requests(list(reversed(requests)))
    by_id = {response.instrument_id: response for response in reordered}
    for response in batch:
        _assert_same_point(response, by_id[response.instrument_id])


def test_artifact_round_trip_preserves_predictions(system, tmp_path) -> None:
    path = tmp_path / "model.pkl"
    save_bundle(system.bundle, path)
    restored = load_bundle(path)
    engine = type(system.engine)(restored, system.market)
    request = _requests()[1]
    original = system.engine.predict_requests([request])[0]
    reloaded = engine.predict_requests([request])[0]
    assert original.model_dump(mode="json") == reloaded.model_dump(mode="json")


def test_bundle_pickle_is_path_flavour_independent(system, tmp_path) -> None:
    path = tmp_path / "portable_model.pkl"
    save_bundle(system.bundle, path)
    raw = path.read_bytes()
    assert b"WindowsPath" not in raw
    assert b"PosixPath" not in raw
    restored = load_bundle(path)
    assert restored.config.model == system.bundle.config.model
    assert restored.config.calibration == system.bundle.config.calibration
    assert restored.config.abstention == system.bundle.config.abstention


def test_gbm_fit_is_reproducible(system) -> None:
    X = system.train_frame.X
    y = system.train_frame.y
    first = SpreadGBM(max_iter=60, random_state=7).fit(X, y)
    second = SpreadGBM(max_iter=60, random_state=7).fit(X, y)
    assert np.array_equal(first.predict(X), second.predict(X))


def test_affine_recalibration_is_reproducible(system) -> None:
    frame = system.engine.calibration_frame
    assert frame is not None
    kwargs = {
        "pred": frame["spread_bps"].to_numpy(dtype=float),
        "truth": frame["true_spread_bps"].to_numpy(dtype=float),
        "groups": frame["issuer_id"].to_numpy(dtype=object),
        "n_folds": 2,
    }
    first, first_oof = fit_affine_recalibrator(**kwargs)
    second, second_oof = fit_affine_recalibrator(**kwargs)
    assert first.intercept == second.intercept
    assert first.slope == second.slope
    assert np.array_equal(first_oof, second_oof)


def test_global_seed_controls_every_random_source() -> None:
    set_global_seed(1234)
    first = (random.random(), float(np.random.random()))
    set_global_seed(1234)
    second = (random.random(), float(np.random.random()))
    assert first == second
