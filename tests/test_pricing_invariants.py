"""Invariant 2: price positivity, price-yield monotonicity and exact round-trips."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.pricing.bond import (
    BondSpec,
    accrued,
    clean_price_from_yield,
    duration_convexity,
    price_from_spread,
    price_from_yield,
    price_interval_from_spread,
    spread_from_price,
    yield_from_price,
)
from src.pricing.curve import NSSCurve

SETTLEMENT = date(2025, 1, 15)
CURVE = NSSCurve(b0=0.071, b1=-0.018, b2=0.006, b3=-0.003, tau1=2.4, tau2=8.0)
STRAIGHT = BondSpec(
    coupon_rate=7.5,
    coupon_frequency=2,
    issue_date=date(2020, 1, 15),
    maturity_date=date(2032, 1, 15),
    day_count="30/360",
)
ZERO = BondSpec(
    coupon_rate=0.0,
    coupon_frequency=2,
    issue_date=date(2024, 1, 15),
    maturity_date=date(2034, 1, 15),
    day_count="ACT/365",
)
CALLABLE = BondSpec(
    coupon_rate=8.0,
    coupon_frequency=2,
    issue_date=date(2020, 1, 15),
    maturity_date=date(2035, 1, 15),
    day_count="30/360",
    callable=True,
)
PUTABLE = BondSpec(
    coupon_rate=6.0,
    coupon_frequency=2,
    issue_date=date(2020, 1, 15),
    maturity_date=date(2035, 1, 15),
    day_count="30/360",
    putable=True,
)


@pytest.mark.parametrize("spec", [STRAIGHT, ZERO, CALLABLE, PUTABLE])
@pytest.mark.parametrize("ytm", [-5.0, 0.0, 3.0, 7.5, 15.0, 25.0])
def test_price_is_finite_and_positive(spec: BondSpec, ytm: float) -> None:
    price = price_from_yield(spec, SETTLEMENT, ytm)
    assert np.isfinite(price)
    assert price > 0.0


@pytest.mark.parametrize("spec", [STRAIGHT, ZERO, CALLABLE, PUTABLE])
@pytest.mark.parametrize("spread", [-100.0, 0.0, 250.0, 900.0])
def test_spread_price_is_finite_and_positive(spec: BondSpec, spread: float) -> None:
    price = price_from_spread(spec, SETTLEMENT, CURVE, spread)
    assert np.isfinite(price)
    assert price > 0.0


def test_price_decreases_with_yield() -> None:
    yields = np.linspace(-2.0, 25.0, 41)
    prices = np.array([price_from_yield(STRAIGHT, SETTLEMENT, y) for y in yields])
    assert np.all(np.diff(prices) < 0.0)


def test_price_decreases_with_spread() -> None:
    spreads = np.linspace(-100.0, 1500.0, 41)
    prices = np.array([price_from_spread(STRAIGHT, SETTLEMENT, CURVE, s) for s in spreads])
    assert np.all(np.diff(prices) < 0.0)


@pytest.mark.parametrize("ytm", [0.25, 3.0, 7.5, 12.0, 19.0])
def test_yield_round_trip(ytm: float) -> None:
    dirty = price_from_yield(STRAIGHT, SETTLEMENT, ytm)
    recovered = yield_from_price(STRAIGHT, SETTLEMENT, dirty)
    assert recovered == pytest.approx(ytm, abs=1e-8)


@pytest.mark.parametrize("spread", [-50.0, 0.0, 250.0, 1200.0])
def test_spread_round_trip(spread: float) -> None:
    dirty = price_from_spread(STRAIGHT, SETTLEMENT, CURVE, spread)
    recovered = spread_from_price(STRAIGHT, SETTLEMENT, CURVE, dirty)
    assert recovered == pytest.approx(spread, abs=1e-6)


def test_clean_price_is_dirty_minus_accrued() -> None:
    dirty = price_from_yield(STRAIGHT, SETTLEMENT, 7.5)
    clean = clean_price_from_yield(STRAIGHT, SETTLEMENT, 7.5)
    assert clean == pytest.approx(dirty - accrued(STRAIGHT, SETTLEMENT), abs=1e-12)


def test_accrued_is_bounded_and_resets_on_coupon_date() -> None:
    coupon = 7.5 / 2.0
    mid_period = accrued(STRAIGHT, date(2025, 4, 15))
    assert 0.0 <= mid_period <= coupon
    assert accrued(STRAIGHT, date(2025, 7, 15)) == pytest.approx(0.0, abs=1e-12)
    assert accrued(ZERO, SETTLEMENT) == 0.0


def test_callable_is_cheaper_and_putable_is_richer_than_straight() -> None:
    base = price_from_yield(
        BondSpec(
            coupon_rate=CALLABLE.coupon_rate,
            coupon_frequency=2,
            issue_date=CALLABLE.issue_date,
            maturity_date=CALLABLE.maturity_date,
            day_count="30/360",
        ),
        SETTLEMENT,
        7.0,
    )
    assert price_from_yield(CALLABLE, SETTLEMENT, 7.0) <= base + 1e-9
    put_base = price_from_yield(
        BondSpec(
            coupon_rate=PUTABLE.coupon_rate,
            coupon_frequency=2,
            issue_date=PUTABLE.issue_date,
            maturity_date=PUTABLE.maturity_date,
            day_count="30/360",
        ),
        SETTLEMENT,
        7.0,
    )
    assert price_from_yield(PUTABLE, SETTLEMENT, 7.0) >= put_base - 1e-9


def test_spread_interval_maps_to_reversed_price_interval() -> None:
    low, high = price_interval_from_spread(STRAIGHT, SETTLEMENT, CURVE, 150.0, 450.0)
    assert 0.0 < low < high
    midpoint = price_from_spread(STRAIGHT, SETTLEMENT, CURVE, 300.0)
    assert low <= midpoint <= high


def test_duration_and_convexity_are_positive() -> None:
    macaulay, modified, convexity = duration_convexity(STRAIGHT, SETTLEMENT, 7.5)
    assert 0.0 < macaulay == pytest.approx(modified)
    assert convexity > 0.0


def test_errors_for_non_positive_price_and_post_maturity_settlement() -> None:
    with pytest.raises(ValueError):
        yield_from_price(STRAIGHT, SETTLEMENT, 0.0)
    with pytest.raises(ValueError):
        spread_from_price(STRAIGHT, SETTLEMENT, CURVE, -5.0)
    with pytest.raises(ValueError):
        price_from_yield(STRAIGHT, date(2040, 1, 1), 7.0)
