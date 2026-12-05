"""Deterministic fixed-income pricer.

Design choice: all discounting uses continuous compounding with an ACT/365F
time axis.  Coupon accrual still respects the instrument's contractual
day-count convention.  Continuous compounding is the only convention that is
exactly additive with the zero curve (``curve + spread``), which is essential
for a model that predicts spreads rather than prices.  Float64 is used because
the output is a valuation, not a ledger posting; round-trip tolerances are
tested at 1e-10, far tighter than any market quotation precision.

Callable/putable bonds are valued with a deterministic yield-to-worst
approximation: the issuer is assumed to call at par on the first eligible
coupon date if that minimises value, and the investor is assumed to put at par
if that maximises value.  This keeps the option treatment transparent and
consistent between the synthetic truth and the inference engine.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from .curve import Curve
from .schedule import (
    Schedule,
    accrued_interest,
    build_schedule,
    cashflows_after,
    cashflows_to_date,
    option_dates,
)


@dataclass(frozen=True)
class BondSpec:
    coupon_rate: float
    coupon_frequency: int
    issue_date: date
    maturity_date: date
    day_count: str = "30/360"
    callable: bool = False
    putable: bool = False
    redemption: float = 100.0

    @property
    def schedule(self) -> Schedule:
        return _schedule_cached(
            self.issue_date,
            self.maturity_date,
            self.coupon_frequency,
            self.day_count,
            self.coupon_rate,
        )

    @property
    def is_zero_coupon(self) -> bool:
        return self.coupon_rate == 0.0


@lru_cache(maxsize=8192)
def _schedule_cached(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    day_count: str,
    coupon_rate: float,
) -> Schedule:
    return build_schedule(issue_date, maturity_date, frequency, day_count, coupon_rate)


def _year_fraction(settlement: date, cashflow_date: date) -> float:
    return max((cashflow_date - settlement).days, 0) / 365.0


def _present_value(
    flows: tuple,
    settlement: date,
    rate_fn: Callable[[float], float],
) -> float:
    value = 0.0
    for flow in flows:
        t = _year_fraction(settlement, flow.date)
        value += flow.amount * np.exp(-rate_fn(t) * t)
    return float(value)


def _scenario_dates(spec: BondSpec, settlement: date) -> tuple[date, ...]:
    if spec.callable or spec.putable:
        # A call/put that has already passed is not a live option.  Without
        # this filter the empty cash-flow set has zero PV and the callable
        # minimum incorrectly collapses to zero.
        return tuple(d for d in option_dates(spec.schedule) if d > settlement)
    return ()


def _price_with_rate(
    spec: BondSpec,
    settlement: date,
    rate_fn: Callable[[float], float],
) -> float:
    if settlement > spec.maturity_date:
        raise ValueError("cannot price an instrument after maturity")
    if settlement == spec.maturity_date:
        return float(spec.redemption)
    if settlement < spec.issue_date:
        raise ValueError("cannot price before issue date")

    straight = _present_value(cashflows_after(spec.schedule, settlement, spec.redemption), settlement, rate_fn)
    scenarios = _scenario_dates(spec, settlement)
    if not scenarios:
        return straight

    values = [straight]
    for scenario_date in scenarios:
        flows = cashflows_to_date(spec.schedule, settlement, scenario_date, spec.redemption)
        values.append(_present_value(flows, settlement, rate_fn))
    return float(min(values) if spec.callable else max(values))


def price_from_yield(spec: BondSpec, settlement: date, ytm_pct: float) -> float:
    """Dirty price per 100 face for a continuously compounded yield in percent."""

    y = float(ytm_pct) / 100.0
    return _price_with_rate(spec, settlement, lambda _t: y)


def clean_price_from_yield(spec: BondSpec, settlement: date, ytm_pct: float) -> float:
    return price_from_yield(spec, settlement, ytm_pct) - accrued_interest(
        spec.schedule, settlement, spec.coupon_rate
    )


def price_from_spread(
    spec: BondSpec,
    settlement: date,
    curve: Curve,
    spread_bps: float,
) -> float:
    """Dirty price from a continuously compounded OAS spread over the curve."""

    spread = float(spread_bps) / 10_000.0
    return _price_with_rate(spec, settlement, lambda t: curve.zero(t) + spread)


def clean_price_from_spread(
    spec: BondSpec,
    settlement: date,
    curve: Curve,
    spread_bps: float,
) -> float:
    return price_from_spread(spec, settlement, curve, spread_bps) - accrued_interest(
        spec.schedule, settlement, spec.coupon_rate
    )


def _bracket_solve(
    objective: Callable[[float], float],
    lower: float,
    upper: float,
    *,
    lower_limit: float,
    upper_limit: float,
    xtol: float = 1e-14,
) -> float:
    f_lower = objective(lower)
    f_upper = objective(upper)
    while f_lower * f_upper > 0 and lower > lower_limit:
        lower = max(lower_limit, lower - max(1.0, abs(lower)))
        f_lower = objective(lower)
    while f_lower * f_upper > 0 and upper < upper_limit:
        upper = min(upper_limit, upper + max(1.0, abs(upper)))
        f_upper = objective(upper)
    if f_lower * f_upper > 0:
        raise ValueError("could not bracket a solution for the requested price")
    return float(brentq(objective, lower, upper, xtol=xtol, rtol=1e-14, maxiter=250))


def yield_from_price(spec: BondSpec, settlement: date, dirty_price: float) -> float:
    """Continuously compounded yield in percent that reproduces ``dirty_price``."""

    target = float(dirty_price)
    if target <= 0 or not np.isfinite(target):
        raise ValueError("dirty_price must be finite and positive")
    if settlement >= spec.maturity_date:
        return 0.0
    # ``price_from_yield`` accepts percent; solve directly in percent to avoid
    # a unit mismatch between the bracket and the returned value.
    return _bracket_solve(
        lambda value: price_from_yield(spec, settlement, value) - target,
        lower=-50.0,
        upper=200.0,
        lower_limit=-500.0,
        upper_limit=1000.0,
    )


def spread_from_price(
    spec: BondSpec,
    settlement: date,
    curve: Curve,
    dirty_price: float,
) -> float:
    """OAS in bps that reproduces ``dirty_price`` on the supplied curve."""

    target = float(dirty_price)
    if target <= 0 or not np.isfinite(target):
        raise ValueError("dirty_price must be finite and positive")
    if settlement >= spec.maturity_date:
        return 0.0
    return _bracket_solve(
        lambda value: price_from_spread(spec, settlement, curve, value) - target,
        lower=-500.0,
        upper=2000.0,
        lower_limit=-10_000.0,
        upper_limit=20_000.0,
    )


def accrued(spec: BondSpec, settlement: date) -> float:
    return accrued_interest(spec.schedule, settlement, spec.coupon_rate)


def duration_convexity(
    spec: BondSpec,
    settlement: date,
    ytm_pct: float,
) -> tuple[float, float, float]:
    """Macaulay duration, modified duration and convexity (continuous yield)."""

    if settlement >= spec.maturity_date:
        return 0.0, 0.0, 0.0
    y = ytm_pct / 100.0
    flows = cashflows_after(spec.schedule, settlement, spec.redemption)
    pv = 0.0
    weighted = 0.0
    weighted_sq = 0.0
    for flow in flows:
        t = _year_fraction(settlement, flow.date)
        value = flow.amount * np.exp(-y * t)
        pv += value
        weighted += t * value
        weighted_sq += t * t * value
    if pv <= 0:
        return 0.0, 0.0, 0.0
    macaulay = weighted / pv
    convexity = weighted_sq / pv
    return float(macaulay), float(macaulay), float(convexity)


def price_interval_from_spread(
    spec: BondSpec,
    settlement: date,
    curve: Curve,
    spread_low_bps: float,
    spread_high_bps: float,
) -> tuple[float, float]:
    """Return (low price, high price) for a spread interval.

    Higher spread means lower price, so the ordering is intentionally reversed.
    """

    high_price = price_from_spread(spec, settlement, curve, spread_low_bps)
    low_price = price_from_spread(spec, settlement, curve, spread_high_bps)
    return float(min(low_price, high_price)), float(max(low_price, high_price))
