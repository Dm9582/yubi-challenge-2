"""Deterministic coupon schedules, accrual and cash-flow generation.

The schedule is anchored at maturity and stepped backwards in calendar months.
If the issue date does not land on the regular grid, the first period is kept
odd (short or long); if the final date is irregular for any reason the final
coupon uses its actual day-count fraction.  This is deliberately data-driven:
no instrument-specific dates or coupons are hardcoded.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise

from .daycount import add_months, is_end_of_month, year_fraction


@dataclass(frozen=True)
class CouponPeriod:
    start: date
    end: date
    fraction: float
    coupon_amount: float


@dataclass(frozen=True)
class CashFlow:
    date: date
    amount: float
    kind: str  # COUPON or REDEMPTION


@dataclass(frozen=True)
class Schedule:
    issue_date: date
    maturity_date: date
    frequency: int
    day_count: str
    periods: tuple[CouponPeriod, ...]

    @property
    def coupon_dates(self) -> tuple[date, ...]:
        return tuple(p.end for p in self.periods)


def build_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    day_count: str,
    coupon_rate: float,
) -> Schedule:
    if maturity_date <= issue_date:
        raise ValueError("maturity_date must be after issue_date")
    if frequency not in (1, 2, 4, 12):
        raise ValueError("frequency must be one of 1, 2, 4, 12")
    if coupon_rate < 0:
        raise ValueError("coupon_rate must be non-negative")

    months = 12 // frequency
    preserve_eom = is_end_of_month(maturity_date)

    backwards: list[date] = [maturity_date]
    cursor = maturity_date
    while True:
        candidate = add_months(cursor, -months, preserve_eom=preserve_eom)
        if candidate <= issue_date:
            break
        backwards.append(candidate)
        cursor = candidate
    backwards.reverse()

    dates: list[date] = []
    if backwards[0] > issue_date:
        dates.append(issue_date)
    dates.extend(backwards)
    # The first regular date can equal the issue date; avoid a zero-length period.
    if len(dates) > 1 and dates[0] == dates[1]:
        dates = dates[1:]
    if len(dates) < 2:
        dates = [issue_date, maturity_date]

    periods = []
    for start, end in pairwise(dates):
        fraction = year_fraction(start, end, day_count)
        periods.append(
            CouponPeriod(
                start=start,
                end=end,
                fraction=fraction,
                coupon_amount=coupon_rate * fraction,
            )
        )
    return Schedule(issue_date, maturity_date, frequency, day_count, tuple(periods))


def accrued_interest(schedule: Schedule, settlement: date, coupon_rate: float) -> float:
    """Accrued coupon per 100 face, using the period containing settlement."""

    if coupon_rate == 0.0:
        return 0.0
    if settlement <= schedule.issue_date:
        return 0.0
    if settlement >= schedule.maturity_date:
        return 0.0
    for period in schedule.periods:
        if period.start <= settlement < period.end:
            fraction = year_fraction(period.start, settlement, schedule.day_count)
            return coupon_rate * fraction
    return 0.0


def cashflows_after(schedule: Schedule, settlement: date, redemption: float = 100.0) -> tuple[CashFlow, ...]:
    """All coupons strictly after settlement plus redemption at maturity."""

    if settlement >= schedule.maturity_date:
        return ()
    flows: list[CashFlow] = []
    for period in schedule.periods:
        if period.end > settlement and period.coupon_amount > 0:
            flows.append(CashFlow(period.end, period.coupon_amount, "COUPON"))
    flows.append(CashFlow(schedule.maturity_date, redemption, "REDEMPTION"))
    return tuple(flows)


def cashflows_to_date(
    schedule: Schedule,
    settlement: date,
    redemption_date: date,
    redemption: float = 100.0,
) -> tuple[CashFlow, ...]:
    """Coupons up to a call/put/maturity date plus redemption on that date."""

    if redemption_date < settlement:
        return ()
    flows: list[CashFlow] = []
    for period in schedule.periods:
        if (
            period.end > settlement
            and period.end <= redemption_date
            and period.coupon_amount > 0
        ):
            flows.append(CashFlow(period.end, period.coupon_amount, "COUPON"))
    flows.append(CashFlow(redemption_date, redemption, "REDEMPTION"))
    return tuple(flows)


def first_call_date(schedule: Schedule, minimum_years: float = 1.0) -> date | None:
    """First coupon date at least ``minimum_years`` after issue, if any."""

    threshold = schedule.issue_date + timedelta(days=int(round(365 * minimum_years)))
    for coupon_date in schedule.coupon_dates:
        if coupon_date >= threshold and coupon_date < schedule.maturity_date:
            return coupon_date
    return None


def option_dates(schedule: Schedule, minimum_years: float = 1.0) -> tuple[date, ...]:
    threshold = schedule.issue_date + timedelta(days=int(round(365 * minimum_years)))
    return tuple(d for d in schedule.coupon_dates if d >= threshold and d < schedule.maturity_date)
