"""Day-count conventions used by the deterministic cash-flow engine.

The implementation is intentionally explicit rather than delegated to a large
calendar library: every convention below is small, auditable and covered by
hand-computed reference tests.  Date arithmetic is half-open: a coupon period
``[start, end)`` accrues from ``start`` up to but not including ``end``.
"""

from __future__ import annotations

import calendar
from datetime import date

VALID_DAY_COUNTS = ("30/360", "ACT/360", "ACT/365", "ACT/ACT")


def is_end_of_month(value: date) -> bool:
    return value.day == calendar.monthrange(value.year, value.month)[1]


def is_leap_year(year: int) -> bool:
    return calendar.isleap(year)


def add_months(value: date, months: int, *, preserve_eom: bool = False) -> date:
    """Add calendar months, optionally preserving end-of-month semantics.

    ``preserve_eom`` is what makes a bond issued on 31-Aug roll to 28-Feb (or
    29-Feb in a leap year) rather than drifting to 28-Feb permanently.
    """

    month_index = value.year * 12 + (value.month - 1) + months
    year, month0 = divmod(month_index, 12)
    month = month0 + 1
    last_day = calendar.monthrange(year, month)[1]
    day = (
        last_day
        if preserve_eom and is_end_of_month(value)
        else min(value.day, last_day)
    )
    return date(year, month, day)


def year_fraction(start: date, end: date, convention: str) -> float:
    """Return the accrual fraction between two dates under ``convention``."""

    if convention not in VALID_DAY_COUNTS:
        raise ValueError(f"unsupported day-count convention: {convention}")
    if end < start:
        return -year_fraction(end, start, convention)
    if end == start:
        return 0.0

    if convention == "30/360":
        return _thirty_360(start, end)
    days = (end - start).days
    if convention == "ACT/360":
        return days / 360.0
    if convention == "ACT/365":
        return days / 365.0
    return _act_act_isda(start, end)


def _thirty_360(start: date, end: date) -> float:
    """US 30/360 (bond basis), including the February end-of-month rules."""

    d1 = start.day
    d2 = end.day
    start_eom_feb = start.month == 2 and is_end_of_month(start)
    end_eom_feb = end.month == 2 and is_end_of_month(end)

    if start_eom_feb:
        d1 = 30
    if end_eom_feb and start_eom_feb:
        d2 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return (360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)) / 360.0


def _act_act_isda(start: date, end: date) -> float:
    """ACT/ACT ISDA: split the interval by calendar year, 365 or 366 denominator."""

    total = 0.0
    for year in range(start.year, end.year + 1):
        year_start = date(year, 1, 1)
        year_end = date(year + 1, 1, 1)
        segment_start = max(start, year_start)
        segment_end = min(end, year_end)
        if segment_end > segment_start:
            denominator = 366.0 if is_leap_year(year) else 365.0
            total += (segment_end - segment_start).days / denominator
    return total
