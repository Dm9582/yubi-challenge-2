"""Invariant 3: hand-computed day-count fractions and EOM schedule behavior."""

from __future__ import annotations

from datetime import date

import pytest

from src.pricing.daycount import add_months, year_fraction
from src.pricing.schedule import (
    accrued_interest,
    build_schedule,
    cashflows_after,
    first_call_date,
    option_dates,
)


def test_act_365_uses_calendar_days_over_365() -> None:
    assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), "ACT/365") == 1.0
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/365") == 366 / 365
    assert year_fraction(date(2023, 1, 1), date(2023, 7, 1), "ACT/365") == 181 / 365


def test_act_360_uses_a_fixed_360_denominator() -> None:
    assert year_fraction(date(2023, 1, 1), date(2023, 7, 1), "ACT/360") == 181 / 360
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/360") == 366 / 360


def test_act_act_isda_splits_at_calendar_boundaries() -> None:
    expected = 184 / 365 + 182 / 366
    assert year_fraction(date(2023, 7, 1), date(2024, 7, 1), "ACT/ACT") == pytest.approx(
        expected, abs=1e-15
    )
    assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), "ACT/ACT") == 1.0
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT") == 1.0


def test_thirty_360_reference_cases() -> None:
    assert year_fraction(date(2023, 1, 15), date(2023, 7, 15), "30/360") == 0.5
    assert year_fraction(date(2023, 1, 31), date(2023, 2, 28), "30/360") == 28 / 360
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 31), "30/360") == 30 / 360
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), "30/360") == 1.0
    assert year_fraction(date(2023, 1, 31), date(2023, 3, 31), "30/360") == 60 / 360


def test_year_fraction_is_antisymmetric_and_rejects_unknown_conventions() -> None:
    start, end = date(2023, 2, 28), date(2023, 5, 31)
    for convention in ("30/360", "ACT/360", "ACT/365", "ACT/ACT"):
        assert year_fraction(start, end, convention) == pytest.approx(
            -year_fraction(end, start, convention)
        )
    with pytest.raises(ValueError):
        year_fraction(start, end, "ACT/364")


def test_add_months_preserves_eom_only_when_requested() -> None:
    assert add_months(date(2024, 1, 31), 1, preserve_eom=True) == date(2024, 2, 29)
    assert add_months(date(2024, 1, 31), 1, preserve_eom=False) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1, preserve_eom=True) == date(2023, 2, 28)
    assert add_months(date(2023, 8, 31), 1, preserve_eom=True) == date(2023, 9, 30)
    assert add_months(date(2023, 8, 31), -6, preserve_eom=True) == date(2023, 2, 28)


def test_semiannual_schedule_preserves_end_of_month() -> None:
    schedule = build_schedule(
        date(2023, 1, 31), date(2025, 1, 31), 2, "30/360", coupon_rate=7.0
    )
    assert schedule.coupon_dates == (
        date(2023, 7, 31),
        date(2024, 1, 31),
        date(2024, 7, 31),
        date(2025, 1, 31),
    )
    assert all(period.fraction == pytest.approx(0.5) for period in schedule.periods)


def test_odd_first_coupon_is_a_short_stub() -> None:
    schedule = build_schedule(
        date(2023, 4, 15), date(2024, 9, 30), 2, "30/360", coupon_rate=8.0
    )
    assert schedule.periods[0].end == date(2023, 9, 30)
    assert schedule.periods[0].fraction == pytest.approx(165 / 360)
    assert schedule.periods[-1].end == date(2024, 9, 30)
    assert schedule.periods[-1].fraction == pytest.approx(0.5)


def test_accrual_is_zero_at_issue_and_on_coupon_dates() -> None:
    schedule = build_schedule(
        date(2020, 1, 15), date(2030, 1, 15), 2, "30/360", coupon_rate=7.5
    )
    assert accrued_interest(schedule, date(2020, 1, 15), 7.5) == 0.0
    assert accrued_interest(schedule, date(2025, 1, 15), 7.5) == 0.0
    assert accrued_interest(schedule, date(2025, 4, 15), 7.5) == pytest.approx(
        7.5 * 90 / 360
    )


def test_cashflows_are_strictly_after_settlement() -> None:
    schedule = build_schedule(
        date(2020, 1, 15), date(2030, 1, 15), 2, "30/360", coupon_rate=7.5
    )
    flows = cashflows_after(schedule, date(2025, 1, 15), redemption=100.0)
    assert all(flow.date > date(2025, 1, 15) for flow in flows)
    assert flows[-1].kind == "REDEMPTION"
    assert flows[-1].amount == 100.0


def test_call_dates_start_after_one_year_and_before_maturity() -> None:
    schedule = build_schedule(
        date(2020, 1, 15), date(2030, 1, 15), 2, "30/360", coupon_rate=7.5
    )
    first = first_call_date(schedule, minimum_years=1.0)
    assert first == date(2021, 1, 15)
    dates = option_dates(schedule, minimum_years=1.0)
    assert dates[0] == date(2021, 1, 15)
    assert dates[-1] < schedule.maturity_date
