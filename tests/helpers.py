"""Small builders shared by tests; deliberately independent of production paths."""

from __future__ import annotations

from datetime import date
from typing import Any

from src.schemas import PriceRequest


def make_request(**overrides: Any) -> PriceRequest:
    payload: dict[str, Any] = {
        "instrument_id": "TEST-INS-1",
        "issuer_id": "TEST-ISS-1",
        "rating": "A",
        "sector": "Industrials",
        "total_assets_cr": 5000.0,
        "coupon_rate": 7.5,
        "coupon_frequency": 2,
        "issue_date": date(2021, 1, 15),
        "maturity_date": date(2031, 1, 15),
        "seniority": "SENIOR_UNSECURED",
        "callable": False,
        "putable": False,
        "day_count": "30/360",
        "currency": "INR",
        "as_of": date(2025, 1, 15),
    }
    payload.update(overrides)
    return PriceRequest(**payload)
