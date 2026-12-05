"""Pydantic contracts shared by the data loader, CLI and FastAPI service."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import DAY_COUNTS, RATING_ORDER, SECTOR_NAMES, SENIORITIES

Rating = Literal["AAA", "AA", "A", "BBB", "BB"]
Seniority = Literal["SENIOR_SECURED", "SENIOR_UNSECURED", "SUBORDINATED"]
DayCount = Literal["30/360", "ACT/360", "ACT/365", "ACT/ACT"]


class DataValidationError(ValueError):
    """Raised when a CSV row cannot be validated; carries row and field context."""

    def __init__(self, message: str, *, row: int | None = None, field: str | None = None):
        self.row = row
        self.field = field
        location = []
        if row is not None:
            location.append(f"row={row}")
        if field is not None:
            location.append(f"field={field}")
        prefix = f"[{', '.join(location)}] " if location else ""
        super().__init__(prefix + message)


class DuplicateIDError(DataValidationError):
    """Raised for duplicate primary keys in a reference table."""


class MissingReferenceError(DataValidationError):
    """Raised when a foreign key points at a non-existent record."""


class Issuer(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True, allow_inf_nan=False)

    issuer_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    rating: Rating
    sector: str = Field(min_length=1)
    total_assets_cr: float = Field(gt=0.0)
    country: str = "IN"

    @field_validator("rating")
    @classmethod
    def _rating_known(cls, value: str) -> str:
        if value not in RATING_ORDER:
            raise ValueError(f"rating must be one of {RATING_ORDER}")
        return value

    @field_validator("sector")
    @classmethod
    def _sector_nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("sector must not be blank")
        return value


class Instrument(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True, allow_inf_nan=False)

    instrument_id: str = Field(min_length=1)
    issuer_id: str = Field(min_length=1)
    coupon_rate: float = Field(ge=0.0, le=30.0)
    coupon_frequency: int
    issue_date: date
    maturity_date: date
    seniority: Seniority
    callable: bool = False
    putable: bool = False
    day_count: DayCount = "30/360"
    currency: str = "INR"

    @field_validator("coupon_frequency")
    @classmethod
    def _frequency_supported(cls, value: int) -> int:
        if value not in (1, 2, 4, 12):
            raise ValueError("coupon_frequency must be one of 1, 2, 4, 12")
        return value

    @field_validator("day_count")
    @classmethod
    def _day_count_supported(cls, value: str) -> str:
        if value not in DAY_COUNTS:
            raise ValueError(f"day_count must be one of {DAY_COUNTS}")
        return value

    @model_validator(mode="after")
    def _dates_and_optionality(self) -> Instrument:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        if self.callable and self.putable:
            raise ValueError("callable and putable cannot both be true in this engine")
        return self


class Trade(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True, allow_inf_nan=False)

    trade_id: str = Field(min_length=1)
    instrument_id: str = Field(min_length=1)
    trade_date: date
    yield_pct: float = Field(ge=-10.0, le=50.0)
    trade_size_cr: float = Field(gt=0.0)
    quote_type: str = "TRADE"

    @field_validator("quote_type")
    @classmethod
    def _quote_type_known(cls, value: str) -> str:
        if value not in ("TRADE", "INDICATIVE"):
            raise ValueError("quote_type must be TRADE or INDICATIVE")
        return value


class CurveParams(BaseModel):
    model_config = ConfigDict(extra="ignore")

    date: date
    b0: float
    b1: float
    b2: float
    b3: float
    tau1: float = Field(gt=0.0)
    tau2: float = Field(gt=0.0)


class TruthRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    instrument_id: str
    as_of: date
    split: str
    rating: str
    sector: str
    true_spread_bps: float
    true_yield_pct: float
    true_clean_price: float
    true_dirty_price: float
    liquidity_bucket: str


class PriceRequest(BaseModel):
    """An ad-hoc instrument plus the issuer attributes needed by the model."""

    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )

    instrument_id: str = Field(min_length=1)
    issuer_id: str = Field(min_length=1)
    rating: Rating
    sector: str = Field(min_length=1)
    total_assets_cr: float = Field(gt=0.0)
    coupon_rate: float = Field(ge=0.0, le=30.0)
    coupon_frequency: int
    issue_date: date
    maturity_date: date
    seniority: Seniority
    callable: bool = False
    putable: bool = False
    day_count: DayCount = "30/360"
    currency: str = "INR"
    as_of: date | None = None

    @field_validator("coupon_frequency")
    @classmethod
    def _frequency_supported(cls, value: int) -> int:
        if value not in (1, 2, 4, 12):
            raise ValueError("coupon_frequency must be one of 1, 2, 4, 12")
        return value

    @field_validator("rating")
    @classmethod
    def _rating_known(cls, value: str) -> str:
        if value not in RATING_ORDER:
            raise ValueError(f"rating must be one of {RATING_ORDER}")
        return value

    @field_validator("sector")
    @classmethod
    def _sector_nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("sector must not be blank")
        return value

    @model_validator(mode="after")
    def _dates_and_optionality(self) -> PriceRequest:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        if self.callable and self.putable:
            raise ValueError("callable and putable cannot both be true")
        return self


class IntervalEstimate(BaseModel):
    spread_bps: tuple[float, float]
    yield_pct: tuple[float, float]
    clean_price: tuple[float, float]
    dirty_price: tuple[float, float]


class Driver(BaseModel):
    name: str
    contribution: float
    direction: Literal["UP", "DOWN"]
    detail: str


class ComparableContribution(BaseModel):
    instrument_id: str
    weight: float
    spread_bps: float
    age_days: int


class PointEstimate(BaseModel):
    spread_bps: float
    yield_pct: float
    clean_price: float
    dirty_price: float
    accrued_interest: float


class PriceResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    instrument_id: str
    as_of: date
    point: PointEstimate
    intervals: dict[str, IntervalEstimate]
    sigma_bps: float
    confidence: Literal["HIGH", "LOW"]
    abstain: bool
    reasons: list[str]
    ood_score: float
    drivers: list[Driver]
    comparables: list[ComparableContribution]
    model_version: str = "1.0.0"


class BatchPriceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requests: list[PriceRequest] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def _unique_instrument_ids(self) -> BatchPriceRequest:
        seen: set[str] = set()
        for request in self.requests:
            if request.instrument_id in seen:
                raise ValueError(f"duplicate instrument_id {request.instrument_id!r} in batch")
            seen.add(request.instrument_id)
        return self


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    as_of: date | None = None


class ErrorResponse(BaseModel):
    error: str
    detail: str
    row: int | None = None
    field: str | None = None


__all__ = [
    "BatchPriceRequest",
    "ComparableContribution",
    "CurveParams",
    "DataValidationError",
    "Driver",
    "DuplicateIDError",
    "ErrorResponse",
    "HealthResponse",
    "Instrument",
    "IntervalEstimate",
    "Issuer",
    "MissingReferenceError",
    "PointEstimate",
    "PriceRequest",
    "PriceResponse",
    "Trade",
    "TruthRecord",
    "SECTOR_NAMES",
    "SENIORITIES",
]
