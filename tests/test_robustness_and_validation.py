"""Invariant 8: adversarial CSV inputs, schema validation and extreme-but-valid requests."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.config import AppConfig
from src.data.loader import (
    DataValidationError,
    DuplicateIDError,
    load_market,
    load_price_requests,
)
from src.schemas import BatchPriceRequest
from tests.helpers import make_request


def _copy_market(tmp_path: Path, config: AppConfig) -> Path:
    target = tmp_path / "market"
    shutil.copytree(config.data_dir, target)
    return target


def test_invalid_rating_is_rejected_with_context(tmp_path: Path, base_config: AppConfig) -> None:
    root = _copy_market(tmp_path, base_config)
    issuers = pd.read_csv(root / "issuers.csv")
    issuers.loc[0, "rating"] = "CCC"
    issuers.to_csv(root / "issuers.csv", index=False)
    with pytest.raises(DataValidationError) as excinfo:
        load_market(root, date.fromisoformat(base_config.as_of))
    assert "rating" in str(excinfo.value).lower()


def test_duplicate_primary_key_is_rejected(tmp_path: Path, base_config: AppConfig) -> None:
    root = _copy_market(tmp_path, base_config)
    instruments = pd.read_csv(root / "instruments.csv")
    instruments = pd.concat([instruments, instruments.iloc[[0]]], ignore_index=True)
    instruments.to_csv(root / "instruments.csv", index=False)
    with pytest.raises(DuplicateIDError):
        load_market(root, date.fromisoformat(base_config.as_of))


def test_unknown_foreign_key_is_rejected(tmp_path: Path, base_config: AppConfig) -> None:
    root = _copy_market(tmp_path, base_config)
    trades = pd.read_csv(root / "trades.csv")
    trades.loc[0, "instrument_id"] = "DOES-NOT-EXIST"
    trades.to_csv(root / "trades.csv", index=False)
    with pytest.raises(DataValidationError):
        load_market(root, date.fromisoformat(base_config.as_of))


def test_maturity_before_issue_is_rejected(tmp_path: Path, base_config: AppConfig) -> None:
    root = _copy_market(tmp_path, base_config)
    instruments = pd.read_csv(root / "instruments.csv")
    instruments.loc[0, "maturity_date"] = "2000-01-01"
    instruments.to_csv(root / "instruments.csv", index=False)
    with pytest.raises(DataValidationError):
        load_market(root, date.fromisoformat(base_config.as_of))


def test_unsupported_coupon_frequency_is_rejected(tmp_path: Path, base_config: AppConfig) -> None:
    root = _copy_market(tmp_path, base_config)
    instruments = pd.read_csv(root / "instruments.csv")
    instruments.loc[0, "coupon_frequency"] = 3
    instruments.to_csv(root / "instruments.csv", index=False)
    with pytest.raises(DataValidationError):
        load_market(root, date.fromisoformat(base_config.as_of))


def test_non_finite_numeric_field_is_rejected(tmp_path: Path, base_config: AppConfig) -> None:
    root = _copy_market(tmp_path, base_config)
    issuers = pd.read_csv(root / "issuers.csv")
    issuers.loc[0, "total_assets_cr"] = np.nan
    issuers.to_csv(root / "issuers.csv", index=False)
    with pytest.raises(DataValidationError):
        load_market(root, date.fromisoformat(base_config.as_of))


def test_price_request_schema_rejects_adversarial_fields() -> None:
    with pytest.raises(ValidationError):
        make_request(rating="CCC")
    with pytest.raises(ValidationError):
        make_request(callable=True, putable=True)
    with pytest.raises(ValidationError):
        make_request(total_assets_cr=0.0)
    with pytest.raises(ValidationError):
        make_request(total_assets_cr=float("inf"))
    with pytest.raises(ValidationError):
        make_request(coupon_frequency=3)
    with pytest.raises(ValidationError):
        make_request(issue_date=date(2035, 1, 1), maturity_date=date(2030, 1, 1))
    with pytest.raises(ValidationError):
        make_request(extra_field=1)


def test_batch_schema_rejects_duplicate_ids() -> None:
    first = make_request(instrument_id="DUP")
    second = make_request(instrument_id="DUP", rating="BBB")
    with pytest.raises(ValidationError):
        BatchPriceRequest(requests=[first, second])
    with pytest.raises(ValidationError):
        BatchPriceRequest(requests=[])


def test_extreme_but_valid_requests_remain_finite(system) -> None:
    requests = [
        make_request(
            instrument_id="EXTREME-ZERO",
            total_assets_cr=1e-6,
            coupon_rate=0.0,
            maturity_date=date(2075, 1, 15),
        ),
        make_request(
            instrument_id="EXTREME-HUGE",
            total_assets_cr=1e12,
            coupon_rate=30.0,
            rating="BB",
            seniority="SUBORDINATED",
            maturity_date=date(2055, 1, 15),
        ),
    ]
    responses = system.engine.predict_requests(requests)
    for response in responses:
        assert np.isfinite(response.point.spread_bps)
        assert np.isfinite(response.point.dirty_price)
        assert response.point.dirty_price > 0.0
        assert response.sigma_bps > 0.0
        for interval in response.intervals.values():
            assert all(np.isfinite(value) for value in interval.spread_bps)
            assert interval.spread_bps[0] <= interval.spread_bps[1]
            assert all(value > 0.0 for value in interval.dirty_price)


def test_impossible_settlement_dates_raise_cleanly(system) -> None:
    after_maturity = make_request(
        instrument_id="AFTER-MATURITY",
        as_of=date(2040, 1, 15),
    )
    with pytest.raises(ValueError):
        system.engine.predict_requests([after_maturity])
    before_issue = make_request(
        instrument_id="BEFORE-ISSUE",
        issue_date=date(2026, 1, 15),
        maturity_date=date(2036, 1, 15),
    )
    with pytest.raises(ValueError):
        system.engine.predict_requests([before_issue])


def test_price_request_csv_validation(tmp_path: Path) -> None:
    valid = pd.DataFrame(
        [
            make_request(instrument_id="CSV-1").model_dump(mode="json"),
            make_request(instrument_id="CSV-2", rating="BBB").model_dump(mode="json"),
        ]
    )
    path = tmp_path / "requests.csv"
    valid.to_csv(path, index=False)
    requests = load_price_requests(path)
    assert [request.instrument_id for request in requests] == ["CSV-1", "CSV-2"]

    duplicate = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
    duplicate.to_csv(path, index=False)
    with pytest.raises(DuplicateIDError):
        load_price_requests(path)

    broken = valid.drop(columns=["rating"])
    broken.to_csv(path, index=False)
    with pytest.raises(DataValidationError):
        load_price_requests(path)
