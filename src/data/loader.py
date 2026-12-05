"""CSV data access layer with explicit, typed validation.

The loader is the only place that knows about on-disk schemas.  Downstream
feature code receives validated dataframes and a curve provider; hidden truth
is loaded by a separate function and is never merged into features.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from ..pricing.curve import CurveHistory, ObservedCurveHistory
from ..schemas import (
    CurveParams,
    DataValidationError,
    DuplicateIDError,
    Instrument,
    Issuer,
    MissingReferenceError,
    PriceRequest,
    Trade,
    TruthRecord,
)

TRUTH_COLUMNS = {
    "true_spread_bps",
    "true_yield_pct",
    "true_clean_price",
    "true_dirty_price",
    "latent_spread_bps",
    "hidden_spread_bps",
}


@dataclass(frozen=True)
class MarketData:
    issuers: pd.DataFrame
    instruments: pd.DataFrame
    trades: pd.DataFrame
    curve_history: CurveHistory | ObservedCurveHistory
    as_of: date
    splits: pd.DataFrame | None = None

    def issuer_map(self) -> dict[str, dict[str, Any]]:
        return {str(row.issuer_id): row._asdict() for row in self.issuers.itertuples(index=False)}

    def instrument_map(self) -> dict[str, dict[str, Any]]:
        return {str(row.instrument_id): row._asdict() for row in self.instruments.itertuples(index=False)}


def load_market(data_dir: str | Path, as_of: date, lookback_days: int = 365) -> MarketData:
    root = Path(data_dir)
    issuers = _read_validated(root / "issuers.csv", Issuer, "issuer_id")
    instruments = _read_validated(root / "instruments.csv", Instrument, "instrument_id")
    trades = _read_validated(root / "trades.csv", Trade, "trade_id")
    splits_path = root / "splits.csv"
    splits = pd.read_csv(splits_path) if splits_path.exists() else None

    _check_foreign_keys(instruments, "issuer_id", set(issuers["issuer_id"]), "instruments.csv")
    _check_foreign_keys(trades, "instrument_id", set(instruments["instrument_id"]), "trades.csv")

    instruments["issue_date"] = pd.to_datetime(instruments["issue_date"]).dt.date
    instruments["maturity_date"] = pd.to_datetime(instruments["maturity_date"]).dt.date
    trades["trade_date"] = pd.to_datetime(trades["trade_date"]).dt.date

    active = instruments[
        (instruments["maturity_date"] > as_of) & (instruments["issue_date"] <= as_of)
    ].copy()
    if active.empty:
        raise DataValidationError("no active instruments at the requested as_of date")
    dropped = len(instruments) - len(active)
    if dropped:
        warnings.warn(f"dropped {dropped} matured/forward-start instruments", stacklevel=2)

    start = as_of - timedelta(days=lookback_days)
    trades = trades[
        (trades["trade_date"] <= as_of)
        & (trades["trade_date"] >= start)
        & (trades["instrument_id"].isin(set(active["instrument_id"])))
    ].copy()
    if trades.empty:
        raise DataValidationError("no trades in the requested lookback window")

    if splits is not None:
        _validate_splits(splits, set(issuers["issuer_id"]))
        splits = splits[splits["issuer_id"].isin(set(active["issuer_id"]))].copy()

    curve_history = load_curve(root)
    return MarketData(
        issuers=issuers,
        instruments=active.reset_index(drop=True),
        trades=trades.reset_index(drop=True),
        curve_history=curve_history,
        as_of=as_of,
        splits=splits.reset_index(drop=True) if splits is not None else None,
    )


def load_curve(data_dir: str | Path) -> CurveHistory | ObservedCurveHistory:
    root = Path(data_dir)
    params_path = root / "curve_params.csv"
    if params_path.exists():
        raw = pd.read_csv(params_path)
        required = {"date", "b0", "b1", "b2", "b3", "tau1", "tau2"}
        missing = required - set(raw.columns)
        if missing:
            raise DataValidationError(f"curve_params.csv missing columns: {sorted(missing)}")
        dates: list[date] = []
        rows: list[list[float]] = []
        for index, row in raw.iterrows():
            try:
                parsed = CurveParams(**row.to_dict())
            except ValidationError as exc:
                raise DataValidationError(str(exc), row=int(index) + 2) from exc
            dates.append(parsed.date)
            rows.append([parsed.b0, parsed.b1, parsed.b2, parsed.b3, parsed.tau1, parsed.tau2])
        return CurveHistory(tuple(dates), np.asarray(rows, dtype=float))

    observed_path = root / "curve.csv"
    if observed_path.exists():
        raw = pd.read_csv(observed_path)
        required = {"date", "tenor_years", "zero_rate_pct"}
        missing = required - set(raw.columns)
        if missing:
            raise DataValidationError(f"curve.csv missing columns: {sorted(missing)}")
        raw["date"] = pd.to_datetime(raw["date"]).dt.date
        tenors = tuple(float(x) for x in sorted(raw["tenor_years"].unique()))
        observed_dates = tuple(sorted(raw["date"].unique()))
        matrix = np.full((len(observed_dates), len(tenors)), np.nan)
        date_index = {d: i for i, d in enumerate(observed_dates)}
        tenor_index = {t: i for i, t in enumerate(tenors)}
        for index, row in raw.iterrows():
            matrix[date_index[row["date"]], tenor_index[float(row["tenor_years"])]] = (
                float(row["zero_rate_pct"]) / 100.0
            )
        if np.isnan(matrix).any():
            raise DataValidationError("curve.csv has missing tenor/date combinations")
        return ObservedCurveHistory(observed_dates, tenors, matrix)

    raise DataValidationError("data directory needs curve_params.csv or curve.csv")


def load_truth(data_dir: str | Path) -> pd.DataFrame:
    path = Path(data_dir) / "hidden" / "truth.csv"
    if not path.exists():
        raise DataValidationError(f"hidden truth file not found: {path}")
    raw = pd.read_csv(path)
    records: list[dict[str, Any]] = []
    for index, row in raw.iterrows():
        try:
            parsed = TruthRecord(**row.to_dict())
        except ValidationError as exc:
            raise DataValidationError(str(exc), row=int(index) + 2) from exc
        records.append(parsed.model_dump())
    frame = pd.DataFrame(records)
    frame["as_of"] = pd.to_datetime(frame["as_of"]).dt.date
    return frame


def load_price_requests(path: str | Path) -> list[PriceRequest]:
    raw = pd.read_csv(path)
    requests: list[PriceRequest] = []
    seen: set[str] = set()
    for index, row in raw.iterrows():
        try:
            request = PriceRequest(**row.to_dict())
        except ValidationError as exc:
            raise DataValidationError(str(exc), row=int(index) + 2) from exc
        if request.instrument_id in seen:
            raise DuplicateIDError(
                f"duplicate instrument_id {request.instrument_id!r}", row=int(index) + 2
            )
        seen.add(request.instrument_id)
        requests.append(request)
    return requests


def assert_no_truth_columns(columns: list[str] | tuple[str, ...]) -> None:
    leaked = sorted(set(columns) & TRUTH_COLUMNS)
    leaked.extend(sorted(c for c in columns if c.startswith(("true_", "hidden_", "latent_"))))
    if leaked:
        raise DataValidationError(f"hidden truth columns leaked into features: {sorted(set(leaked))}")


def _read_validated(path: Path, model: type, key: str) -> pd.DataFrame:
    if not path.exists():
        raise DataValidationError(f"required file not found: {path}")
    raw = pd.read_csv(path)
    records: list[dict[str, Any]] = []
    for index, row in raw.iterrows():
        try:
            parsed = model(**row.to_dict())
        except ValidationError as exc:
            raise DataValidationError(str(exc), row=int(index) + 2) from exc
        records.append(parsed.model_dump())
    frame = pd.DataFrame(records)
    duplicates = frame[key][frame[key].duplicated()].tolist()
    if duplicates:
        raise DuplicateIDError(f"duplicate {key} values: {duplicates[:5]}")
    return frame


def _check_foreign_keys(frame: pd.DataFrame, column: str, valid: set[str], filename: str) -> None:
    unknown = sorted(set(frame[column]) - valid)
    if unknown:
        raise MissingReferenceError(f"{filename}: unknown {column} values {unknown[:5]}")


def _validate_splits(splits: pd.DataFrame, valid_issuers: set[str]) -> None:
    required = {"issuer_id", "split"}
    missing = required - set(splits.columns)
    if missing:
        raise DataValidationError(f"splits.csv missing columns: {sorted(missing)}")
    allowed = {"train", "calib", "test", "stress"}
    unknown = sorted(set(splits["split"]) - allowed)
    if unknown:
        raise DataValidationError(f"splits.csv has unknown split labels: {unknown}")
    _check_foreign_keys(splits, "issuer_id", valid_issuers, "splits.csv")
