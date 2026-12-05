"""Point-in-time feature construction for sparse fixed-income panels.

Every training row is a trade observation with features computed strictly from
information available on or before that trade date.  The current trade is
excluded from the instrument's own-history block, and peer comparables exclude
the issuer entirely so that grouped cross-validation cannot leak an issuer's
own future or contemporaneous label into its features.

At inference time the same builder produces one row per instrument at the
as-of date.  The only difference is that own-history includes trades up to and
including the as-of date, which is observable at valuation time.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ..config import (
    DAY_COUNT_CODES,
    LIQUIDITY_BUCKETS,
    RATING_BUCKET,
    RATING_SCORE,
    SECTOR_NAMES,
    SENIORITY_RANK,
)
from ..data.loader import MarketData, assert_no_truth_columns
from ..pricing.bond import BondSpec
from ..pricing.schedule import cashflows_after, cashflows_to_date, option_dates
from ..schemas import DataValidationError, PriceRequest

FEATURE_NAMES: tuple[str, ...] = (
    "rating_score",
    "seniority_rank",
    "day_count_code",
    "log_size",
    "coupon_rate",
    "coupon_frequency",
    "tenor_years",
    "log_tenor",
    "callable",
    "putable",
    "issue_age_years",
    "curve_zero",
    "curve_2y",
    "curve_5y",
    "curve_10y",
    "curve_slope_bps",
    "curve_curvature_bps",
    "own_n_trades",
    "own_days_since_last",
    "own_last_spread_bps",
    "own_mean_spread_bps",
    "own_std_spread_bps",
    "own_mean_size_cr",
    "comp_mean_spread_bps",
    "comp_std_spread_bps",
    "comp_n_eff",
    "comp_max_weight",
    "comp_mean_age_days",
    "comp_mean_rating",
    "comp_mean_tenor",
    "comp_sector_match_share",
    "comp_count",
    *(f"sector_{i}" for i in range(len(SECTOR_NAMES))),
)

NUMERIC_MODEL_FEATURES: tuple[str, ...] = (
    "rating_score",
    "seniority_rank",
    "day_count_code",
    "log_size",
    "coupon_rate",
    "coupon_frequency",
    "tenor_years",
    "log_tenor",
    "callable",
    "putable",
    "issue_age_years",
    "curve_zero",
    "curve_2y",
    "curve_5y",
    "curve_10y",
    "curve_slope_bps",
    "curve_curvature_bps",
    "own_n_trades",
    "own_days_since_last",
    "own_last_spread_bps",
    "own_mean_spread_bps",
    "own_std_spread_bps",
    "own_mean_size_cr",
    "comp_mean_spread_bps",
    "comp_std_spread_bps",
    "comp_n_eff",
    "comp_max_weight",
    "comp_mean_age_days",
    "comp_mean_rating",
    "comp_mean_tenor",
    "comp_sector_match_share",
    "comp_count",
)

OOD_FEATURES: tuple[str, ...] = (
    "rating_score",
    "log_tenor",
    "log_size",
    "own_n_trades",
    "comp_n_eff",
    "curve_slope_bps",
)


@dataclass
class FeatureFrame:
    X: pd.DataFrame
    y: np.ndarray | None
    groups: np.ndarray
    meta: pd.DataFrame
    feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        assert_no_truth_columns(list(self.X.columns))


@dataclass(frozen=True)
class Query:
    instrument_id: str
    issuer_id: str
    query_date: date
    rating: str
    sector: str
    seniority: str
    log_size: float
    coupon_rate: float
    coupon_frequency: int
    issue_date: date
    maturity_date: date
    day_count: str
    callable: bool
    putable: bool


class FeatureBuilder:
    def __init__(self, market: MarketData, config: Any):
        self.market = market
        self.config = config
        self.as_of = market.as_of
        self.issuer_by_id = market.issuers.set_index("issuer_id").to_dict("index")
        self.instrument_by_id = market.instruments.set_index("instrument_id").to_dict("index")
        self.instrument_issuer = dict(
            zip(market.instruments["instrument_id"], market.instruments["issuer_id"], strict=False)
        )
        self.split_by_issuer: dict[str, str] = {}
        if market.splits is not None:
            self.split_by_issuer = dict(zip(market.splits["issuer_id"], market.splits["split"], strict=False))

        trades = market.trades.copy()
        trades["trade_date"] = pd.to_datetime(trades["trade_date"]).dt.date
        trades = trades.sort_values(["trade_date", "trade_id"]).reset_index(drop=True)
        self.trades = trades
        self.trade_dates = np.array([d.toordinal() for d in trades["trade_date"]], dtype=np.int64)
        self.trade_instrument = trades["instrument_id"].to_numpy(dtype=object)
        self.trade_issuer = np.array(
            [self.instrument_issuer[i] for i in self.trade_instrument], dtype=object
        )
        self.trade_rating = np.array(
            [RATING_SCORE[self.issuer_by_id[i]["rating"]] for i in self.trade_issuer], dtype=float
        )
        self.trade_sector = np.array(
            [SECTOR_NAMES.index(self.issuer_by_id[i]["sector"]) for i in self.trade_issuer],
            dtype=float,
        )
        self.trade_seniority = np.array(
            [
                SENIORITY_RANK[self.instrument_by_id[i]["seniority"]]
                for i in self.trade_instrument
            ],
            dtype=float,
        )
        self.trade_tenor = np.array(
            [
                max((self.instrument_by_id[i]["maturity_date"] - d).days / 365.0, 0.05)
                for i, d in zip(self.trade_instrument, trades["trade_date"], strict=False)
            ],
            dtype=float,
        )
        self.trade_size = trades["trade_size_cr"].to_numpy(dtype=float)
        self.trade_spread_bps = self._compute_trade_spreads()
        self._market_level_cache: dict[int, float] = {}
        self.own_indices: dict[str, np.ndarray] = {}
        for instrument_id, group in trades.groupby("instrument_id", sort=False):
            self.own_indices[str(instrument_id)] = group.index.to_numpy(dtype=int)

    def _compute_trade_spreads(self) -> np.ndarray:
        """Extract OAS labels from observed flat yields.

        Straight bonds use a vectorized Newton solve on the actual cash-flow
        vector, which is materially faster than rebuilding a schedule inside a
        generic Brent loop.  Callable/putable bonds retain the exact
        yield-to-worst solver because their redemption scenario changes the
        cash-flow set.
        """

        values = np.empty(len(self.trades), dtype=float)
        for idx, row in enumerate(self.trades.itertuples(index=False)):
            instrument = self.instrument_by_id[row.instrument_id]
            spec = _bond_spec(instrument)
            curve = self.market.curve_history.at(row.trade_date)
            yield_pct = float(row.yield_pct)
            flows = cashflows_after(spec.schedule, row.trade_date, spec.redemption)
            times = np.array(
                [max((flow.date - row.trade_date).days, 0) / 365.0 for flow in flows], dtype=float
            )
            amounts = np.array([flow.amount for flow in flows], dtype=float)
            dirty = float(np.sum(amounts * np.exp(-(yield_pct / 100.0) * times)))
            if spec.callable or spec.putable:
                values[idx] = _fast_optional_oas(spec, row.trade_date, curve, yield_pct, dirty)
            else:
                zeros = np.array([curve.zero(t) for t in times], dtype=float)
                initial = yield_pct / 100.0 - curve.zero(
                    max((spec.maturity_date - row.trade_date).days / 365.0, 0.05)
                )
                spread = _newton_spread(amounts, times, zeros, dirty, initial)
                if spread is None:
                    spread = initial
                values[idx] = spread * 10_000.0
        if not np.isfinite(values).all():
            raise DataValidationError("trade spread extraction produced non-finite values")
        return values

    def build_training_frame(self, split: str = "train") -> FeatureFrame:
        allowed = {issuer for issuer, value in self.split_by_issuer.items() if value == split}
        if not allowed:
            allowed = set(self.issuer_by_id)
        rows: list[dict[str, Any]] = []
        labels: list[float] = []
        groups: list[str] = []
        meta_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(self.trades.itertuples(index=False)):
            issuer_id = self.trade_issuer[idx]
            if issuer_id not in allowed:
                continue
            instrument = self.instrument_by_id[row.instrument_id]
            issuer = self.issuer_by_id[issuer_id]
            query = _query_from_parts(
                instrument_id=row.instrument_id,
                issuer_id=issuer_id,
                query_date=row.trade_date,
                instrument=instrument,
                issuer=issuer,
            )
            features, meta = self._build_row(query, exclude_trade_index=idx, include_same_day=False)
            rows.append(features)
            labels.append(float(self.trade_spread_bps[idx]))
            groups.append(issuer_id)
            meta_rows.append(meta)
        if not rows:
            raise DataValidationError(f"no training rows for split {split!r}")
        X = pd.DataFrame(rows, columns=list(FEATURE_NAMES))
        return FeatureFrame(
            X=X,
            y=np.asarray(labels, dtype=float),
            groups=np.asarray(groups, dtype=object),
            meta=pd.DataFrame(meta_rows),
            feature_names=FEATURE_NAMES,
        )

    def build_inference_frame(
        self,
        instruments: pd.DataFrame | None = None,
        split: str | None = None,
    ) -> FeatureFrame:
        frame = self.market.instruments if instruments is None else instruments
        allowed = None
        if split is not None:
            allowed = {issuer for issuer, value in self.split_by_issuer.items() if value == split}
        rows: list[dict[str, Any]] = []
        meta_rows: list[dict[str, Any]] = []
        groups: list[str] = []
        for row in frame.itertuples(index=False):
            issuer_id = str(row.issuer_id)
            if allowed is not None and issuer_id not in allowed:
                continue
            issuer = self.issuer_by_id.get(issuer_id)
            if issuer is None:
                raise DataValidationError(f"unknown issuer_id {issuer_id!r}")
            query = _query_from_parts(
                instrument_id=str(row.instrument_id),
                issuer_id=issuer_id,
                query_date=self.as_of,
                instrument=row._asdict(),
                issuer=issuer,
            )
            features, meta = self._build_row(query, exclude_trade_index=None, include_same_day=True)
            rows.append(features)
            meta_rows.append(meta)
            groups.append(issuer_id)
        if not rows:
            raise DataValidationError("no instruments selected for inference")
        return FeatureFrame(
            X=pd.DataFrame(rows, columns=list(FEATURE_NAMES)),
            y=None,
            groups=np.asarray(groups, dtype=object),
            meta=pd.DataFrame(meta_rows),
            feature_names=FEATURE_NAMES,
        )

    def build_requests_frame(self, requests: Iterable[PriceRequest]) -> FeatureFrame:
        rows: list[dict[str, Any]] = []
        meta_rows: list[dict[str, Any]] = []
        groups: list[str] = []
        for request in requests:
            issuer = {
                "issuer_id": request.issuer_id,
                "rating": request.rating,
                "sector": request.sector,
                "total_assets_cr": request.total_assets_cr,
            }
            instrument = {
                "instrument_id": request.instrument_id,
                "issuer_id": request.issuer_id,
                "coupon_rate": request.coupon_rate,
                "coupon_frequency": request.coupon_frequency,
                "issue_date": request.issue_date,
                "maturity_date": request.maturity_date,
                "seniority": request.seniority,
                "callable": request.callable,
                "putable": request.putable,
                "day_count": request.day_count,
            }
            query_date = request.as_of or self.as_of
            query = _query_from_parts(
                instrument_id=request.instrument_id,
                issuer_id=request.issuer_id,
                query_date=query_date,
                instrument=instrument,
                issuer=issuer,
            )
            features, meta = self._build_row(query, exclude_trade_index=None, include_same_day=True)
            rows.append(features)
            meta_rows.append(meta)
            groups.append(request.issuer_id)
        if not rows:
            raise DataValidationError("empty request batch")
        return FeatureFrame(
            X=pd.DataFrame(rows, columns=list(FEATURE_NAMES)),
            y=None,
            groups=np.asarray(groups, dtype=object),
            meta=pd.DataFrame(meta_rows),
            feature_names=FEATURE_NAMES,
        )

    def _build_row(
        self,
        query: Query,
        *,
        exclude_trade_index: int | None,
        include_same_day: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        query_ord = query.query_date.toordinal()
        tenor = max((query.maturity_date - query.query_date).days / 365.0, 0.05)
        curve = self.market.curve_history.at(query.query_date)
        zero = curve.zero(tenor) * 100.0
        z2 = curve.zero(2.0) * 100.0
        z5 = curve.zero(5.0) * 100.0
        z10 = curve.zero(10.0) * 100.0
        slope = (z10 - z2) * 100.0
        curvature = (2.0 * z5 - z2 - z10) * 100.0
        sector_code = SECTOR_NAMES.index(query.sector) if query.sector in SECTOR_NAMES else -1

        own = self._own_stats(
            query.instrument_id,
            query_ord,
            exclude_trade_index=exclude_trade_index,
            include_same_day=include_same_day,
        )
        comp = self._comparable_stats(query, query_ord, tenor, sector_code)

        features: dict[str, Any] = {
            "rating_score": float(RATING_SCORE[query.rating]),
            "seniority_rank": float(SENIORITY_RANK[query.seniority]),
            "day_count_code": float(DAY_COUNT_CODES[query.day_count]),
            "log_size": float(math.log(max(query.log_size, 1e-6))),
            "coupon_rate": float(query.coupon_rate),
            "coupon_frequency": float(query.coupon_frequency),
            "tenor_years": float(tenor),
            "log_tenor": float(math.log(max(tenor, 1e-4))),
            "callable": float(query.callable),
            "putable": float(query.putable),
            "issue_age_years": float(max((query.query_date - query.issue_date).days / 365.0, 0.0)),
            "curve_zero": float(zero),
            "curve_2y": float(z2),
            "curve_5y": float(z5),
            "curve_10y": float(z10),
            "curve_slope_bps": float(slope),
            "curve_curvature_bps": float(curvature),
            **own,
            **comp["features"],
        }
        for i in range(len(SECTOR_NAMES)):
            features[f"sector_{i}"] = 1.0 if sector_code == i else 0.0

        own_n = float(own["own_n_trades"])
        liquidity_bucket = LIQUIDITY_BUCKETS[0] if own_n <= 1 else LIQUIDITY_BUCKETS[1]
        meta = {
            "instrument_id": query.instrument_id,
            "issuer_id": query.issuer_id,
            "query_date": query.query_date,
            "rating": query.rating,
            "rating_bucket": RATING_BUCKET[query.rating],
            "sector": query.sector,
            "liquidity_bucket": liquidity_bucket,
            "market_level_bps": self._market_level_at(query_ord),
            "comparable_details": comp["details"],
        }
        return features, meta

    def _market_level_at(self, query_ord: int) -> float:
        """Trailing median trade spread in this market, strictly before the query.

        Same-day trades are excluded for both training and inference.  That is
        conservative at valuation time and, more importantly, prevents the
        current trade's own label from entering a training feature.  The window
        widens when a sparse market has no recent prints.
        """

        cached = self._market_level_cache.get(query_ord)
        if cached is not None:
            return cached
        dates = self.trade_dates
        spreads = self.trade_spread_bps
        for window in (30, 90, 180, 3650):
            lo = int(np.searchsorted(dates, query_ord - window, side="left"))
            hi = int(np.searchsorted(dates, query_ord, side="left"))
            if hi > lo:
                value = float(np.median(spreads[lo:hi]))
                self._market_level_cache[query_ord] = value
                return value
        value = float(np.median(spreads))
        self._market_level_cache[query_ord] = value
        return value

    def _own_stats(
        self,
        instrument_id: str,
        query_ord: int,
        *,
        exclude_trade_index: int | None,
        include_same_day: bool,
    ) -> dict[str, float]:
        indices = self.own_indices.get(instrument_id)
        if indices is None or len(indices) == 0:
            return {
                "own_n_trades": 0.0,
                "own_days_since_last": np.nan,
                "own_last_spread_bps": np.nan,
                "own_mean_spread_bps": np.nan,
                "own_std_spread_bps": np.nan,
                "own_mean_size_cr": np.nan,
            }
        dates = self.trade_dates[indices]
        mask = dates <= query_ord if include_same_day else dates < query_ord
        if exclude_trade_index is not None:
            mask &= indices != exclude_trade_index
        selected = indices[mask]
        if len(selected) == 0:
            return {
                "own_n_trades": 0.0,
                "own_days_since_last": np.nan,
                "own_last_spread_bps": np.nan,
                "own_mean_spread_bps": np.nan,
                "own_std_spread_bps": np.nan,
                "own_mean_size_cr": np.nan,
            }
        spreads = self.trade_spread_bps[selected]
        sizes = self.trade_size[selected]
        last_idx = selected[np.argmax(self.trade_dates[selected])]
        return {
            "own_n_trades": float(len(selected)),
            "own_days_since_last": float(query_ord - self.trade_dates[last_idx]),
            "own_last_spread_bps": float(self.trade_spread_bps[last_idx]),
            "own_mean_spread_bps": float(np.mean(spreads)),
            "own_std_spread_bps": float(np.std(spreads, ddof=1)) if len(spreads) > 1 else 0.0,
            "own_mean_size_cr": float(np.mean(sizes)),
        }

    def _comparable_stats(
        self,
        query: Query,
        query_ord: int,
        tenor: float,
        sector_code: int,
    ) -> dict[str, Any]:
        max_age = int(self.config.model.comparable_max_age_days)
        mask = (
            (self.trade_dates <= query_ord)
            & (self.trade_dates >= query_ord - max_age)
            & (self.trade_issuer != query.issuer_id)
        )
        indices = np.flatnonzero(mask)
        empty = {
            "comp_mean_spread_bps": np.nan,
            "comp_std_spread_bps": np.nan,
            "comp_n_eff": 0.0,
            "comp_max_weight": 0.0,
            "comp_mean_age_days": np.nan,
            "comp_mean_rating": np.nan,
            "comp_mean_tenor": np.nan,
            "comp_sector_match_share": np.nan,
            "comp_count": 0.0,
        }
        if len(indices) == 0:
            return {"features": empty, "details": []}

        age = (query_ord - self.trade_dates[indices]).astype(float)
        rating_diff = np.abs(self.trade_rating[indices] - RATING_SCORE[query.rating])
        tenor_diff = np.abs(np.log(np.maximum(self.trade_tenor[indices], 1e-4) / max(tenor, 1e-4)))
        sector_match = self.trade_sector[indices] == sector_code
        seniority_match = self.trade_seniority[indices] == SENIORITY_RANK[query.seniority]
        weights = (
            np.exp(-age / max(self.config.model.comparable_staleness_halflife_days, 1.0))
            * np.exp(-rating_diff / 1.5)
            * np.exp(-tenor_diff / 0.6)
            * np.where(sector_match, 1.0, 0.55)
            * np.where(seniority_match, 1.0, 0.80)
        )
        weights = np.maximum(weights, 0.0)
        if weights.sum() <= 0:
            return {"features": empty, "details": []}

        top_k = min(int(self.config.model.comparable_top_k), len(indices))
        if len(indices) > top_k:
            top_positions = np.argpartition(weights, -top_k)[-top_k:]
        else:
            top_positions = np.arange(len(indices))
        chosen = indices[top_positions]
        chosen_weights = weights[top_positions]
        order = np.argsort(-chosen_weights)
        chosen = chosen[order]
        chosen_weights = chosen_weights[order]

        spreads = self.trade_spread_bps[chosen]
        weight_sum = float(chosen_weights.sum())
        mean_spread = float(np.dot(chosen_weights, spreads) / weight_sum)
        variance = float(np.dot(chosen_weights, (spreads - mean_spread) ** 2) / weight_sum)
        n_eff = float(weight_sum**2 / max(np.dot(chosen_weights, chosen_weights), 1e-18))
        details = [
            {
                "instrument_id": str(self.trade_instrument[idx]),
                "weight": float(weight),
                "spread_bps": float(self.trade_spread_bps[idx]),
                "age_days": int(query_ord - self.trade_dates[idx]),
            }
            for idx, weight in zip(chosen[:5], chosen_weights[:5], strict=False)
        ]
        features = {
            "comp_mean_spread_bps": mean_spread,
            "comp_std_spread_bps": math.sqrt(max(variance, 0.0)),
            "comp_n_eff": n_eff,
            "comp_max_weight": float(chosen_weights[0]),
            "comp_mean_age_days": float(np.dot(chosen_weights, age[top_positions][order]) / weight_sum),
            "comp_mean_rating": float(
                np.dot(chosen_weights, self.trade_rating[chosen]) / weight_sum
            ),
            "comp_mean_tenor": float(
                np.dot(chosen_weights, self.trade_tenor[chosen]) / weight_sum
            ),
            "comp_sector_match_share": float(
                np.dot(chosen_weights, sector_match[top_positions][order]) / weight_sum
            ),
            "comp_count": float(len(indices)),
        }
        return {"features": features, "details": details}


def _query_from_parts(
    *,
    instrument_id: str,
    issuer_id: str,
    query_date: date,
    instrument: dict[str, Any],
    issuer: dict[str, Any],
) -> Query:
    issue_date = instrument["issue_date"]
    maturity_date = instrument["maturity_date"]
    if not isinstance(issue_date, date):
        issue_date = pd.Timestamp(issue_date).date()
    if not isinstance(maturity_date, date):
        maturity_date = pd.Timestamp(maturity_date).date()
    return Query(
        instrument_id=str(instrument_id),
        issuer_id=str(issuer_id),
        query_date=query_date,
        rating=str(issuer["rating"]),
        sector=str(issuer["sector"]),
        seniority=str(instrument["seniority"]),
        log_size=float(issuer["total_assets_cr"]),
        coupon_rate=float(instrument["coupon_rate"]),
        coupon_frequency=int(instrument["coupon_frequency"]),
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count=str(instrument["day_count"]),
        callable=bool(instrument["callable"]),
        putable=bool(instrument["putable"]),
    )


def _fast_optional_oas(
    spec: BondSpec,
    settlement: Any,
    curve: Any,
    yield_pct: float,
    dirty_straight: float,
) -> float:
    """Vectorized yield-to-worst OAS extraction for callable/putable bonds."""

    scenarios = [cashflows_after(spec.schedule, settlement, spec.redemption)]
    for option_date in option_dates(spec.schedule):
        if option_date > settlement:
            scenarios.append(
                cashflows_to_date(spec.schedule, settlement, option_date, spec.redemption)
            )
    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for flows in scenarios:
        if not flows:
            continue
        times = np.array(
            [max((flow.date - settlement).days, 0) / 365.0 for flow in flows], dtype=float
        )
        amounts = np.array([flow.amount for flow in flows], dtype=float)
        zeros = np.array([curve.zero(t) for t in times], dtype=float)
        prepared.append((times, amounts, zeros))
    if not prepared:
        return 0.0

    def scenario_values(rate: float, include_curve: bool) -> list[float]:
        values = []
        for times, amounts, zeros in prepared:
            base = zeros if include_curve else np.zeros_like(zeros)
            values.append(float(np.sum(amounts * np.exp(-(base + rate) * times))))
        return values

    flat = scenario_values(yield_pct / 100.0, include_curve=False)
    target = min(flat) if spec.callable else max(flat)
    _ = dirty_straight

    def objective(spread: float) -> float:
        values = scenario_values(spread, include_curve=True)
        price = min(values) if spec.callable else max(values)
        return price - target

    lower, upper = -0.5, 2.0
    f_lower, f_upper = objective(lower), objective(upper)
    while f_lower * f_upper > 0 and lower > -2.0:
        lower -= 0.5
        f_lower = objective(lower)
    while f_lower * f_upper > 0 and upper < 5.0:
        upper += 0.5
        f_upper = objective(upper)
    if f_lower * f_upper > 0:
        return 0.0
    return float(brentq(objective, lower, upper, xtol=1e-12, rtol=1e-12, maxiter=100)) * 10_000.0


def _newton_spread(
    amounts: np.ndarray,
    times: np.ndarray,
    zeros: np.ndarray,
    dirty: float,
    initial: float,
) -> float | None:
    spread = float(initial)
    for _ in range(12):
        discount = np.exp(-(zeros + spread) * times)
        pv = float(np.sum(amounts * discount))
        derivative = float(-np.sum(amounts * times * discount))
        if abs(derivative) < 1e-14:
            return None
        step = (pv - dirty) / derivative
        spread -= step
        if not np.isfinite(spread) or spread < -0.5 or spread > 2.0:
            return None
        if abs(step) < 1e-13:
            break
    return spread


def _bond_spec(instrument: dict[str, Any]) -> BondSpec:
    issue_date = instrument["issue_date"]
    maturity_date = instrument["maturity_date"]
    if not isinstance(issue_date, date):
        issue_date = pd.Timestamp(issue_date).date()
    if not isinstance(maturity_date, date):
        maturity_date = pd.Timestamp(maturity_date).date()
    return BondSpec(
        coupon_rate=float(instrument["coupon_rate"]),
        coupon_frequency=int(instrument["coupon_frequency"]),
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count=str(instrument["day_count"]),
        callable=bool(instrument["callable"]),
        putable=bool(instrument["putable"]),
    )


__all__ = [
    "FEATURE_NAMES",
    "FeatureBuilder",
    "FeatureFrame",
    "NUMERIC_MODEL_FEATURES",
    "OOD_FEATURES",
    "Query",
]
