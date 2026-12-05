"""Inference engine: features -> spread -> price/yield/intervals/explanations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from ..calibration.conformal import ConformalCalibrator, GaussianIntervals
from ..data.loader import MarketData
from ..pricing.bond import BondSpec, accrued, price_from_spread
from ..schemas import (
    ComparableContribution,
    Driver,
    IntervalEstimate,
    PointEstimate,
    PriceRequest,
    PriceResponse,
)
from .ensemble import ModelBundle
from .features import FeatureBuilder, FeatureFrame
from .recalibration import fit_affine_recalibrator


@dataclass
class RawPrediction:
    frame: FeatureFrame
    components: pd.DataFrame


class PricingEngine:
    def __init__(
        self,
        bundle: ModelBundle,
        market: MarketData,
        builder: FeatureBuilder | None = None,
    ):
        self.bundle = bundle
        self.market = market
        self.builder = builder if builder is not None else FeatureBuilder(market, bundle.config)
        self.instrument_by_id = market.instruments.set_index("instrument_id").to_dict("index")
        self.gaussian = GaussianIntervals(bundle.config.calibration.levels)
        self.calibration_frame: pd.DataFrame | None = None
        self._raw_cache: dict[str, RawPrediction] = {}

    def predict_raw(self, split: str) -> RawPrediction:
        cached = self._raw_cache.get(split)
        if cached is not None:
            return cached
        frame = self.builder.build_inference_frame(split=split)
        components = self.bundle.predict_components(frame.X)
        raw = RawPrediction(frame=frame, components=components)
        self._raw_cache[split] = raw
        return raw

    def calibrate(self, truth: pd.DataFrame) -> pd.DataFrame:
        raw = self.predict_raw("calib")
        merged = self._merge_truth(raw, truth)
        recalibrator, crossfit = fit_affine_recalibrator(
            merged["spread_bps"].to_numpy(dtype=float),
            merged["true_spread_bps"].to_numpy(dtype=float),
            merged["issuer_id"].to_numpy(dtype=object),
            n_folds=2,
        )
        self.bundle.point_intercept = recalibrator.intercept
        self.bundle.point_slope = recalibrator.slope
        self.bundle.point_calibration = recalibrator.to_dict()
        merged["spread_bps_corrected"] = recalibrator.predict(
            merged["spread_bps"].to_numpy(dtype=float)
        )
        merged["spread_bps_crossfit"] = crossfit
        sigma_corrected = merged["sigma_bps"].to_numpy(dtype=float) * abs(recalibrator.slope)

        ratings = merged["rating_bucket"].to_numpy(dtype=object)
        liquidity = merged["liquidity_bucket"].to_numpy(dtype=object)
        calibration = ConformalCalibrator(
            levels=self.bundle.config.calibration.levels,
            min_group_size=self.bundle.config.calibration.min_group_size,
            normalized=True,
        ).fit(
            merged["true_spread_bps"].to_numpy(dtype=float),
            crossfit,
            sigma_corrected,
            ratings,
            liquidity,
        )
        plain = ConformalCalibrator(
            levels=self.bundle.config.calibration.levels,
            min_group_size=self.bundle.config.calibration.min_group_size,
            normalized=False,
        ).fit(
            merged["true_spread_bps"].to_numpy(dtype=float),
            crossfit,
            np.ones(len(merged)),
            ratings,
            liquidity,
        )
        self.bundle.calibration = calibration
        self.bundle.plain_calibration = plain
        self.calibration_frame = merged
        return merged

    def predict_split(self, split: str, *, use_regime_gate: bool = True) -> pd.DataFrame:
        raw = self.predict_raw(split)
        return self._price_frame(raw, split=split, use_regime_gate=use_regime_gate)

    def predict_requests(self, requests: list[PriceRequest]) -> list[PriceResponse]:
        frame = self.builder.build_requests_frame(requests)
        components = self.bundle.predict_components(frame.X)
        raw = RawPrediction(frame=frame, components=components)
        specs = {request.instrument_id: _spec_from_request(request) for request in requests}
        priced = self._price_frame(raw, split=None, spec_lookup=specs)
        by_id = {row["instrument_id"]: row for row in priced.to_dict("records")}
        responses: list[PriceResponse] = []
        for request in requests:
            row = by_id[request.instrument_id]
            intervals = {}
            for level in self.bundle.config.calibration.levels:
                key = _level_key(level)
                intervals[key] = IntervalEstimate(
                    spread_bps=(
                        float(row[f"spread_bps_{key}_low"]),
                        float(row[f"spread_bps_{key}_high"]),
                    ),
                    yield_pct=(
                        float(row[f"yield_pct_{key}_low"]),
                        float(row[f"yield_pct_{key}_high"]),
                    ),
                    clean_price=(
                        float(row[f"clean_price_{key}_low"]),
                        float(row[f"clean_price_{key}_high"]),
                    ),
                    dirty_price=(
                        float(row[f"dirty_price_{key}_low"]),
                        float(row[f"dirty_price_{key}_high"]),
                    ),
                )
            responses.append(
                PriceResponse(
                    instrument_id=str(row["instrument_id"]),
                    as_of=row["as_of"],
                    point=PointEstimate(
                        spread_bps=float(row["spread_bps"]),
                        yield_pct=float(row["yield_pct"]),
                        clean_price=float(row["clean_price"]),
                        dirty_price=float(row["dirty_price"]),
                        accrued_interest=float(row["accrued_interest"]),
                    ),
                    intervals=intervals,
                    sigma_bps=float(row["sigma_bps"]),
                    confidence=cast(
                        Literal["HIGH", "LOW"], str(row["confidence"])
                    ),
                    abstain=bool(row["abstain"]),
                    reasons=list(row["reasons"]),
                    ood_score=float(row["ood_score"]),
                    drivers=[Driver(**driver) for driver in row["drivers"]],
                    comparables=[
                        ComparableContribution(**comp) for comp in row["comparables"]
                    ],
                    model_version=self.bundle.version,
                )
            )
        return responses

    def _merge_truth(self, raw: RawPrediction, truth: pd.DataFrame) -> pd.DataFrame:
        frame = raw.frame
        pred = frame.meta.copy()
        for column in (
            "spread_bps",
            "sigma_bps",
            "ood_score",
            "comp_spread_bps",
            "structural_spread_bps",
            "gbm_spread_bps",
        ):
            pred[column] = raw.components[column].to_numpy(dtype=float)
        for column in ("tenor_years", "own_n_trades", "own_last_spread_bps", "comp_n_eff"):
            pred[column] = frame.X[column].to_numpy(dtype=float)
        truth_small = truth[["instrument_id", "true_spread_bps"]].copy()
        merged = pred.merge(truth_small, on="instrument_id", how="left", validate="many_to_one")
        if merged["true_spread_bps"].isna().any():
            missing = merged.loc[merged["true_spread_bps"].isna(), "instrument_id"].tolist()
            raise ValueError(f"calibration instruments missing truth: {missing[:5]}")
        return merged

    def _price_frame(
        self,
        raw: RawPrediction,
        *,
        split: str | None,
        spec_lookup: dict[str, BondSpec] | None = None,
        use_regime_gate: bool = True,
    ) -> pd.DataFrame:
        frame = raw.frame
        components = raw.components
        rows: list[dict[str, Any]] = []
        for i, meta in enumerate(frame.meta.to_dict("records")):
            instrument_id = str(meta["instrument_id"])
            if spec_lookup is not None:
                spec = spec_lookup[instrument_id]
            else:
                instrument = self.instrument_by_id.get(instrument_id)
                if instrument is None:
                    raise ValueError(f"unknown instrument {instrument_id!r}")
                spec = _spec_from_instrument(instrument)
            query_date = meta["query_date"]
            if isinstance(query_date, str):
                query_date = date.fromisoformat(query_date)
            curve = self.market.curve_history.at(query_date)
            tenor = max((spec.maturity_date - query_date).days / 365.0, 0.05)
            raw_spread = float(components["spread_bps"].iloc[i])
            market_level = float(meta.get("market_level_bps", float("nan")))
            regime_shift = bool(
                use_regime_gate
                and np.isfinite(market_level)
                and np.isfinite(self.bundle.regime_threshold_bps)
                and market_level > self.bundle.regime_threshold_bps
            )
            point_source = "ensemble"
            spread = float(self.bundle.correct_spread(raw_spread))
            if regime_shift and self.bundle.regime_fallback == "comparables":
                comp_raw = float(components["comp_spread_bps"].iloc[i])
                coefficients = self.bundle.baseline_recalibration.get("comparables_only")
                if np.isfinite(comp_raw) and coefficients:
                    spread = float(
                        np.clip(
                            float(coefficients["intercept_bps"])
                            + float(coefficients["slope"]) * comp_raw,
                            self.bundle.config.model.min_spread_bps,
                            self.bundle.config.model.max_spread_bps,
                        )
                    )
                    point_source = "comparables_regime_fallback"
            raw_sigma = float(components["sigma_bps"].iloc[i])
            sigma = float(
                np.clip(raw_sigma * abs(self.bundle.point_slope), 5.0, 2000.0)
            )
            if regime_shift:
                sigma = float(
                    np.clip(
                        sigma
                        * max(1.0, market_level / max(self.bundle.regime_threshold_bps, 1.0)),
                        5.0,
                        4000.0,
                    )
                )
            ood_score = float(components["ood_score"].iloc[i])
            dirty = price_from_spread(spec, query_date, curve, spread)
            accrued_amount = accrued(spec, query_date)
            clean = dirty - accrued_amount
            benchmark = curve.zero(tenor) * 100.0
            yld = benchmark + spread / 100.0
            row: dict[str, Any] = {
                "instrument_id": instrument_id,
                "issuer_id": meta["issuer_id"],
                "as_of": query_date,
                "rating": meta["rating"],
                "rating_bucket": meta["rating_bucket"],
                "sector": meta["sector"],
                "liquidity_bucket": meta["liquidity_bucket"],
                "spread_bps": spread,
                "raw_spread_bps": raw_spread,
                "sigma_bps": sigma,
                "raw_sigma_bps": raw_sigma,
                "market_level_bps": market_level,
                "regime_shift": regime_shift,
                "point_source": point_source,
                "ood_score": ood_score,
                "yield_pct": yld,
                "clean_price": clean,
                "dirty_price": dirty,
                "accrued_interest": accrued_amount,
                "comp_spread_bps": float(components["comp_spread_bps"].iloc[i]),
                "structural_spread_bps": float(components["structural_spread_bps"].iloc[i]),
                "gbm_spread_bps": float(components["gbm_spread_bps"].iloc[i]),
                "own_last_spread_bps": float(frame.X["own_last_spread_bps"].iloc[i]),
                "own_n_trades": float(frame.X["own_n_trades"].iloc[i]),
                "comp_n_eff": float(frame.X["comp_n_eff"].iloc[i]),
                "tenor_years": float(frame.X["tenor_years"].iloc[i]),
                "split": split or "request",
            }
            q_low = float(
                self.bundle.correct_spread(
                    float(self.bundle.quantile_low.predict(frame.X.iloc[[i]])[0])
                )
            )
            q_high = float(
                self.bundle.correct_spread(
                    float(self.bundle.quantile_high.predict(frame.X.iloc[[i]])[0])
                )
            )
            row["quantile_low_spread_bps"] = min(q_low, spread)
            row["quantile_high_spread_bps"] = max(q_high, spread)
            level_widths: list[tuple[float, float]] = []
            for level in self.bundle.config.calibration.levels:
                key = _level_key(level)
                if self.bundle.calibration is not None:
                    low_spread, high_spread = self.bundle.calibration.interval(
                        level,
                        spread,
                        sigma,
                        str(meta["rating_bucket"]),
                        str(meta["liquidity_bucket"]),
                    )
                else:
                    low_spread, high_spread = self.gaussian.interval(level, spread, sigma)
                if not np.isfinite([low_spread, high_spread]).all():
                    low_spread, high_spread = spread - 5000.0, spread + 5000.0
                low_spread = min(low_spread, spread)
                high_spread = max(high_spread, spread)
                level_widths.append((low_spread, high_spread))
                if self.bundle.plain_calibration is not None:
                    plain_low, plain_high = self.bundle.plain_calibration.interval(
                        level,
                        spread,
                        sigma,
                        str(meta["rating_bucket"]),
                        str(meta["liquidity_bucket"]),
                    )
                else:
                    plain_low, plain_high = low_spread, high_spread
                gaussian_low, gaussian_high = self.gaussian.interval(level, spread, sigma)
                row[f"plain_spread_bps_{key}_low"] = min(plain_low, spread)
                row[f"plain_spread_bps_{key}_high"] = max(plain_high, spread)
                row[f"gaussian_spread_bps_{key}_low"] = min(gaussian_low, spread)
                row[f"gaussian_spread_bps_{key}_high"] = max(gaussian_high, spread)
                price_high = price_from_spread(spec, query_date, curve, low_spread)
                price_low = price_from_spread(spec, query_date, curve, high_spread)
                row[f"spread_bps_{key}_low"] = low_spread
                row[f"spread_bps_{key}_high"] = high_spread
                row[f"yield_pct_{key}_low"] = benchmark + low_spread / 100.0
                row[f"yield_pct_{key}_high"] = benchmark + high_spread / 100.0
                row[f"dirty_price_{key}_low"] = min(price_low, price_high)
                row[f"dirty_price_{key}_high"] = max(price_low, price_high)
                row[f"clean_price_{key}_low"] = min(price_low, price_high) - accrued_amount
                row[f"clean_price_{key}_high"] = max(price_low, price_high) - accrued_amount
            reasons: list[str] = []
            if regime_shift:
                reasons.append(
                    f"market spread level {market_level:.0f} bps exceeds training "
                    f"threshold {self.bundle.regime_threshold_bps:.0f} bps; "
                    f"using {point_source}"
                )
            if ood_score > self.bundle.ood.threshold:
                reasons.append(
                    f"OOD score {ood_score:.2f} exceeds threshold {self.bundle.ood.threshold:.2f}"
                )
            if sigma > self.bundle.config.abstention.max_sigma_bps:
                reasons.append(
                    f"sigma {sigma:.0f} bps exceeds {self.bundle.config.abstention.max_sigma_bps:.0f} bps"
                )
            width_95 = level_widths[-1][1] - level_widths[-1][0]
            if width_95 > self.bundle.config.abstention.max_interval_width_bps:
                reasons.append(
                    f"95% width {width_95:.0f} bps exceeds "
                    f"{self.bundle.config.abstention.max_interval_width_bps:.0f} bps"
                )
            if spread <= self.bundle.config.model.min_spread_bps + 1e-6:
                reasons.append("spread at model lower bound")
            if spread >= self.bundle.config.model.max_spread_bps - 1e-6:
                reasons.append("spread at model upper bound")
            row["confidence"] = "LOW" if reasons else "HIGH"
            row["abstain"] = bool(reasons)
            row["reasons"] = reasons
            row["drivers"] = self._drivers(frame.X.iloc[[i]], i, spread, meta)
            row["comparables"] = list(meta.get("comparable_details", []))
            rows.append(row)
        return pd.DataFrame(rows)

    def _drivers(
        self,
        X_row: pd.DataFrame,
        row_index: int,
        spread: float,
        meta: dict[str, Any],
    ) -> list[dict[str, Any]]:
        drivers = self.bundle.structural.top_drivers(X_row, row=0, k=3)
        comp_spread = float(X_row["comp_mean_spread_bps"].iloc[0])
        if np.isfinite(comp_spread):
            contribution = comp_spread - spread
            drivers.append(
                {
                    "name": "peer_comparables",
                    "contribution": float(contribution),
                    "direction": "UP" if contribution >= 0 else "DOWN",
                    "detail": f"weighted peer spread {comp_spread:.0f} bps vs model {spread:.0f} bps",
                }
            )
        own_last = float(X_row["own_last_spread_bps"].iloc[0])
        if np.isfinite(own_last):
            contribution = own_last - spread
            drivers.append(
                {
                    "name": "own_last_trade",
                    "contribution": float(contribution),
                    "direction": "UP" if contribution >= 0 else "DOWN",
                    "detail": f"own last observed spread {own_last:.0f} bps",
                }
            )
        if len(drivers) < 4 and self.bundle.feature_importance:
            top_feature = next(iter(self.bundle.feature_importance))
            drivers.append(
                {
                    "name": top_feature,
                    "contribution": 0.0,
                    "direction": "UP",
                    "detail": "globally important feature (permutation importance)",
                }
            )
        return drivers[:5]


def _level_key(level: float) -> str:
    return f"{int(round(level * 100))}"


def _spec_from_instrument(instrument: dict[str, Any]) -> BondSpec:
    return BondSpec(
        coupon_rate=float(instrument["coupon_rate"]),
        coupon_frequency=int(instrument["coupon_frequency"]),
        issue_date=instrument["issue_date"],
        maturity_date=instrument["maturity_date"],
        day_count=str(instrument["day_count"]),
        callable=bool(instrument["callable"]),
        putable=bool(instrument["putable"]),
    )


def _spec_from_request(request: PriceRequest) -> BondSpec:
    return BondSpec(
        coupon_rate=request.coupon_rate,
        coupon_frequency=request.coupon_frequency,
        issue_date=request.issue_date,
        maturity_date=request.maturity_date,
        day_count=request.day_count,
        callable=request.callable,
        putable=request.putable,
    )


__all__ = ["PricingEngine", "RawPrediction"]
