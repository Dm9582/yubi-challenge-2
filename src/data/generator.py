"""Deterministic synthetic corporate-bond market generator.

The generator creates a latent, economically interpretable market and then
publishes only observable data (issuers, instruments, trades, curve).  The
latent fair spread/price is written to ``hidden/truth.csv`` and is loaded only
by the evaluation path.  Every random draw comes from one seeded NumPy
``Generator``; the same seed and config reproduce byte-identical CSVs.

Regime design:
* normal: a transient historical widening episode teaches the model that
  curve shape and peer spreads move, while the as-of regime is 1.0x;
* stress: a different seed, 3.0x credit spreads, 0.3x trade intensity and
  higher quote noise.  It is used exclusively for out-of-sample stress tests.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import RATING_ORDER, RATING_SCORE, SECTOR_NAMES, SENIORITIES, json_safe
from ..pricing.bond import BondSpec, accrued, price_from_spread
from ..pricing.curve import CurveHistory

RATING_BASE_BPS = {"AAA": 30.0, "AA": 55.0, "A": 90.0, "BBB": 160.0, "BB": 320.0}
RATING_PROBABILITIES = np.array([0.15, 0.22, 0.28, 0.23, 0.12])
SECTOR_MULTIPLIER = np.array([0.95, 1.02, 0.90, 1.05, 1.10, 1.00, 0.92, 1.08])
SENIORITY_ADJ_BPS = {"SENIOR_SECURED": -15.0, "SENIOR_UNSECURED": 0.0, "SUBORDINATED": 45.0}
DAY_COUNTS = ("30/360", "30/360", "30/360", "ACT/365", "ACT/365", "ACT/360", "ACT/ACT")


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 42
    n_issuers: int = 360
    as_of: str = "2025-01-15"
    lookback_days: int = 365
    regime: str = "normal"
    spread_multiplier: float = 1.0
    liquidity_multiplier: float = 1.0
    noise_multiplier: float = 1.0
    output_dir: str = "data/sample"
    test_only_sector: int = 6
    calib_only_sector: int = 7

    @property
    def as_of_date(self) -> date:
        return date.fromisoformat(self.as_of)


def generate_dataset(config: GeneratorConfig) -> dict[str, Any]:
    if config.regime not in ("normal", "stress"):
        raise ValueError("regime must be normal or stress")
    rng = np.random.default_rng(config.seed)
    as_of = config.as_of_date
    start = as_of - timedelta(days=config.lookback_days + 30)
    dates = tuple(start + timedelta(days=i) for i in range((as_of - start).days + 1))
    day_index = {d: i for i, d in enumerate(dates)}

    curve_history = _simulate_curve(rng, dates, config.regime)
    issuers = _build_issuers(rng, config)
    splits = _assign_splits(rng, issuers, config)
    issuer_by_id = {issuer["issuer_id"]: issuer for issuer in issuers}
    regime_path = _regime_path(dates, as_of, config)
    noise_by_issuer = {
        issuer["issuer_id"]: _ou_path(rng, len(dates), phi=0.985, sigma=1.0)
        for issuer in issuers
    }

    instruments: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    truth: list[dict[str, Any]] = []
    trade_counter = 0
    instrument_counter = 0

    for issuer in issuers:
        issuer_noise = noise_by_issuer[issuer["issuer_id"]]
        n_instruments = int(min(4, 1 + rng.poisson(1.2)))
        for _ in range(n_instruments):
            instrument_counter += 1
            instrument_id = f"INS{instrument_counter:05d}"
            instrument = _build_instrument(rng, issuer, instrument_id, as_of)
            instruments.append(instrument)

            spec = BondSpec(
                coupon_rate=instrument["coupon_rate"],
                coupon_frequency=instrument["coupon_frequency"],
                issue_date=date.fromisoformat(instrument["issue_date"]),
                maturity_date=date.fromisoformat(instrument["maturity_date"]),
                day_count=instrument["day_count"],
                callable=instrument["callable"],
                putable=instrument["putable"],
            )
            liquidity_score = _liquidity_score(issuer)
            static = _static_spread_components(issuer, instrument, liquidity_score)
            trade_dates = _draw_trade_dates(rng, config, liquidity_score)
            for trade_date in trade_dates:
                trade_counter += 1
                idx = day_index[trade_date]
                tenor = max((spec.maturity_date - trade_date).days / 365.0, 0.05)
                spread = _spread_at(
                    static,
                    tenor,
                    regime_path[idx],
                    float(issuer_noise[idx]),
                    config.spread_multiplier,
                )
                curve = curve_history.at(trade_date)
                # Quote noise is specified in basis points, then converted to
                # percentage points for the yield field.
                quote_noise = float(
                    rng.normal(0.0, (8.0 + 20.0 * (1.0 - liquidity_score)) * config.noise_multiplier)
                ) / 100.0
                observed_yield = curve.zero(tenor) * 100.0 + spread / 100.0 + quote_noise
                observed_yield = float(np.clip(observed_yield, -2.0, 40.0))
                size = float(np.clip(rng.lognormal(math.log(20.0), 0.75) * (0.4 + liquidity_score), 0.1, 500.0))
                trades.append(
                    {
                        "trade_id": f"TRD{trade_counter:07d}",
                        "instrument_id": instrument_id,
                        "trade_date": trade_date.isoformat(),
                        "yield_pct": observed_yield,
                        "trade_size_cr": size,
                        "quote_type": "TRADE" if rng.random() < 0.9 else "INDICATIVE",
                    }
                )

            tenor_asof = max((spec.maturity_date - as_of).days / 365.0, 0.05)
            true_spread = _spread_at(
                static,
                tenor_asof,
                regime_path[-1],
                float(issuer_noise[-1]),
                config.spread_multiplier,
            )
            curve_asof = curve_history.at(as_of)
            true_dirty = price_from_spread(spec, as_of, curve_asof, true_spread)
            true_clean = true_dirty - accrued(spec, as_of)
            true_yield = curve_asof.zero(tenor_asof) * 100.0 + true_spread / 100.0
            truth.append(
                {
                    "instrument_id": instrument_id,
                    "as_of": as_of.isoformat(),
                    "split": splits[issuer["issuer_id"]],
                    "rating": issuer["rating"],
                    "sector": issuer["sector"],
                    "true_spread_bps": true_spread,
                    "true_yield_pct": true_yield,
                    "true_clean_price": true_clean,
                    "true_dirty_price": true_dirty,
                    "liquidity_bucket": "LIQUID" if liquidity_score >= 0.55 else "ILLIQUID",
                }
            )

    out = Path(config.output_dir)
    (out / "hidden").mkdir(parents=True, exist_ok=True)
    _write_csv(out / "issuers.csv", pd.DataFrame(issuers))
    _write_csv(out / "instruments.csv", pd.DataFrame(instruments))
    _write_csv(out / "trades.csv", pd.DataFrame(trades))
    _write_csv(out / "splits.csv", pd.DataFrame(sorted(splits.items())).rename(columns={0: "issuer_id", 1: "split"}))
    _write_csv(
        out / "curve_params.csv",
        pd.DataFrame(
            {
                "date": [d.isoformat() for d in curve_history.dates],
                "b0": curve_history.params[:, 0],
                "b1": curve_history.params[:, 1],
                "b2": curve_history.params[:, 2],
                "b3": curve_history.params[:, 3],
                "tau1": curve_history.params[:, 4],
                "tau2": curve_history.params[:, 5],
            }
        ),
    )
    _write_csv(out / "hidden" / "truth.csv", pd.DataFrame(truth))

    manifest = {
        "generator_version": "1.0.0",
        "config": asdict(config),
        "counts": {
            "issuers": len(issuers),
            "instruments": len(instruments),
            "trades": len(trades),
            "truth_rows": len(truth),
        },
        "split_counts": pd.Series([splits[i] for i in splits]).value_counts().to_dict(),
        "curve_dates": [dates[0].isoformat(), dates[-1].isoformat()],
        "files": [
            "issuers.csv",
            "instruments.csv",
            "trades.csv",
            "splits.csv",
            "curve_params.csv",
            "hidden/truth.csv",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(json_safe(manifest), indent=2), encoding="utf-8")
    return manifest


def _simulate_curve(rng: np.random.Generator, dates: tuple[date, ...], regime: str) -> CurveHistory:
    if regime == "stress":
        base = np.array([0.073, -0.015, 0.010, -0.006, 2.0, 8.0])
    else:
        base = np.array([0.068, -0.018, 0.012, -0.008, 2.0, 8.0])
    phi = 0.995
    vols = np.array([0.00012, 0.00016, 0.00014, 0.00010, 0.0, 0.0])
    params = np.zeros((len(dates), 6))
    state = base.copy()
    for i in range(len(dates)):
        if i:
            state = base + phi * (state - base) + rng.normal(0.0, vols)
            state[4:] = base[4:]
        params[i] = state
    return CurveHistory(dates, params)


def _build_issuers(rng: np.random.Generator, config: GeneratorConfig) -> list[dict[str, Any]]:
    issuers: list[dict[str, Any]] = []
    for i in range(config.n_issuers):
        rating = str(rng.choice(RATING_ORDER, p=RATING_PROBABILITIES))
        score = RATING_SCORE[rating]
        z = float(rng.normal())
        log_size = math.log(5000.0) + 1.05 * z + 0.35 * (2 - score)
        total_assets = float(np.clip(math.exp(log_size), 100.0, 300000.0))
        sector = SECTOR_NAMES[i % len(SECTOR_NAMES)]
        issuers.append(
            {
                "issuer_id": f"ISS{i + 1:04d}",
                "name": f"{sector} Issuer {i + 1:03d}",
                "rating": rating,
                "sector": sector,
                "total_assets_cr": total_assets,
                "country": "IN",
                "issuer_effect_bps": float(rng.normal(0.0, 12.0)),
            }
        )
    return issuers


def _assign_splits(
    rng: np.random.Generator,
    issuers: list[dict[str, Any]],
    config: GeneratorConfig,
) -> dict[str, str]:
    if config.regime == "stress":
        return {issuer["issuer_id"]: "stress" for issuer in issuers}

    splits: dict[str, str] = {}
    by_rating: dict[str, list[dict[str, Any]]] = {rating: [] for rating in RATING_ORDER}
    for issuer in issuers:
        sector_index = SECTOR_NAMES.index(issuer["sector"])
        if sector_index == config.test_only_sector:
            splits[issuer["issuer_id"]] = "test"
        elif sector_index == config.calib_only_sector:
            splits[issuer["issuer_id"]] = "calib"
        else:
            by_rating[issuer["rating"]].append(issuer)

    for rating, group in by_rating.items():
        order = rng.permutation(len(group))
        n = len(group)
        n_train = max(1, int(round(0.70 * n)))
        n_calib = max(1, int(round(0.15 * n))) if n >= 4 else 0
        n_test = max(1, n - n_train - n_calib) if n >= 4 else 0
        for position, index in enumerate(order):
            issuer_id = group[int(index)]["issuer_id"]
            if position < n_train:
                splits[issuer_id] = "train"
            elif position < n_train + n_calib:
                splits[issuer_id] = "calib"
            else:
                splits[issuer_id] = "test"
        # Keep the arithmetic explicit for small groups.
        if n < 4:
            for issuer in group:
                splits.setdefault(issuer["issuer_id"], "train")
        _ = (n_test, rating)
    return splits


def _build_instrument(
    rng: np.random.Generator,
    issuer: dict[str, Any],
    instrument_id: str,
    as_of: date,
) -> dict[str, Any]:
    if rng.random() < 0.05:
        coupon = 0.0
    else:
        coupon = float(rng.choice([4.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5]))
    frequency = int(rng.choice([1, 2, 2, 2, 4], p=[0.15, 0.25, 0.25, 0.25, 0.10]))
    years_issued = float(rng.uniform(1.0, 8.0))
    issue_date = as_of - timedelta(days=int(round(365 * years_issued)))
    years_left = float(rng.uniform(0.75, 15.0))
    maturity_date = as_of + timedelta(days=int(round(365 * years_left)))
    seniority = str(rng.choice(SENIORITIES, p=[0.20, 0.60, 0.20]))
    option_draw = rng.random()
    callable = bool(option_draw < 0.20)
    putable = bool(0.20 <= option_draw < 0.30)
    return {
        "instrument_id": instrument_id,
        "issuer_id": issuer["issuer_id"],
        "coupon_rate": coupon,
        "coupon_frequency": frequency,
        "issue_date": issue_date.isoformat(),
        "maturity_date": maturity_date.isoformat(),
        "seniority": seniority,
        "callable": callable,
        "putable": putable,
        "day_count": str(rng.choice(DAY_COUNTS)),
        "currency": "INR",
        "idio_bps": float(rng.normal(0.0, 8.0)),
    }


def _liquidity_score(issuer: dict[str, Any]) -> float:
    z_size = (math.log(issuer["total_assets_cr"]) - math.log(5000.0)) / 1.05
    score = 0.50 + 0.22 * z_size + 0.08 * (2 - RATING_SCORE[issuer["rating"]])
    return float(np.clip(score, 0.05, 0.95))


def _static_spread_components(
    issuer: dict[str, Any],
    instrument: dict[str, Any],
    liquidity_score: float,
) -> dict[str, float]:
    sector_index = SECTOR_NAMES.index(issuer["sector"])
    z_size = (math.log(issuer["total_assets_cr"]) - math.log(5000.0)) / 1.05
    credit_base = (
        RATING_BASE_BPS[issuer["rating"]] * SECTOR_MULTIPLIER[sector_index]
        - 12.0 * z_size
        + 8.0 * (2 - RATING_SCORE[issuer["rating"]])
    )
    return {
        "credit_base": credit_base,
        "issuer_effect": float(issuer.get("issuer_effect_bps", 0.0)),
        "seniority_adj": SENIORITY_ADJ_BPS[instrument["seniority"]],
        "option_adj": 18.0 if instrument["callable"] else (-12.0 if instrument["putable"] else 0.0),
        "liquidity_premium": 10.0 + 70.0 * (1.0 - liquidity_score),
        "idio": float(instrument.get("idio_bps", 0.0)),
    }


def _spread_at(
    static: dict[str, float],
    tenor_years: float,
    regime: float,
    issuer_noise: float,
    spread_multiplier: float,
) -> float:
    effective_regime = regime * spread_multiplier
    spread = (
        static["credit_base"] * effective_regime
        + 3.5 * tenor_years
        + static["seniority_adj"]
        + static["option_adj"]
        + static["liquidity_premium"] * (1.0 + 0.5 * (effective_regime - 1.0))
        + static["issuer_effect"]
        + static["idio"]
        + issuer_noise
    )
    return float(max(spread, 5.0))


def _regime_path(dates: tuple[date, ...], as_of: date, config: GeneratorConfig) -> np.ndarray:
    """Historical regime shape; the as-of level multiplier is applied once in ``_spread_at``."""

    path = np.ones(len(dates), dtype=float)
    if config.regime == "normal":
        for i, value in enumerate(dates):
            days_before = (as_of - value).days
            path[i] += 0.25 * math.exp(-0.5 * ((days_before - 120.0) / 22.0) ** 2)
    return path


def _ou_path(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = phi * values[i - 1] + rng.normal(0.0, sigma)
    return values


def _draw_trade_dates(
    rng: np.random.Generator,
    config: GeneratorConfig,
    liquidity_score: float,
) -> list[date]:
    as_of = config.as_of_date
    intensity = 7.0 * liquidity_score * config.liquidity_multiplier
    count = int(min(12, rng.poisson(intensity * config.lookback_days / 365.0)))
    if count == 0:
        return []
    offsets = rng.integers(0, config.lookback_days, size=count)
    return sorted({as_of - timedelta(days=int(x)) for x in offsets if int(x) > 0})


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, float_format="%.10f", lineterminator="\n")


__all__ = ["GeneratorConfig", "generate_dataset"]
