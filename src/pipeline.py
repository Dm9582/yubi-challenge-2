"""End-to-end orchestration: train -> calibrate -> evaluate -> report."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn

from .calibration.conformal import AdaptiveConformal
from .config import AppConfig, json_safe, set_global_seed
from .data.loader import load_market, load_truth
from .metrics.calibration_metrics import coverage_summary
from .metrics.evaluation import (
    build_matrix_reference,
    evaluate_predictions,
    fit_baseline_recalibrators,
)
from .metrics.report import render_report
from .model.engine import PricingEngine
from .model.ensemble import ModelBundle, load_bundle, save_bundle, train_model
from .model.features import FeatureBuilder


def train_and_calibrate(config: AppConfig) -> tuple[ModelBundle, PricingEngine, FeatureBuilder, dict[str, Any]]:
    set_global_seed(config.seed)
    load_started = time.perf_counter()
    market = load_market(config.data_dir, _as_date(config.as_of), config.lookback_days)
    truth = load_truth(config.data_dir)
    load_seconds = time.perf_counter() - load_started
    builder = FeatureBuilder(market, config)
    started = time.perf_counter()
    bundle, train_frame = train_model(market, config, builder=builder)
    train_seconds = time.perf_counter() - started
    engine = PricingEngine(bundle, market, builder=builder)
    calibrate_started = time.perf_counter()
    calibration_frame = engine.calibrate(truth)
    calibrate_seconds = time.perf_counter() - calibrate_started
    metadata = {
        "load_seconds": load_seconds,
        "train_seconds": train_seconds,
        "calibrate_seconds": calibrate_seconds,
        "n_train_rows": int(len(train_frame.X)),
        "n_train_issuers": int(len(np.unique(train_frame.groups))),
        "n_calibration_instruments": int(len(calibration_frame)),
        "model": bundle.train_stats,
        "point_calibration": bundle.point_calibration,
        "rss_mb": _rss_mb(),
    }
    return bundle, engine, builder, metadata


def run_pipeline(config: AppConfig, *, write: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    bundle, engine, builder, train_meta = train_and_calibrate(config)
    truth = load_truth(config.data_dir)
    test_started = time.perf_counter()
    matrix_reference = build_matrix_reference(builder, split="train")
    if engine.calibration_frame is None:
        raise RuntimeError("calibration frame was not retained")
    baseline_recalibration = fit_baseline_recalibrators(
        engine.calibration_frame, matrix_reference
    )
    bundle.baseline_recalibration = baseline_recalibration
    test_predictions = engine.predict_split("test")
    test_metrics = evaluate_predictions(
        test_predictions,
        truth,
        matrix_reference=matrix_reference,
        levels=config.calibration.levels,
        baseline_recalibration=baseline_recalibration,
    )
    test_seconds = time.perf_counter() - test_started

    stress_started = time.perf_counter()
    stress_market = load_market(config.stress_dir, _as_date(config.as_of), config.lookback_days)
    stress_truth = load_truth(config.stress_dir)
    stress_engine = PricingEngine(bundle, stress_market)
    stress_predictions = stress_engine.predict_split("stress")
    stress_metrics = evaluate_predictions(
        stress_predictions,
        stress_truth,
        matrix_reference=matrix_reference,
        levels=config.calibration.levels,
        baseline_recalibration=baseline_recalibration,
    )
    adaptive = _adaptive_stress(
        bundle,
        stress_predictions,
        stress_truth,
        gamma=config.calibration.aci_gamma,
        alpha_min=config.calibration.aci_alpha_min,
        alpha_max=config.calibration.aci_alpha_max,
    )
    ungated_predictions = stress_engine.predict_split("stress", use_regime_gate=False)
    ungated_metrics = evaluate_predictions(
        ungated_predictions,
        stress_truth,
        matrix_reference=matrix_reference,
        levels=config.calibration.levels,
        baseline_recalibration=baseline_recalibration,
    )
    ungated_adaptive = _adaptive_stress(
        bundle,
        ungated_predictions,
        stress_truth,
        gamma=config.calibration.aci_gamma,
        alpha_min=config.calibration.aci_alpha_min,
        alpha_max=config.calibration.aci_alpha_max,
    )
    ablation = {
        "regime_threshold_bps": float(bundle.regime_threshold_bps),
        "gated": _ablation_summary(stress_metrics, adaptive),
        "ungated": _ablation_summary(ungated_metrics, ungated_adaptive),
    }
    stress_seconds = time.perf_counter() - stress_started

    elapsed = time.perf_counter() - started
    stages = {
        "load_seconds": train_meta["load_seconds"],
        "train_seconds": train_meta["train_seconds"],
        "calibrate_seconds": train_meta["calibrate_seconds"],
        "test_evaluate_seconds": test_seconds,
        "stress_evaluate_seconds": stress_seconds,
    }
    metrics: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "as_of": config.as_of,
        "seed": config.seed,
        "environment": _environment(),
        "config": asdict(config),
        "dataset": {
            "sample_issuers": int(len(engine.market.issuers)),
            "sample_instruments": int(len(engine.market.instruments)),
            "sample_trades": int(len(engine.market.trades)),
            "test_instruments": int(len(test_predictions)),
            "stress_issuers": int(len(stress_market.issuers)),
            "stress_instruments": int(len(stress_predictions)),
            "stress_trades": int(len(stress_market.trades)),
        },
        "train": train_meta,
        "test": test_metrics,
        "stress": stress_metrics,
        "adaptive_conformal": adaptive,
        "stress_ablation": ablation,
        "runtime_seconds": elapsed,
        "rss_mb": _rss_mb(),
    }
    if write:
        config.reports_dir.mkdir(parents=True, exist_ok=True)
        write_started = time.perf_counter()
        save_bundle(bundle, config.reports_dir / "model.pkl")
        _save_predictions(config.reports_dir / "predictions_test.csv", test_predictions)
        _save_predictions(config.reports_dir / "predictions_stress.csv", stress_predictions)
        _save_reliability(config.reports_dir / "reliability.csv", test_metrics)
        _save_bucket_tables(config.reports_dir / "coverage_by_bucket.csv", test_metrics)
        stages["artifact_write_seconds"] = time.perf_counter() - write_started
        report_started = time.perf_counter()
        render_report(
            metrics=metrics,
            predictions=test_predictions,
            reports_dir=config.reports_dir,
            config=config,
        )
        stages["report_render_seconds"] = time.perf_counter() - report_started
        stages["total_seconds"] = time.perf_counter() - started
        metrics["stages"] = stages
        metrics["runtime_seconds"] = stages["total_seconds"]
        # Metrics are written last so the file carries the full wall-clock time.
        _write_json(config.reports_dir / "metrics.json", metrics)
    return metrics


def evaluate_saved(config: AppConfig) -> dict[str, Any]:
    bundle = load_bundle(config.reports_dir / "model.pkl")
    market = load_market(config.data_dir, _as_date(config.as_of), config.lookback_days)
    truth = load_truth(config.data_dir)
    builder = FeatureBuilder(market, config)
    engine = PricingEngine(bundle, market, builder=builder)
    matrix_reference = build_matrix_reference(builder, split="train")
    test_predictions = engine.predict_split("test")
    test_metrics = evaluate_predictions(
        test_predictions,
        truth,
        matrix_reference=matrix_reference,
        levels=config.calibration.levels,
        baseline_recalibration=bundle.baseline_recalibration,
    )
    stress_market = load_market(config.stress_dir, _as_date(config.as_of), config.lookback_days)
    stress_truth = load_truth(config.stress_dir)
    stress_engine = PricingEngine(bundle, stress_market)
    stress_predictions = stress_engine.predict_split("stress")
    stress_metrics = evaluate_predictions(
        stress_predictions,
        stress_truth,
        matrix_reference=matrix_reference,
        levels=config.calibration.levels,
        baseline_recalibration=bundle.baseline_recalibration,
    )
    adaptive = _adaptive_stress(
        bundle,
        stress_predictions,
        stress_truth,
        gamma=config.calibration.aci_gamma,
        alpha_min=config.calibration.aci_alpha_min,
        alpha_max=config.calibration.aci_alpha_max,
    )
    ungated_predictions = stress_engine.predict_split("stress", use_regime_gate=False)
    ungated_metrics = evaluate_predictions(
        ungated_predictions,
        stress_truth,
        matrix_reference=matrix_reference,
        levels=config.calibration.levels,
        baseline_recalibration=bundle.baseline_recalibration,
    )
    ungated_adaptive = _adaptive_stress(
        bundle,
        ungated_predictions,
        stress_truth,
        gamma=config.calibration.aci_gamma,
        alpha_min=config.calibration.aci_alpha_min,
        alpha_max=config.calibration.aci_alpha_max,
    )
    ablation = {
        "regime_threshold_bps": float(bundle.regime_threshold_bps),
        "gated": _ablation_summary(stress_metrics, adaptive),
        "ungated": _ablation_summary(ungated_metrics, ungated_adaptive),
    }
    metrics = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "as_of": config.as_of,
        "seed": config.seed,
        "environment": _environment(),
        "config": asdict(config),
        "dataset": {
            "sample_issuers": int(len(market.issuers)),
            "sample_instruments": int(len(market.instruments)),
            "sample_trades": int(len(market.trades)),
            "test_instruments": int(len(test_predictions)),
            "stress_issuers": int(len(stress_market.issuers)),
            "stress_instruments": int(len(stress_predictions)),
            "stress_trades": int(len(stress_market.trades)),
        },
        "train": bundle.train_stats,
        "test": test_metrics,
        "stress": stress_metrics,
        "adaptive_conformal": adaptive,
        "stress_ablation": ablation,
        "runtime_seconds": None,
        "rss_mb": _rss_mb(),
    }
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    _write_json(config.reports_dir / "metrics.json", metrics)
    _save_predictions(config.reports_dir / "predictions_test.csv", test_predictions)
    _save_predictions(config.reports_dir / "predictions_stress.csv", stress_predictions)
    _save_reliability(config.reports_dir / "reliability.csv", test_metrics)
    _save_bucket_tables(config.reports_dir / "coverage_by_bucket.csv", test_metrics)
    render_report(
        metrics=metrics,
        predictions=test_predictions,
        reports_dir=config.reports_dir,
        config=config,
    )
    return metrics


def _ablation_summary(metrics: dict[str, Any], adaptive: dict[str, Any]) -> dict[str, Any]:
    return {
        "mae_bps": float(metrics["point"]["spread_mae_bps"]),
        "rmse_bps": float(metrics["point"]["spread_rmse_bps"]),
        "r2": float(metrics["point"]["spread_r2"]),
        "price_mae": float(metrics["point"]["price_mae"]),
        "static_coverage_90": float(metrics["intervals"]["90"]["coverage"]["coverage"]),
        "static_width_bps": float(metrics["intervals"]["90"]["mean_width_bps"]),
        "aci_coverage_90": float(adaptive["aci_coverage"]["coverage"]),
        "aci_width_bps": float(adaptive["aci_mean_width_bps"]),
        "abstain_rate": float(metrics["confidence"]["abstain_rate"]),
        "regime_shift_share": float(metrics["regime"]["shift_share"]),
    }


def _adaptive_stress(
    bundle: ModelBundle,
    predictions: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    gamma: float,
    alpha_min: float,
    alpha_max: float,
) -> dict[str, Any]:
    if bundle.calibration is None:
        raise ValueError("adaptive conformal requires a fitted calibration object")
    merged = predictions.merge(
        truth[["instrument_id", "true_spread_bps"]],
        on="instrument_id",
        how="left",
        validate="many_to_one",
    ).sort_values("instrument_id")
    aci = AdaptiveConformal(
        scores=bundle.calibration.abs_scores,
        target_alpha=0.10,
        gamma=gamma,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
        normalized=False,
        window=300,
    )
    covered = []
    widths = []
    for row in merged.itertuples(index=False):
        is_covered, low, high = aci.observe(
            float(row.true_spread_bps), float(row.spread_bps), float(row.sigma_bps)
        )
        covered.append(is_covered)
        widths.append(high - low)
    summary = coverage_summary(covered, 0.90, 0.05)
    half = len(covered) // 2
    first_half = coverage_summary(covered[:half], 0.90, 0.05)
    second_half = coverage_summary(covered[half:], 0.90, 0.05)
    static_key = "90"
    static = merged[f"spread_bps_{static_key}_low"].notna()
    static_low = merged[f"spread_bps_{static_key}_low"].to_numpy(dtype=float)
    static_high = merged[f"spread_bps_{static_key}_high"].to_numpy(dtype=float)
    static_covered = (merged["true_spread_bps"].to_numpy(dtype=float) >= static_low) & (
        merged["true_spread_bps"].to_numpy(dtype=float) <= static_high
    )
    static_summary = coverage_summary(static_covered, 0.90, 0.05)
    return {
        "target": 0.90,
        "gamma": gamma,
        "n": int(len(merged)),
        "static_coverage": static_summary,
        "aci_coverage": summary,
        "static_mean_width_bps": float(np.mean(static_high - static_low)),
        "aci_mean_width_bps": float(np.mean(widths)),
        "alpha_start": float(aci.history[0]),
        "alpha_final": (
            float(aci.current_alpha)
            if aci.current_alpha is not None
            else float(aci.history[0])
        ),
        "alpha_mean": float(np.mean(aci.history)),
        "score_buffer_size": int(len(aci.score_buffer)),
        "window": aci.window,
        "normalized_scores": bool(aci.normalized),
        "first_half_coverage": first_half,
        "second_half_coverage": second_half,
        "coverage_improvement": float(summary["coverage"] - static_summary["coverage"]),
        "all_static_columns_present": bool(static.all()),
    }


def _save_predictions(path: Path, predictions: pd.DataFrame) -> None:
    drop = [c for c in ("drivers", "comparables", "reasons") if c in predictions.columns]
    predictions.drop(columns=drop).to_csv(path, index=False, float_format="%.8f", lineterminator="\n")


def _save_reliability(path: Path, metrics: dict[str, Any]) -> None:
    pd.DataFrame(metrics["reliability_curve"]).to_csv(
        path, index=False, float_format="%.8f", lineterminator="\n"
    )


def _save_bucket_tables(path: Path, metrics: dict[str, Any]) -> None:
    rows = []
    for key, interval in metrics["intervals"].items():
        for group_type in ("coverage_by_rating", "coverage_by_liquidity"):
            for item in interval[group_type]:
                rows.append(
                    {
                        "level": key,
                        "group_type": group_type,
                        "group": item["group"],
                        "n": item["n"],
                        "coverage": item["coverage"],
                        "wilson_low": item["wilson_low"],
                        "wilson_high": item["wilson_high"],
                        "passes": item["passes"],
                    }
                )
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.8f", lineterminator="\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")


def _environment() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": psutil.cpu_count(logical=True),
        "ram_gb": round(memory.total / (1024**3), 2),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "thread_env": {
            key: __import__("os").environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")
        },
    }


def _rss_mb() -> float:
    return float(psutil.Process().memory_info().rss / (1024**2))


def _as_date(value: str) -> Any:
    from datetime import date

    return date.fromisoformat(value)
