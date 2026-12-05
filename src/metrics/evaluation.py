"""Out-of-sample evaluation: point accuracy, interval calibration and baselines."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..config import RATING_BUCKET, RATING_ORDER
from .calibration_metrics import (
    coverage_by_group,
    coverage_summary,
    crps_gaussian,
    interval_score,
    mae,
    mape,
    pinball_loss,
    r2,
    reliability_curve,
    rmse,
)


def build_matrix_reference(builder: Any, split: str = "train") -> dict[str, Any]:
    """Median spread by rating x tenor bucket, fitted only on training trades."""

    allowed = {
        issuer for issuer, value in getattr(builder, "split_by_issuer", {}).items() if value == split
    }
    rows = []
    for idx, spread in enumerate(builder.trade_spread_bps):
        if allowed and builder.trade_issuer[idx] not in allowed:
            continue
        rating = RATING_ORDER[int(round(builder.trade_rating[idx]))]
        tenor = float(builder.trade_tenor[idx])
        rows.append(
            {
                "rating_bucket": RATING_BUCKET[rating],
                "tenor_bucket": _tenor_bucket(tenor),
                "spread_bps": float(spread),
            }
        )
    if not rows:
        raise ValueError("matrix reference has no training trades")
    frame = pd.DataFrame(rows)
    table = frame.groupby(["rating_bucket", "tenor_bucket"])["spread_bps"].median().to_dict()
    return {"table": table, "global": float(frame["spread_bps"].median())}


def matrix_prediction(frame: pd.DataFrame, reference: dict[str, Any]) -> np.ndarray:
    table = reference["table"]
    global_value = float(reference["global"])
    values = []
    for row in frame.itertuples(index=False):
        key = (str(row.rating_bucket), _tenor_bucket(float(row.tenor_years)))
        values.append(float(table.get(key, global_value)))
    return np.asarray(values, dtype=float)


def fit_baseline_recalibrators(
    calib_frame: pd.DataFrame,
    matrix_reference: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """Fit the same held-out affine correction for every point baseline.

    The ensemble is corrected by the engine's own recalibrator, so it is not
    included here.  Giving every baseline its own correction keeps the
    accuracy comparison about model skill rather than about which model
    happened to inherit the trade-print level bias.
    """

    from ..model.recalibration import fit_affine_recalibrator

    matrix = matrix_prediction(calib_frame, matrix_reference)
    own_last = calib_frame["own_last_spread_bps"].to_numpy(dtype=float)
    last_trade = np.where(np.isfinite(own_last), own_last, matrix)
    comp = calib_frame["comp_spread_bps"].to_numpy(dtype=float)
    comp = np.where(np.isfinite(comp), comp, matrix)
    baselines = {
        "matrix_rating_tenor": matrix,
        "last_trade_fallback_matrix": last_trade,
        "comparables_only": comp,
        "structural_only": calib_frame["structural_spread_bps"].to_numpy(dtype=float),
        "gbm_only": calib_frame["gbm_spread_bps"].to_numpy(dtype=float),
    }
    truth = calib_frame["true_spread_bps"].to_numpy(dtype=float)
    groups = calib_frame["issuer_id"].to_numpy(dtype=object)
    result: dict[str, dict[str, float]] = {}
    for name, values in baselines.items():
        recalibrator, _ = fit_affine_recalibrator(values, truth, groups, n_folds=2)
        result[name] = {
            "intercept_bps": float(recalibrator.intercept),
            "slope": float(recalibrator.slope),
            "calib_mae_raw_bps": float(recalibrator.calib_mae_raw_bps),
            "calib_mae_corrected_bps": float(recalibrator.calib_mae_corrected_bps),
        }
    return result


def selective_risk_curve(
    frame: pd.DataFrame,
    fractions: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
) -> list[dict[str, float | int]]:
    """MAE when retaining the lowest-sigma fraction of the book."""

    ordered = frame.sort_values(["sigma_bps", "instrument_id"]).reset_index(drop=True)
    errors = ordered["abs_spread_error"].to_numpy(dtype=float)
    n = len(errors)
    rows: list[dict[str, float | int]] = []
    for fraction in fractions:
        keep = max(1, int(math.ceil(n * fraction)))
        subset = errors[:keep]
        rows.append(
            {
                "retained_fraction": float(fraction),
                "n": int(keep),
                "mae_bps": float(subset.mean()),
                "max_error_bps": float(subset.max()),
            }
        )
    return rows


def evaluate_predictions(
    predictions: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    matrix_reference: dict[str, Any],
    levels: tuple[float, ...],
    tolerance: float = 0.05,
    baseline_recalibration: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    truth_columns = [
        "instrument_id",
        "true_spread_bps",
        "true_yield_pct",
        "true_clean_price",
        "true_dirty_price",
    ]
    missing_truth = [c for c in truth_columns if c not in truth.columns]
    if missing_truth:
        raise ValueError(f"truth frame missing columns: {missing_truth}")
    frame = predictions.merge(truth[truth_columns], on="instrument_id", how="left", validate="many_to_one")
    if frame["true_spread_bps"].isna().any():
        missing = frame.loc[frame["true_spread_bps"].isna(), "instrument_id"].tolist()
        raise ValueError(f"predictions missing truth for {missing[:5]}")

    matrix = matrix_prediction(frame, matrix_reference)
    last_trade = frame["own_last_spread_bps"].to_numpy(dtype=float)
    last_trade = np.where(np.isfinite(last_trade), last_trade, matrix)
    comp = frame["comp_spread_bps"].to_numpy(dtype=float)
    comp = np.where(np.isfinite(comp), comp, matrix)
    baselines = {
        "matrix_rating_tenor": matrix,
        "last_trade_fallback_matrix": last_trade,
        "comparables_only": comp,
        "structural_only": frame["structural_spread_bps"].to_numpy(dtype=float),
        "gbm_only": frame["gbm_spread_bps"].to_numpy(dtype=float),
        "ensemble": frame["spread_bps"].to_numpy(dtype=float),
    }
    truth_spread = frame["true_spread_bps"].to_numpy(dtype=float)
    applied_recalibration: dict[str, dict[str, float]] = {}
    if baseline_recalibration:
        for name, values in baselines.items():
            if name == "ensemble":
                continue
            coefficients = baseline_recalibration.get(name)
            if not coefficients:
                continue
            baselines[name] = (
                float(coefficients["intercept_bps"]) + float(coefficients["slope"]) * values
            )
            applied_recalibration[name] = {
                "intercept_bps": float(coefficients["intercept_bps"]),
                "slope": float(coefficients["slope"]),
            }
    baseline_metrics = {
        name: {
            "mae_bps": mae(values, truth_spread),
            "rmse_bps": rmse(values, truth_spread),
            "r2": r2(values, truth_spread),
            "recalibrated": bool(name in applied_recalibration),
        }
        for name, values in baselines.items()
    }

    point = {
        "n": int(len(frame)),
        "spread_mae_bps": mae(frame["spread_bps"], frame["true_spread_bps"]),
        "spread_rmse_bps": rmse(frame["spread_bps"], frame["true_spread_bps"]),
        "spread_r2": r2(frame["spread_bps"], frame["true_spread_bps"]),
        "yield_mae_bps": mae(frame["yield_pct"], frame["true_yield_pct"]) * 100.0,
        "price_mae": mae(frame["clean_price"], frame["true_clean_price"]),
        "price_rmse": rmse(frame["clean_price"], frame["true_clean_price"]),
        "price_mape_pct": mape(frame["clean_price"], frame["true_clean_price"]) * 100.0,
    }

    interval_metrics: dict[str, Any] = {}
    for level in levels:
        key = f"{int(round(level * 100))}"
        lower = frame[f"spread_bps_{key}_low"].to_numpy(dtype=float)
        upper = frame[f"spread_bps_{key}_high"].to_numpy(dtype=float)
        covered = (truth_spread >= lower) & (truth_spread <= upper)
        frame[f"covered_{key}"] = covered
        interval_metrics[key] = {
            "nominal": level,
            "coverage": coverage_summary(covered, level, tolerance),
            "mean_width_bps": float(np.mean(upper - lower)),
            "mean_interval_score": float(
                np.mean(interval_score(truth_spread, lower, upper, level))
            ),
            "pinball_lower": pinball_loss(truth_spread, lower, (1.0 - level) / 2.0),
            "pinball_upper": pinball_loss(truth_spread, upper, 1.0 - (1.0 - level) / 2.0),
            "crps_gaussian_proxy": crps_gaussian(
                truth_spread, frame["spread_bps"].to_numpy(dtype=float), frame["sigma_bps"].to_numpy(dtype=float)
            ),
            "coverage_by_rating": coverage_by_group(frame, level, "rating_bucket", level, tolerance),
            "coverage_by_liquidity": coverage_by_group(
                frame, level, "liquidity_bucket", level, tolerance
            ),
        }

    levels_sorted = tuple(sorted(levels))
    lower_matrix = np.column_stack(
        [
            frame[f"spread_bps_{int(round(level * 100))}_low"].to_numpy(dtype=float)
            for level in levels_sorted
        ]
    )
    upper_matrix = np.column_stack(
        [
            frame[f"spread_bps_{int(round(level * 100))}_high"].to_numpy(dtype=float)
            for level in levels_sorted
        ]
    )
    reliability = reliability_curve(truth_spread, frame["spread_bps"].to_numpy(), levels_sorted, lower_matrix, upper_matrix)

    interval_comparison: dict[str, Any] = {}
    for label, prefix in (
        ("conformal_normalized", "spread_bps"),
        ("conformal_plain", "plain_spread_bps"),
        ("gaussian_ensemble", "gaussian_spread_bps"),
    ):
        key = "90"
        lower = frame[f"{prefix}_{key}_low"].to_numpy(dtype=float)
        upper = frame[f"{prefix}_{key}_high"].to_numpy(dtype=float)
        covered = (truth_spread >= lower) & (truth_spread <= upper)
        interval_comparison[label] = {
            "coverage": coverage_summary(covered, 0.90, tolerance),
            "mean_width_bps": float(np.mean(upper - lower)),
            "mean_interval_score": float(np.mean(interval_score(truth_spread, lower, upper, 0.90))),
            "pinball_lower": pinball_loss(truth_spread, lower, 0.05),
            "pinball_upper": pinball_loss(truth_spread, upper, 0.95),
        }
    q_lower = frame["quantile_low_spread_bps"].to_numpy(dtype=float)
    q_upper = frame["quantile_high_spread_bps"].to_numpy(dtype=float)
    q_covered = (truth_spread >= q_lower) & (truth_spread <= q_upper)
    interval_comparison["quantile_gbm_90"] = {
        "coverage": coverage_summary(q_covered, 0.90, tolerance),
        "mean_width_bps": float(np.mean(q_upper - q_lower)),
        "mean_interval_score": float(np.mean(interval_score(truth_spread, q_lower, q_upper, 0.90))),
        "pinball_lower": pinball_loss(truth_spread, q_lower, 0.05),
        "pinball_upper": pinball_loss(truth_spread, q_upper, 0.95),
    }

    frame["abs_spread_error"] = np.abs(frame["spread_bps"] - truth_spread)
    worst = (
        frame.sort_values("abs_spread_error", ascending=False)
        .head(12)[
            [
                "instrument_id",
                "rating",
                "sector",
                "liquidity_bucket",
                "spread_bps",
                "true_spread_bps",
                "sigma_bps",
                "confidence",
                "abstain",
            ]
        ]
        .to_dict("records")
    )
    regime = {
        "shift_count": int(frame["regime_shift"].sum()) if "regime_shift" in frame else 0,
        "shift_share": float(frame["regime_shift"].mean()) if "regime_shift" in frame else 0.0,
        "point_sources": (
            {str(k): int(v) for k, v in frame["point_source"].value_counts().items()}
            if "point_source" in frame
            else {}
        ),
    }
    return {
        "n": int(len(frame)),
        "point": point,
        "intervals": interval_metrics,
        "reliability_curve": reliability,
        "baselines": baseline_metrics,
        "interval_comparison_90": interval_comparison,
        "confidence": {
            "high": int((frame["confidence"] == "HIGH").sum()),
            "low": int((frame["confidence"] == "LOW").sum()),
            "abstain_rate": float(frame["abstain"].mean()),
        },
        "selective_risk": selective_risk_curve(frame),
        "regime": regime,
        "worst_instruments": worst,
    }


def _tenor_bucket(tenor: float) -> str:
    if tenor <= 3.0:
        return "0-3Y"
    if tenor <= 7.0:
        return "3-7Y"
    return "7Y+"


__all__ = [
    "build_matrix_reference",
    "evaluate_predictions",
    "fit_baseline_recalibrators",
    "matrix_prediction",
    "selective_risk_curve",
]
