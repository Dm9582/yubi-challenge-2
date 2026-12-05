"""Held-out affine recalibration of raw spread predictions.

Trade prints embed a transient liquidity/negotiation premium that is not part
of the latent OAS we are asked to value.  A model trained on trade-time spreads
therefore inherits a level bias at the valuation date.  The calibration split is
held out from training and observed at the same as-of date, so it can estimate
that basis without touching the test issuers.

The correction is a two-parameter Huber regression ``truth = a + b * raw``.
Huber is used instead of least squares because a handful of distressed prints
would otherwise dominate the slope.  Conformal scores are produced with
cross-fitted corrections (fit on one issuer fold, applied to the other) so the
score set is not optimistically in-sample.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import HuberRegressor

MIN_FIT_ROWS = 20
SLOPE_BOUNDS = (0.25, 1.75)


@dataclass
class AffineRecalibrator:
    intercept: float = 0.0
    slope: float = 1.0
    method: str = "identity"
    n_fit: int = 0
    folds: int = 0
    calib_mae_raw_bps: float = float("nan")
    calib_mae_corrected_bps: float = float("nan")
    calib_mae_crossfit_bps: float = float("nan")
    fallback: bool = False

    def predict(self, values: np.ndarray | Iterable[float]) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        return self.intercept + self.slope * array

    def to_dict(self) -> dict[str, Any]:
        return {
            "intercept_bps": float(self.intercept),
            "slope": float(self.slope),
            "method": self.method,
            "n_fit": int(self.n_fit),
            "folds": int(self.folds),
            "calib_mae_raw_bps": float(self.calib_mae_raw_bps),
            "calib_mae_corrected_bps": float(self.calib_mae_corrected_bps),
            "calib_mae_crossfit_bps": float(self.calib_mae_crossfit_bps),
            "fallback": bool(self.fallback),
        }


def _fit_one(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float, str, bool]:
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if len(pred) < MIN_FIT_ROWS or not np.isfinite(pred).all() or not np.isfinite(truth).all():
        shift = float(np.nanmedian(truth - pred)) if len(pred) else 0.0
        if not np.isfinite(shift):
            shift = 0.0
        return shift, 1.0, "median_shift", True
    try:
        model = HuberRegressor(epsilon=1.35, alpha=1e-6, max_iter=500)
        model.fit(pred.reshape(-1, 1), truth)
        intercept = float(model.intercept_)
        slope = float(model.coef_[0])
        method = "huber"
    except Exception:  # pragma: no cover - numerical fallback
        intercept = float(np.mean(truth - pred))
        slope = 1.0
        method = "mean_shift"
    if not np.isfinite(intercept) or not np.isfinite(slope) or slope <= 0.0:
        intercept = float(np.nanmedian(truth - pred))
        slope = 1.0
        method = "median_shift"
    slope = float(np.clip(slope, *SLOPE_BOUNDS))
    return intercept, slope, method, False


def fit_affine_recalibrator(
    pred: np.ndarray,
    truth: np.ndarray,
    groups: np.ndarray,
    *,
    n_folds: int = 2,
) -> tuple[AffineRecalibrator, np.ndarray]:
    """Fit the final correction and return issuer-grouped cross-fitted values."""

    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    groups = np.asarray(groups, dtype=object)
    if len(pred) != len(truth) or len(pred) != len(groups):
        raise ValueError("pred, truth and groups must have equal length")
    intercept, slope, method, fallback = _fit_one(pred, truth)
    calibrator = AffineRecalibrator(
        intercept=intercept,
        slope=slope,
        method=method,
        n_fit=int(len(pred)),
        folds=0,
        calib_mae_raw_bps=float(np.mean(np.abs(truth - pred))),
        calib_mae_corrected_bps=float(np.mean(np.abs(truth - (intercept + slope * pred)))),
        fallback=fallback,
    )

    crossfit = calibrator.predict(pred)
    unique = np.array(sorted(set(groups.tolist())), dtype=object)
    if len(unique) >= n_folds * 4 and n_folds >= 2:
        fold_of = {group: index % n_folds for index, group in enumerate(unique)}
        folds = np.array([fold_of[group] for group in groups], dtype=int)
        for fold in range(n_folds):
            train_mask = folds != fold
            apply_mask = ~train_mask
            if train_mask.sum() < MIN_FIT_ROWS or apply_mask.sum() == 0:
                continue
            fold_intercept, fold_slope, _, _ = _fit_one(pred[train_mask], truth[train_mask])
            crossfit[apply_mask] = fold_intercept + fold_slope * pred[apply_mask]
        calibrator.folds = int(n_folds)
    calibrator.calib_mae_crossfit_bps = float(np.mean(np.abs(truth - crossfit)))
    return calibrator, crossfit


__all__ = ["AffineRecalibrator", "fit_affine_recalibrator"]
