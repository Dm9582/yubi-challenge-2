"""Stacked ensemble training and artifact management.

Base learners:
1. peer comparables (kernel-weighted, staleness-decayed, issuer-disjoint);
2. a regularized structural spread model;
3. a monotone HistGradientBoosting spread model.

A ridge meta-learner is fitted on out-of-fold base predictions produced by
GroupKFold on issuer.  A second gradient-boosted "difficulty" model turns
out-of-fold absolute residuals into a locally adaptive sigma used by normalized
conformal prediction.
"""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from ..calibration.conformal import ConformalCalibrator
from ..config import (
    AbstentionConfig,
    AppConfig,
    CalibrationConfig,
    ModelConfig,
    set_global_seed,
)
from ..data.loader import MarketData
from .features import FEATURE_NAMES, FeatureBuilder, FeatureFrame
from .gbm import SpreadGBM
from .ood import OODDetector
from .structural import StructuralSpreadModel

MODEL_VERSION = "1.0.0"


@dataclass
class ModelBundle:
    structural: StructuralSpreadModel
    gbm: SpreadGBM
    meta: Ridge
    sigma_model: Any
    quantile_low: SpreadGBM
    quantile_high: SpreadGBM
    ood: OODDetector
    config: AppConfig
    as_of: Any
    seed: int
    feature_names: tuple[str, ...] = FEATURE_NAMES
    comp_fill: float = 0.0
    global_comp_std: float = 50.0
    residual_std_by_rating: np.ndarray = field(default_factory=lambda: np.zeros(5))
    feature_importance: dict[str, float] = field(default_factory=dict)
    cv_folds: list[dict[str, Any]] = field(default_factory=list)
    train_stats: dict[str, Any] = field(default_factory=dict)
    calibration: ConformalCalibrator | None = None
    plain_calibration: ConformalCalibrator | None = None
    point_intercept: float = 0.0
    point_slope: float = 1.0
    point_calibration: dict[str, Any] = field(default_factory=dict)
    baseline_recalibration: dict[str, dict[str, float]] = field(default_factory=dict)
    regime_threshold_bps: float = float("inf")
    regime_fallback: str = "comparables"
    version: str = MODEL_VERSION

    def __getstate__(self) -> dict[str, Any]:
        """Serialize the config without platform-specific Path objects.

        A pickle written on Windows otherwise embeds ``WindowsPath`` and cannot
        be loaded on Linux (or vice versa).  Only the model/calibration policy
        fields are needed at inference time; filesystem paths are retained as
        plain strings for provenance.
        """

        state = dict(self.__dict__)
        config = self.config
        state["config"] = {
            "seed": config.seed,
            "as_of": config.as_of,
            "lookback_days": config.lookback_days,
            "data_dir": str(config.data_dir),
            "stress_dir": str(config.stress_dir),
            "reports_dir": str(config.reports_dir),
            "model": asdict(config.model),
            "calibration": asdict(config.calibration),
            "abstention": asdict(config.abstention),
            "api_host": config.api_host,
            "api_port": config.api_port,
        }
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        config = state.get("config")
        if isinstance(config, dict):
            state = dict(state)
            state["config"] = AppConfig(
                seed=int(config["seed"]),
                as_of=str(config["as_of"]),
                lookback_days=int(config["lookback_days"]),
                data_dir=Path(str(config["data_dir"])),
                stress_dir=Path(str(config["stress_dir"])),
                reports_dir=Path(str(config["reports_dir"])),
                model=ModelConfig(**config["model"]),
                calibration=CalibrationConfig(**config["calibration"]),
                abstention=AbstentionConfig(**config["abstention"]),
                api_host=str(config["api_host"]),
                api_port=int(config["api_port"]),
            )
        self.__dict__.update(state)

    def correct_spread(self, raw_spread: np.ndarray | float) -> np.ndarray:
        values = self.point_intercept + self.point_slope * np.asarray(raw_spread, dtype=float)
        return np.clip(values, self.config.model.min_spread_bps, self.config.model.max_spread_bps)

    def predict_components(self, X: pd.DataFrame) -> pd.DataFrame:
        comp = X["comp_mean_spread_bps"].to_numpy(dtype=float)
        comp = np.where(np.isnan(comp), self.comp_fill, comp)
        structural = self.structural.predict(X)
        gbm = self.gbm.predict(X)
        meta_input = np.column_stack([comp, structural, gbm])
        spread = np.asarray(self.meta.predict(meta_input), dtype=float)
        spread = np.clip(spread, self.config.model.min_spread_bps, self.config.model.max_spread_bps)
        sigma_base = self._sigma_base(X, comp, structural, gbm)
        difficulty = np.exp(self.sigma_model.predict(X.to_numpy(dtype=float)))
        sigma = np.clip(sigma_base * difficulty, 5.0, 2000.0)
        ood = self.ood.score(X)
        return pd.DataFrame(
            {
                "spread_bps": spread,
                "sigma_bps": sigma,
                "comp_spread_bps": comp,
                "structural_spread_bps": structural,
                "gbm_spread_bps": gbm,
                "sigma_base_bps": sigma_base,
                "ood_score": ood,
            },
            index=X.index,
        )

    def predict_spread(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(
            self.predict_components(X)["spread_bps"].to_numpy(dtype=float),
            dtype=float,
        )

    def _sigma_base(
        self,
        X: pd.DataFrame,
        comp: np.ndarray,
        structural: np.ndarray,
        gbm: np.ndarray,
    ) -> np.ndarray:
        comp_std = X["comp_std_spread_bps"].to_numpy(dtype=float)
        comp_std = np.where(np.isnan(comp_std), self.global_comp_std, comp_std)
        n_eff = np.maximum(X["comp_n_eff"].to_numpy(dtype=float), 1.0)
        peer_term = comp_std / np.sqrt(n_eff)
        disagreement = np.std(np.column_stack([comp, structural, gbm]), axis=1)
        rating_index = np.clip(np.rint(X["rating_score"].to_numpy(dtype=float)), 0, 4).astype(int)
        bucket_term = self.residual_std_by_rating[rating_index]
        return np.asarray(
            np.clip(
                np.sqrt(peer_term**2 + disagreement**2 + bucket_term**2) + 5.0,
                5.0,
                2000.0,
            ),
            dtype=float,
        )


def train_model(
    market: MarketData,
    config: AppConfig,
    builder: FeatureBuilder | None = None,
) -> tuple[ModelBundle, FeatureFrame]:
    set_global_seed(config.seed)
    builder = builder if builder is not None else FeatureBuilder(market, config)
    train = builder.build_training_frame("train")
    assert train.y is not None
    X = train.X
    y = train.y
    groups = train.groups

    unique_groups = np.unique(groups)
    n_splits = int(min(config.model.n_splits, len(unique_groups)))
    if n_splits < 2:
        raise ValueError("at least two issuer groups are required for grouped CV")

    comp = X["comp_mean_spread_bps"].to_numpy(dtype=float)
    comp_fill = float(np.nanmedian(comp)) if np.isfinite(comp).any() else float(np.mean(y))
    comp_filled = np.where(np.isnan(comp), comp_fill, comp)
    global_comp_std = float(np.nanstd(comp)) if np.isfinite(comp).any() else float(np.std(y))
    global_comp_std = max(global_comp_std, 1.0)

    oof_structural = np.zeros(len(X))
    oof_gbm = np.zeros(len(X))
    folds: list[dict[str, Any]] = []
    splitter = GroupKFold(n_splits=n_splits)
    for train_idx, val_idx in splitter.split(X, y, groups):
        structural_fold = StructuralSpreadModel(alpha=config.model.structural_alpha).fit(
            X.iloc[train_idx], y[train_idx]
        )
        gbm_fold = _new_gbm(config, quantile=None).fit(X.iloc[train_idx], y[train_idx])
        oof_structural[val_idx] = structural_fold.predict(X.iloc[val_idx])
        oof_gbm[val_idx] = gbm_fold.predict(X.iloc[val_idx])
        folds.append(
            {
                "train_groups": sorted(set(groups[train_idx].tolist())),
                "val_groups": sorted(set(groups[val_idx].tolist())),
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
            }
        )

    structural = StructuralSpreadModel(alpha=config.model.structural_alpha).fit(X, y)
    gbm = _new_gbm(config, quantile=None).fit(X, y)
    meta = Ridge(alpha=config.model.meta_alpha)
    meta.fit(np.column_stack([comp_filled, oof_structural, oof_gbm]), y)
    meta_oof = meta.predict(np.column_stack([comp_filled, oof_structural, oof_gbm]))
    residuals = y - meta_oof

    residual_std_by_rating = np.zeros(5)
    global_residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 50.0
    for rating in range(5):
        mask = np.rint(X["rating_score"].to_numpy(dtype=float)) == rating
        if mask.sum() > 2:
            residual_std_by_rating[rating] = float(np.std(residuals[mask], ddof=1))
        else:
            residual_std_by_rating[rating] = global_residual_std
    residual_std_by_rating = np.maximum(residual_std_by_rating, 5.0)

    sigma_base_train = _sigma_base_from_arrays(
        X, comp_filled, oof_structural, oof_gbm, residual_std_by_rating, global_comp_std
    )
    difficulty_target = np.log(np.abs(residuals) / sigma_base_train + 1e-3)
    from sklearn.ensemble import HistGradientBoostingRegressor

    sigma_model = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=config.model.sigma_max_iter,
        max_depth=3,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=config.seed,
    ).fit(X.to_numpy(dtype=float), difficulty_target)

    quantile_low = _new_gbm(config, quantile=0.05).fit(X, y)
    quantile_high = _new_gbm(config, quantile=0.95).fit(X, y)
    ood = OODDetector().fit(X, threshold=config.abstention.ood_threshold)

    importance = permutation_importance(
        gbm.model,
        X.to_numpy(dtype=float),
        y,
        n_repeats=2,
        random_state=config.seed,
        scoring="neg_mean_absolute_error",
    )
    feature_importance = {
        name: float(value) for name, value in zip(X.columns, importance.importances_mean, strict=False)
    }
    feature_importance = dict(
        sorted(feature_importance.items(), key=lambda item: item[1], reverse=True)
    )

    market_levels = train.meta["market_level_bps"].to_numpy(dtype=float)
    market_levels = market_levels[np.isfinite(market_levels)]
    regime_threshold = float(np.quantile(market_levels, 0.99)) if len(market_levels) else float("inf")
    train_stats = {
        "n_trade_rows": int(len(X)),
        "n_instruments": int(train.meta["instrument_id"].nunique()),
        "n_issuers": int(len(unique_groups)),
        "target_mean_bps": float(np.mean(y)),
        "target_std_bps": float(np.std(y)),
        "oof_mae_bps": float(np.mean(np.abs(residuals))),
        "oof_r2": float(1.0 - np.sum(residuals**2) / np.sum((y - y.mean()) ** 2)),
        "cv_folds": len(folds),
        "cv_groups_disjoint": all(
            not (set(fold["train_groups"]) & set(fold["val_groups"])) for fold in folds
        ),
        "sigma_median_bps": float(np.median(sigma_base_train)),
        "market_level_median_bps": float(np.median(market_levels)),
        "market_level_p99_bps": regime_threshold,
        "market_level_max_bps": float(np.max(market_levels)),
        "regime_fallback": "comparables",
    }
    bundle = ModelBundle(
        structural=structural,
        gbm=gbm,
        meta=meta,
        sigma_model=sigma_model,
        quantile_low=quantile_low,
        quantile_high=quantile_high,
        ood=ood,
        config=config,
        as_of=market.as_of,
        seed=config.seed,
        comp_fill=comp_fill,
        global_comp_std=global_comp_std,
        residual_std_by_rating=residual_std_by_rating,
        feature_importance=feature_importance,
        cv_folds=folds,
        train_stats=train_stats,
        regime_threshold_bps=regime_threshold,
    )
    return bundle, train


def _new_gbm(config: AppConfig, quantile: float | None) -> SpreadGBM:
    return SpreadGBM(
        max_iter=config.model.quantile_max_iter if quantile is not None else config.model.gbm_max_iter,
        learning_rate=config.model.gbm_learning_rate,
        max_depth=config.model.gbm_max_depth,
        min_samples_leaf=config.model.gbm_min_samples_leaf,
        l2_regularization=config.model.gbm_l2,
        random_state=config.seed,
        quantile=quantile,
    )


def _sigma_base_from_arrays(
    X: pd.DataFrame,
    comp: np.ndarray,
    structural: np.ndarray,
    gbm: np.ndarray,
    residual_std_by_rating: np.ndarray,
    global_comp_std: float,
) -> np.ndarray:
    comp_std = X["comp_std_spread_bps"].to_numpy(dtype=float)
    comp_std = np.where(np.isnan(comp_std), global_comp_std, comp_std)
    n_eff = np.maximum(X["comp_n_eff"].to_numpy(dtype=float), 1.0)
    peer_term = comp_std / np.sqrt(n_eff)
    disagreement = np.std(np.column_stack([comp, structural, gbm]), axis=1)
    rating_index = np.clip(np.rint(X["rating_score"].to_numpy(dtype=float)), 0, 4).astype(int)
    bucket_term = residual_std_by_rating[rating_index]
    return np.asarray(
        np.clip(np.sqrt(peer_term**2 + disagreement**2 + bucket_term**2) + 5.0, 5.0, 2000.0),
        dtype=float,
    )


def save_bundle(bundle: ModelBundle, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)


class _PortableUnpickler(pickle.Unpickler):
    """Read artifacts written on a different OS path flavour.

    Older bundles may contain ``WindowsPath``/``PosixPath`` objects.  Mapping
    them to their pure-path counterparts keeps those artifacts readable on any
    host; newly saved bundles use the path-free ``ModelBundle.__getstate__``.
    """

    def find_class(self, module: str, name: str) -> Any:
        if module == "pathlib":
            if name == "WindowsPath":
                return PureWindowsPath
            if name == "PosixPath":
                return PurePosixPath
        return super().find_class(module, name)


def load_bundle(path: str | Path) -> ModelBundle:
    with Path(path).open("rb") as handle:
        bundle = _PortableUnpickler(handle).load()
    if not isinstance(bundle, ModelBundle):
        raise TypeError("artifact does not contain a ModelBundle")
    return bundle


__all__ = ["MODEL_VERSION", "ModelBundle", "load_bundle", "save_bundle", "train_model"]
