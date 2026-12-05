"""Invariant 6: no leakage, issuer-disjoint splits and grouped cross-validation."""

from __future__ import annotations

import json
import shutil
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.config import AppConfig
from src.data.loader import assert_no_truth_columns, load_market
from src.model.features import FEATURE_NAMES, FeatureBuilder


def _split_sets(config: AppConfig) -> dict[str, set[str]]:
    splits = pd.read_csv(config.data_dir / "splits.csv")
    return {
        name: set(group["issuer_id"])
        for name, group in splits.groupby("split")
    }


def test_train_calibration_and_test_issuers_are_disjoint(base_config: AppConfig) -> None:
    groups = _split_sets(base_config)
    assert groups["train"] & groups["calib"] == set()
    assert groups["train"] & groups["test"] == set()
    assert groups["calib"] & groups["test"] == set()
    assert len(groups["train"]) and len(groups["calib"]) and len(groups["test"])


def test_stress_market_is_a_separate_generated_dataset(base_config: AppConfig) -> None:
    normal_manifest = json.loads(
        (base_config.data_dir / "manifest.json").read_text(encoding="utf-8")
    )
    stress_manifest = json.loads(
        (base_config.stress_dir / "manifest.json").read_text(encoding="utf-8")
    )
    stress = pd.read_csv(base_config.stress_dir / "splits.csv")
    assert set(stress["split"]) == {"stress"}
    assert stress_manifest["config"]["regime"] == "stress"
    assert stress_manifest["config"]["seed"] != normal_manifest["config"]["seed"]
    assert stress_manifest["counts"]["issuers"] == len(stress)
    assert set(stress["issuer_id"]) == set(
        pd.read_csv(base_config.stress_dir / "issuers.csv")["issuer_id"]
    )


def test_feature_names_exclude_hidden_truth() -> None:
    assert_no_truth_columns(FEATURE_NAMES)
    for column in FEATURE_NAMES:
        assert not column.startswith(("true_", "hidden_", "latent_"))
    with pytest.raises(ValueError):
        assert_no_truth_columns(["rating_score", "true_spread_bps"])
    with pytest.raises(ValueError):
        assert_no_truth_columns(["latent_spread_bps"])


def test_loader_drops_generator_only_latent_columns(system) -> None:
    assert "idio_bps" not in system.market.instruments.columns
    assert "issuer_effect_bps" not in system.market.issuers.columns
    assert not any(column.startswith(("true_", "latent_")) for column in system.market.trades.columns)


def test_training_features_use_only_strictly_prior_trades(system) -> None:
    X = system.train_frame.X
    meta = system.train_frame.meta
    trades = system.market.trades
    for i in (0, 17, len(meta) // 2, len(meta) - 1):
        instrument_id = str(meta.loc[i, "instrument_id"])
        query_date = pd.Timestamp(meta.loc[i, "query_date"]).date()
        own = trades[trades["instrument_id"] == instrument_id]
        expected = int((own["trade_date"] < query_date).sum())
        observed = int(round(float(X.loc[i, "own_n_trades"])))
        assert observed == expected
        assert observed < len(own), "the current trade must be excluded from its own features"


def test_grouped_cv_folds_are_disjoint(system) -> None:
    folds = system.bundle.cv_folds
    assert len(folds) == system.bundle.config.model.n_splits
    assert system.bundle.train_stats["cv_groups_disjoint"] is True
    for fold in folds:
        train_groups = set(fold["train_groups"])
        val_groups = set(fold["val_groups"])
        assert train_groups & val_groups == set()
        assert train_groups and val_groups


def test_training_does_not_require_hidden_truth(
    system, base_config: AppConfig, tmp_path
) -> None:
    copied = tmp_path / "sample_without_truth"
    shutil.copytree(
        base_config.data_dir,
        copied,
        ignore=shutil.ignore_patterns("hidden"),
    )
    market = load_market(
        copied,
        date.fromisoformat(base_config.as_of),
        base_config.lookback_days,
    )
    frame = FeatureBuilder(market, base_config).build_training_frame("train")
    pd.testing.assert_frame_equal(frame.X, system.train_frame.X)
    np.testing.assert_allclose(frame.y, system.train_frame.y)
    assert not (copied / "hidden" / "truth.csv").exists()
