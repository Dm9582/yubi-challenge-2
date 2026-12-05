"""Shared fixtures for the invariant and integration test suite."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Any

import pandas as pd
import pytest

from src.config import REPO_ROOT, AppConfig
from src.data.loader import MarketData, load_market, load_truth
from src.model.engine import PricingEngine
from src.model.ensemble import ModelBundle, load_bundle
from src.model.features import FeatureBuilder, FeatureFrame
from src.pipeline import run_pipeline


@dataclass
class System:
    """One fully trained and calibrated system, shared by the test session."""

    config: AppConfig
    metrics: dict[str, Any]
    bundle: ModelBundle
    market: MarketData
    engine: PricingEngine
    train_frame: FeatureFrame
    test_predictions: pd.DataFrame
    stress_predictions: pd.DataFrame


@pytest.fixture(scope="session")
def base_config() -> AppConfig:
    return AppConfig.load(REPO_ROOT / "configs" / "sample.json")


@pytest.fixture(scope="session")
def system(tmp_path_factory: pytest.TempPathFactory, base_config: AppConfig) -> System:
    reports = tmp_path_factory.mktemp("reports")
    config = replace(base_config, reports_dir=reports)
    metrics = run_pipeline(config)
    bundle = load_bundle(reports / "model.pkl")
    market = load_market(
        config.data_dir,
        date.fromisoformat(config.as_of),
        config.lookback_days,
    )
    engine = PricingEngine(bundle, market)
    engine.calibrate(load_truth(config.data_dir))
    stress_market = load_market(
        config.stress_dir,
        date.fromisoformat(config.as_of),
        config.lookback_days,
    )
    stress_engine = PricingEngine(bundle, stress_market)
    train_frame = FeatureBuilder(market, config).build_training_frame("train")
    return System(
        config=config,
        metrics=metrics,
        bundle=bundle,
        market=market,
        engine=engine,
        train_frame=train_frame,
        test_predictions=engine.predict_split("test"),
        stress_predictions=stress_engine.predict_split("stress"),
    )


@pytest.fixture(scope="session")
def market(system: System) -> MarketData:
    return system.market
