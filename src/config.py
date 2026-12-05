"""Global configuration, domain constants and deterministic-seed helpers.

The project deliberately keeps configuration in a small JSON file rather than a
framework.  That makes the runtime contract explicit and allows the same
artifact to be launched from the CLI, the API and the Docker image without any
hidden environment magic.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# Rating order is the canonical monotone axis used by the model constraints.
RATING_ORDER: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB")
RATING_SCORE: dict[str, int] = {rating: i for i, rating in enumerate(RATING_ORDER)}
RATING_BUCKET: dict[str, str] = {
    "AAA": "AAA_AA",
    "AA": "AAA_AA",
    "A": "A",
    "BBB": "BBB",
    "BB": "BB",
}
RATING_BUCKETS: tuple[str, ...] = ("AAA_AA", "A", "BBB", "BB")

SECTOR_NAMES: tuple[str, ...] = (
    "Technology",
    "Healthcare",
    "Financials",
    "Industrials",
    "Energy",
    "Consumer",
    "Utilities",
    "Telecom",
)

SENIORITY_RANK: dict[str, int] = {
    "SENIOR_SECURED": 0,
    "SENIOR_UNSECURED": 1,
    "SUBORDINATED": 2,
}
SENIORITIES: tuple[str, ...] = tuple(SENIORITY_RANK)

DAY_COUNT_CODES: dict[str, int] = {
    "30/360": 0,
    "ACT/360": 1,
    "ACT/365": 2,
    "ACT/ACT": 3,
}
DAY_COUNTS: tuple[str, ...] = tuple(DAY_COUNT_CODES)

LIQUIDITY_BUCKETS: tuple[str, ...] = ("ILLIQUID", "LIQUID")

DEFAULT_LEVELS: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95)
EPS = 1e-12


def set_global_seed(seed: int) -> None:
    """Seed every random source used by the project.

    Thread counts are also forced to one.  BLAS reductions can otherwise change
    the last bits of a dot product, which breaks the bit-identical determinism
    contract.  The environment variables are set here for callers that import
    ``src`` before NumPy performs its first reduction.
    """

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    random.seed(seed)
    np.random.seed(seed)


@dataclass(frozen=True)
class ModelConfig:
    n_splits: int = 5
    gbm_max_iter: int = 300
    gbm_learning_rate: float = 0.05
    gbm_max_depth: int = 6
    gbm_min_samples_leaf: int = 20
    gbm_l2: float = 1.0
    meta_alpha: float = 1.0
    structural_alpha: float = 1.0
    sigma_max_iter: int = 120
    quantile_max_iter: int = 180
    min_spread_bps: float = -150.0
    max_spread_bps: float = 5000.0
    comparable_max_age_days: int = 365
    comparable_top_k: int = 40
    comparable_staleness_halflife_days: float = 120.0


@dataclass(frozen=True)
class CalibrationConfig:
    levels: tuple[float, ...] = DEFAULT_LEVELS
    min_group_size: int = 20
    aci_gamma: float = 0.02
    aci_alpha_min: float = 0.01
    aci_alpha_max: float = 0.40


@dataclass(frozen=True)
class AbstentionConfig:
    max_interval_width_bps: float = 900.0
    ood_threshold: float = 4.0
    max_sigma_bps: float = 450.0


@dataclass(frozen=True)
class AppConfig:
    seed: int = 42
    as_of: str = "2025-01-15"
    lookback_days: int = 365
    data_dir: Path = field(default_factory=lambda: REPO_ROOT / "data" / "sample")
    stress_dir: Path = field(default_factory=lambda: REPO_ROOT / "data" / "stress")
    reports_dir: Path = field(default_factory=lambda: REPO_ROOT / "reports")
    model: ModelConfig = field(default_factory=ModelConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    abstention: AbstentionConfig = field(default_factory=AbstentionConfig)
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @staticmethod
    def load(path: str | Path) -> AppConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        base = REPO_ROOT
        data_dir = _resolve(base, raw.get("data_dir", "data/sample"))
        stress_dir = _resolve(base, raw.get("stress_dir", "data/stress"))
        reports_dir = _resolve(base, raw.get("reports_dir", "reports"))
        model_raw = raw.get("model", {})
        cal_raw = raw.get("calibration", {})
        abs_raw = raw.get("abstention", {})
        return AppConfig(
            seed=int(raw.get("seed", 42)),
            as_of=str(raw.get("as_of", "2025-01-15")),
            lookback_days=int(raw.get("lookback_days", 365)),
            data_dir=data_dir,
            stress_dir=stress_dir,
            reports_dir=reports_dir,
            model=ModelConfig(**model_raw),
            calibration=CalibrationConfig(**cal_raw),
            abstention=AbstentionConfig(**abs_raw),
            api_host=str(raw.get("api_host", "0.0.0.0")),
            api_port=int(raw.get("api_port", 8000)),
        )


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def json_safe(value: Any) -> Any:
    """Recursively convert NumPy/pandas scalars and non-finite floats to JSON-safe values."""

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating | float):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value
