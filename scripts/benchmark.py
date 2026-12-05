"""Reproducible performance benchmark for the valuation pipeline.

Every number written to ``reports/benchmark.json`` is measured on the host that
runs this script.  No estimates or vendor claims are embedded in the file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn

from src.config import REPO_ROOT, AppConfig, json_safe, set_global_seed
from src.data.loader import MarketData, load_market
from src.model.engine import PricingEngine
from src.model.ensemble import load_bundle
from src.pipeline import run_pipeline
from src.schemas import PriceRequest


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "mean_ms": float(statistics.fmean(values)),
        "p50_ms": _percentile(values, 50),
        "p95_ms": _percentile(values, 95),
        "min_ms": float(min(values)),
        "max_ms": float(max(values)),
    }


def _memory_mb() -> dict[str, float | None]:
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    return {
        "rss_mb": float(info.rss / (1024 * 1024)),
        "peak_wset_mb": float(peak / (1024 * 1024)) if peak is not None else None,
    }


def _environment() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        },
    }


def _requests_for_split(
    config: AppConfig, market: MarketData, split: str = "test"
) -> list[PriceRequest]:
    splits = pd.read_csv(config.data_dir / "splits.csv")
    allowed = set(splits.loc[splits["split"] == split, "issuer_id"])
    issuers = market.issuers.set_index("issuer_id").to_dict("index")
    requests: list[PriceRequest] = []
    for row in market.instruments.itertuples(index=False):
        if str(row.issuer_id) not in allowed:
            continue
        issuer = issuers[str(row.issuer_id)]
        requests.append(
            PriceRequest.model_validate(
                {
                    "instrument_id": str(row.instrument_id),
                    "issuer_id": str(row.issuer_id),
                    "rating": str(issuer["rating"]),
                    "sector": str(issuer["sector"]),
                    "total_assets_cr": float(issuer["total_assets_cr"]),
                    "coupon_rate": float(row.coupon_rate),
                    "coupon_frequency": int(row.coupon_frequency),
                    "issue_date": row.issue_date,
                    "maturity_date": row.maturity_date,
                    "seniority": str(row.seniority),
                    "callable": bool(row.callable),
                    "putable": bool(row.putable),
                    "day_count": str(row.day_count),
                    "currency": str(row.currency),
                    "as_of": date.fromisoformat(config.as_of),
                }
            )
        )
    return requests


def _prediction_hash(engine: PricingEngine, requests: list[PriceRequest]) -> str:
    responses = engine.predict_requests(requests)
    payload = json.dumps(
        [response.model_dump(mode="json") for response in responses],
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _api_latency(config: AppConfig, requests: list[PriceRequest], repeats: int) -> dict[str, Any]:
    try:
        from fastapi.testclient import TestClient

        from src.api.app import create_app
    except Exception as exc:  # pragma: no cover - optional dependency path
        return {"error": f"api benchmark unavailable: {exc}"}

    timings: list[float] = []
    with TestClient(create_app(config)) as client:
        for request in requests[:2]:
            client.post("/predict", json=request.model_dump(mode="json"))
        for index in range(repeats):
            request = requests[index % len(requests)]
            started = time.perf_counter()
            response = client.post("/predict", json=request.model_dump(mode="json"))
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if response.status_code != 200:
                return {"error": f"api returned {response.status_code}: {response.text[:200]}"}
            timings.append(elapsed_ms)
    return _summary(timings)


def _measure_inference(
    config: AppConfig, repeats: int, api_repeats: int
) -> tuple[dict[str, Any], dict[str, Any], list[PriceRequest]]:
    bundle = load_bundle(config.reports_dir / "model.pkl")
    market = load_market(
        config.data_dir, date.fromisoformat(config.as_of), config.lookback_days
    )
    engine = PricingEngine(bundle, market)
    requests = _requests_for_split(config, market)
    if not requests:
        raise RuntimeError("no test requests available for the inference benchmark")

    # Warm caches (feature builder, NumPy/BLAS kernels) before measuring.
    for request in requests[:3]:
        engine.predict_requests([request])

    single_ms: list[float] = []
    for index in range(min(40, len(requests) * 2)):
        request = requests[index % len(requests)]
        started = time.perf_counter()
        engine.predict_requests([request])
        single_ms.append((time.perf_counter() - started) * 1000.0)

    batch_ms: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        engine.predict_requests(requests)
        batch_ms.append((time.perf_counter() - started) * 1000.0)
    batch_median = float(statistics.median(batch_ms))
    throughput = len(requests) / (batch_median / 1000.0)

    first_hash = _prediction_hash(engine, requests)
    second_hash = _prediction_hash(engine, requests)
    api = _api_latency(config, requests, api_repeats)

    result = {
        "warm_single_request": _summary(single_ms),
        "batch": {
            "n_requests": len(requests),
            "repeats": repeats,
            "median_ms": batch_median,
            "p50_ms": _percentile(batch_ms, 50),
            "p95_ms": _percentile(batch_ms, 95),
            "requests_per_second": throughput,
            "ms_per_request": batch_median / len(requests),
        },
        "api_single_request": api,
        "deterministic_output_hash": first_hash,
        "repeat_hash_matches": first_hash == second_hash,
        "memory": _memory_mb(),
    }
    portable = {
        "batch": result["batch"],
        "warm_single_request": result["warm_single_request"],
        "api_single_request": api,
        "repeat_hash_matches": result["repeat_hash_matches"],
        "deterministic_output_hash": first_hash,
        "memory": result["memory"],
    }
    return result, portable, requests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "sample.json"))
    parser.add_argument("--output", default=None, help="defaults to <reports>/benchmark.json")
    parser.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="cold end-to-end pipeline runs (default: 2)",
    )
    parser.add_argument(
        "--inference-repeats",
        type=int,
        default=5,
        help="batch inference repeats (default: 5)",
    )
    parser.add_argument("--api-repeats", type=int, default=20)
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="benchmark inference only using an existing reports/model.pkl",
    )
    args = parser.parse_args(argv)

    config = AppConfig.load(Path(args.config))
    set_global_seed(config.seed)
    output = Path(args.output) if args.output else config.reports_dir / "benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    pipeline_runs: list[dict[str, Any]] = []
    if not args.skip_pipeline:
        for _ in range(max(args.repeats, 1)):
            run_started = time.perf_counter()
            metrics = run_pipeline(config)
            wall = time.perf_counter() - run_started
            pipeline_runs.append(
                {
                    "wall_seconds": wall,
                    "runtime_seconds": float(metrics.get("runtime_seconds", wall)),
                    "stages": metrics.get("stages", {}),
                    "train": metrics.get("train", {}),
                }
            )
    else:
        if not (config.reports_dir / "model.pkl").exists():
            raise SystemExit(
                f"no model artifact at {config.reports_dir / 'model.pkl'}; "
                "run without --skip-pipeline first"
            )

    inference, portable, _ = _measure_inference(
        config, max(args.inference_repeats, 1), max(args.api_repeats, 1)
    )
    wall_seconds = time.perf_counter() - started

    stages = [run["stages"] for run in pipeline_runs if run["stages"]]
    stage_medians = {
        key: float(statistics.median([stage[key] for stage in stages]))
        for key in (stages[0] if stages else {})
    }
    payload = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "kind": "measured",
        "environment": _environment(),
        "config": {
            "seed": config.seed,
            "as_of": config.as_of,
            "data_dir": str(config.data_dir),
            "reports_dir": str(config.reports_dir),
            "pipeline_repeats": 0 if args.skip_pipeline else max(args.repeats, 1),
            "inference_repeats": max(args.inference_repeats, 1),
            "api_repeats": max(args.api_repeats, 1),
        },
        "pipeline": {
            "runs": pipeline_runs,
            "median_wall_seconds": (
                float(statistics.median([run["wall_seconds"] for run in pipeline_runs]))
                if pipeline_runs
                else None
            ),
            "median_stage_seconds": stage_medians,
        },
        "inference": inference,
        "benchmark_wall_seconds": wall_seconds,
        "notes": [
            "All timings are wall-clock measurements on the host above; none are estimates.",
            "The cold pipeline includes synthetic-data loading, training, calibration, evaluation, artifact writing and HTML rendering.",
            "Single-request latency is the in-process PricingEngine path; API latency adds FastAPI/JSON overhead.",
            "Batch throughput uses the complete held-out test split; see inference.batch.n_requests.",
            "Docker build/run overhead is excluded and must be measured separately on a Docker-capable host.",
        ],
    }
    output.write_text(
        json.dumps(json_safe(payload), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(json_safe(portable), indent=2))
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
