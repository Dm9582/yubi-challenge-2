"""Command-line interface for training, evaluation, batch pricing and serving.

The CLI is intentionally dependency-free (argparse) so the same entry point works
inside the slim container, on a laptop and in CI.  Every subcommand returns a
non-zero exit status on failure, which makes it safe to use from Make targets.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .config import REPO_ROOT, AppConfig, json_safe
from .data.loader import load_market, load_price_requests
from .model.engine import PricingEngine
from .model.ensemble import load_bundle, save_bundle
from .pipeline import evaluate_saved, run_pipeline, train_and_calibrate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yubi-pricing",
        description="Illiquid fixed-income valuation and uncertainty calibration.",
    )
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "sample.json"),
        help="path to the runtime JSON configuration",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run", help="train, calibrate, evaluate, benchmark and write the report")
    sub.add_parser("train", help="fit the ensemble and persist reports/model.pkl")
    sub.add_parser("evaluate", help="re-evaluate a saved model without refitting")

    predict = sub.add_parser("predict", help="price a CSV of ad-hoc instruments")
    predict.add_argument("--input", required=True, help="CSV with PriceRequest columns")
    predict.add_argument("--output", default=None, help="optional output CSV or JSON path")
    predict.add_argument(
        "--format",
        choices=("json", "csv"),
        default=None,
        help="output format (inferred from --output when omitted)",
    )

    serve = sub.add_parser("serve", help="start the FastAPI service")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)

    benchmark = sub.add_parser("benchmark", help="run scripts/benchmark.py")
    benchmark.add_argument("--repeats", type=int, default=2)

    generate = sub.add_parser("generate-data", help="regenerate the synthetic datasets")
    generate.add_argument("--regime", choices=("normal", "stress", "both"), default="both")
    generate.add_argument("--seed", type=int, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = AppConfig.load(args.config)
    if args.command == "run":
        return _run(config)
    if args.command == "train":
        return _train(config)
    if args.command == "evaluate":
        return _evaluate(config)
    if args.command == "predict":
        return _predict(config, args.input, args.output, args.format)
    if args.command == "serve":
        return _serve(config, args.config, args.host, args.port)
    if args.command == "benchmark":
        from scripts.benchmark import main as benchmark_main

        return int(
            benchmark_main(
                [
                    "--config",
                    str(args.config),
                    "--repeats",
                    str(args.repeats),
                ]
            )
        )
    if args.command == "generate-data":
        return _generate(config, args.regime, args.seed)
    return 2


def _run(config: AppConfig) -> int:
    metrics = run_pipeline(config)
    point = metrics["test"]["point"]
    interval = metrics["test"]["intervals"]["90"]
    adaptive = metrics["adaptive_conformal"]
    print("run complete")
    print(f"  test MAE          : {point['spread_mae_bps']:.2f} bps")
    print(f"  test R2           : {point['spread_r2']:.4f}")
    print(
        f"  90% coverage      : {interval['coverage']['coverage']:.1%} "
        f"(width {interval['mean_width_bps']:.0f} bps)"
    )
    print(
        f"  stress ACI 90%    : {adaptive['aci_coverage']['coverage']:.1%} "
        f"(static {adaptive['static_coverage']['coverage']:.1%})"
    )
    print(f"  wall clock        : {metrics['runtime_seconds']:.1f} s")
    print(f"  report            : {config.reports_dir / 'report.html'}")
    return 0


def _train(config: AppConfig) -> int:
    bundle, engine, _builder, metadata = train_and_calibrate(config)
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    save_bundle(bundle, config.reports_dir / "model.pkl")
    payload = {
        "model": metadata["model"],
        "point_calibration": metadata["point_calibration"],
        "train_seconds": metadata["train_seconds"],
        "n_calibration_instruments": metadata["n_calibration_instruments"],
    }
    print(json.dumps(json_safe(payload), indent=2, allow_nan=False))
    print(f"artifact: {config.reports_dir / 'model.pkl'}")
    return 0


def _evaluate(config: AppConfig) -> int:
    metrics = evaluate_saved(config)
    print(json.dumps(json_safe(metrics["test"]["point"]), indent=2, allow_nan=False))
    print(f"report: {config.reports_dir / 'report.html'}")
    return 0


def _predict(
    config: AppConfig,
    input_path: str,
    output_path: str | None,
    fmt: str | None,
) -> int:
    bundle = load_bundle(config.reports_dir / "model.pkl")
    market = load_market(
        config.data_dir,
        _as_date(config.as_of),
        config.lookback_days,
    )
    engine = PricingEngine(bundle, market)
    requests = load_price_requests(input_path)
    responses = engine.predict_requests(requests)
    chosen = fmt or _infer_format(output_path)
    if chosen == "csv":
        frame = responses_to_frame(responses)
        if output_path:
            frame.to_csv(output_path, index=False, float_format="%.8f", lineterminator="\n")
            print(f"wrote {len(frame)} rows to {output_path}")
        else:
            print(frame.to_csv(index=False, float_format="%.8f", lineterminator="\n"))
        return 0
    payload = [json_safe(response.model_dump(mode="json")) for response in responses]
    text = json.dumps(payload, indent=2, allow_nan=False)
    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")
        print(f"wrote {len(payload)} predictions to {output_path}")
    else:
        print(text)
    return 0


def _serve(
    config: AppConfig,
    config_path: str,
    host: str | None,
    port: int | None,
) -> int:
    import os

    import uvicorn

    os.environ["YUBI_CONFIG"] = str(Path(config_path).resolve())
    uvicorn.run(
        "src.api.app:app",
        host=host or config.api_host,
        port=port or config.api_port,
        log_level="info",
    )
    return 0


def _generate(config: AppConfig, regime: str, seed: int | None) -> int:
    from .data.generator import GeneratorConfig, generate_dataset

    regimes = ("normal", "stress") if regime == "both" else (regime,)
    for name in regimes:
        if name == "stress":
            target = GeneratorConfig(
                seed=seed if seed is not None else 4242,
                n_issuers=200,
                regime="stress",
                spread_multiplier=3.0,
                liquidity_multiplier=0.3,
                noise_multiplier=1.5,
                output_dir=str(config.stress_dir),
            )
        else:
            target = GeneratorConfig(
                seed=seed if seed is not None else config.seed,
                regime="normal",
                output_dir=str(config.data_dir),
            )
        manifest = generate_dataset(target)
        print(
            f"{name}: {manifest['n_issuers']} issuers, "
            f"{manifest['n_instruments']} instruments, {manifest['n_trades']} trades "
            f"-> {target.output_dir}"
        )
    return 0


def responses_to_frame(responses: Sequence[Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for response in responses:
        row: dict[str, Any] = {
            "instrument_id": response.instrument_id,
            "as_of": response.as_of,
            "spread_bps": response.point.spread_bps,
            "yield_pct": response.point.yield_pct,
            "clean_price": response.point.clean_price,
            "dirty_price": response.point.dirty_price,
            "accrued_interest": response.point.accrued_interest,
            "sigma_bps": response.sigma_bps,
            "confidence": response.confidence,
            "abstain": response.abstain,
            "ood_score": response.ood_score,
            "model_version": response.model_version,
        }
        for key, interval in response.intervals.items():
            row[f"spread_bps_{key}_low"], row[f"spread_bps_{key}_high"] = interval.spread_bps
            row[f"dirty_price_{key}_low"], row[f"dirty_price_{key}_high"] = interval.dirty_price
        rows.append(row)
    return pd.DataFrame(rows)


def _infer_format(output_path: str | None) -> str:
    if output_path and Path(output_path).suffix.lower() in {".json", ".jsonl"}:
        return "json"
    return "csv"


def _as_date(value: str) -> Any:
    from datetime import date

    return date.fromisoformat(value)


if __name__ == "__main__":
    sys.exit(main())
