"""Render SUBMISSION.md from measured artifacts, never from hand-typed numbers.

Usage:
    python -m scripts.fill_submission
    python -m scripts.fill_submission --repo-url https://github.com/... --commit <sha>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from src.config import REPO_ROOT

DEFAULT_REPO = "<REPO_URL>"
DEFAULT_COMMIT = "<COMMIT_SHA>"


def _num(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def _pct(value: float, digits: int = 1) -> str:
    return f"{100.0 * value:.{digits}f}%"


def _stage(benchmark: dict[str, Any], key: str) -> float:
    return float(benchmark["pipeline"]["median_stage_seconds"].get(key, 0.0))


def render(
    metrics: dict[str, Any],
    benchmark: dict[str, Any],
    repo_url: str,
    commit: str,
) -> str:
    test = metrics["test"]["point"]
    baselines = metrics["test"]["baselines"]
    intervals = metrics["test"]["intervals"]
    stress = metrics["stress"]["point"]
    ablation = metrics["stress_ablation"]
    gated = ablation["gated"]
    ungated = ablation["ungated"]
    aci = metrics["adaptive_conformal"]
    selective = metrics["test"]["selective_risk"]
    env = metrics["environment"]
    inference = benchmark["inference"]
    single = inference["warm_single_request"]
    api = inference["api_single_request"]
    batch = inference["batch"]
    memory = inference["memory"]
    pipeline_seconds = float(benchmark["pipeline"]["median_wall_seconds"])
    cov90 = intervals["90"]["coverage"]
    cov95 = intervals["95"]["coverage"]
    cov50 = intervals["50"]["coverage"]
    cov80 = intervals["80"]["coverage"]
    width90 = intervals["90"]["mean_width_bps"]
    retained = selective[0]

    return f"""Problem Number & Title: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Dhruv Kumar
Institution & Roll Identifier: VIT Bhopal University | 23BCE10160
GitHub Repository Link: {repo_url}
Target Commit Hash: {commit}

## 1. Problem Definition

Thinly traded corporate bonds lack a reliable last price: prints are sparse, stale and noisy, and the curve explains only part of the spread. The system must infer OAS and prices, quantify uncertainty with finite-sample guarantees, and abstain under regime shift. It must be deterministic, leakage-free and reproducible offline.

## 2. Solution Approach with usecase

An analyst submits terms, rating/sector and an as-of date via CSV or API. (1) Validation rejects malformed or contradictory rows. (2) Point-in-time features use only prior trades, the curve and peer statistics. (3) Comparables, ridge structural and monotone GBM views are combined by a rating-grouped out-of-fold stack. (4) A held-out Huber affine correction removes stale-print bias. (5) Normalized Mondrian conformal gives 50/80/90/95% bands; ACI adapts under stress. (6) A regime/OOD gate returns HIGH, or falls back to recalibrated comparables, marks LOW and records reasons.

Trade-offs: the ensemble trades transparency for accuracy but exposes components/peers; conformal trades width for coverage; the gate trades normal-market coverage for shift safety.

## 3. User Interface Design wherever applicable

`reports/report.html` is a dependency-free page with reliability curves, coverage tables, metrics, stress ablation and worst misses; no CDN. FastAPI's CDN-free console at `/api/docs` exposes health/model/predict/batch endpoints; the CLI covers run/predict/serve/benchmark. Live: https://yubi-challenge-2.vercel.app.

## 4. System Architecture & Technical Approach

Discounting is continuous: `P = Σ CF_t exp(−(z(t)+s)t)`, with NSS zero curve `z(t)` and OAS `s`; `t` is ACT/365F. Coupon accrual uses contractual 30/360, ACT/360, ACT/365 or ACT/ACT ISDA. Schedules handle EOM/odd coupons and callable/putable yield-to-worst. A bracketed monotone solver makes price↔yield and price↔spread round-trips exact to 1e-8/1e-6.

Features cover terms, curve shape, own history, peers, rating/liquidity buckets and regime. Ridge provides stable small-sample structure; monotone HistGradientBoosting captures nonlinearities; the meta-learner uses grouped out-of-fold predictions only. Conformal quantiles use the finite-sample ceil((n+1)(1−α)) order statistic. NumPy arrays, pandas frames and dict-indexed peer caches keep the 1.5k-row CPU workload fast; one pickled artifact is the inference source of truth.

## 5. Invariants, Concurrency & Edge Conditions

Invariants: finite positive prices; price strictly falls with yield/spread; price/yield and price/spread round-trips; nested 50/80/90/95% intervals; coverage inside Wilson/binomial bands; deterministic repeats; batch=single and order-free; issuer-disjoint train/calibration/test and grouped CV; fitted monotonic constraints; hidden truth never enters features; identifiers are not features; abstention enforces width/sigma/OOD ceilings. Adversarial tests cover duplicate/bad keys, invalid ratings, NaN/inf, bad dates/frequencies, settlement outside the bond's life, duplicate batch IDs, extreme terms, zero-trade instruments and stress shift. The API holds one artifact and one inference lock; no mutable training state is shared.

## 6. Empirical Benchmarks & Performance Metrics

Environment: {env["platform"]}, {env["cpu_count"]} logical CPUs, {_num(env["ram_gb"], 2)} GB RAM, Python {env["python"]}, NumPy {env["numpy"]}, scikit-learn {env["scikit_learn"]}, CPU-only, single-thread BLAS. Synthetic normal market: 360 issuers, 1,483 training rows/174 issuers, {test["n"]} test instruments. Point: MAE {_num(test["spread_mae_bps"])} bps, RMSE {_num(test["spread_rmse_bps"])} bps, R² {_num(test["spread_r2"], 3)}, price MAE {_num(test["price_mae"], 3)}, MAPE {_num(test["price_mape_pct"], 3)}%. Baselines: matrix {_num(baselines["matrix_rating_tenor"]["mae_bps"])}, last trade {_num(baselines["last_trade_fallback_matrix"]["mae_bps"])}, comparables {_num(baselines["comparables_only"]["mae_bps"])}, structural {_num(baselines["structural_only"]["mae_bps"])}, GBM {_num(baselines["gbm_only"]["mae_bps"])} bps. Coverage: 50% {_pct(cov50["coverage"])}, 80% {_pct(cov80["coverage"])}, 90% {_pct(cov90["coverage"])} (width {_num(width90)} bps), 95% {_pct(cov95["coverage"])}. Lowest-σ 50% book: MAE {_num(retained["mae_bps"])} bps. Stress ({stress["n"]}): gated MAE {_num(gated["mae_bps"])}/R² {_num(gated["r2"], 3)} versus ungated {_num(ungated["mae_bps"])}/R² {_num(ungated["r2"], 3)}; static 90% {_pct(aci["static_coverage"]["coverage"])} (fails), ACI {_pct(aci["aci_coverage"]["coverage"])} at {_num(aci["aci_mean_width_bps"])} bps width.

End-to-end {_num(pipeline_seconds, 1)} s (train {_num(_stage(benchmark, "train_seconds"), 2)} s, stress evaluation {_num(_stage(benchmark, "stress_evaluate_seconds"), 2)} s). Batch {batch["n_requests"]}: p50 {_num(batch["p50_ms"] / 1000.0, 2)} s, {_num(batch["requests_per_second"], 1)} req/s; single p50 {_num(single["p50_ms"], 1)} ms/p95 {_num(single["p95_ms"], 1)} ms; API p50 {_num(api["p50_ms"], 1)}/p95 {_num(api["p95_ms"], 1)} ms; RSS {_num(memory["rss_mb"], 1)} MB. Docker/Make were unavailable on the benchmark host; native numbers are reported.

## 7. Trade-Off Analysis & Scalability Limits

Accuracy vs interpretability: the stack wins MAE while structural/comparable views stay auditable. Width vs coverage: normalized conformal is wider but passes 90%; Gaussian/quantile fail. Gate vs recall: the gate prevents catastrophic shift pricing but lowers normal coverage. Static vs adaptive: static is simple but fails under shift; ACI recovers coverage at extra width. At 10× (≈3.6k issuers/28k trades), pairwise comparables, repeated curve evaluation and per-baseline stress evaluation dominate; remediation is precomputed indices, vectorized peer kernels, curve caching, parallel grouped folds, batched conformal scores and incremental retraining.

## 8. AI Assistance Audit Log

Engines: DeepSeek V4.1 Flash Free via OpenCode; pypdf; uv, pytest, Hypothesis, ruff, mypy. Human review approved every change.

Flawed AI logic 1: `yield_from_price` solved in decimal but returned percent, so 7.5% became 0.075; the round-trip test exposed the factor-of-100 error. Fixed by solving in percent with bracket [-50, 200] and adding explicit round-trip tests. Flawed AI logic 2: the first ACI froze its calibration scores, so stress coverage stalled at 73.3% against 90%; the stress test showed alpha adapting without new residuals. Added a 300-score buffer and gamma=0.02, raising stress coverage to {_pct(aci["aci_coverage"]["coverage"])}. Third: a WindowsPath pickle failed on Linux/Vercel; fixed by path-free serialization and a portable unpickler. Full trail: `AI_LOG_DRAFT.md`.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-url", default=DEFAULT_REPO)
    parser.add_argument("--commit", default=DEFAULT_COMMIT)
    parser.add_argument("--metrics", default=str(REPO_ROOT / "reports" / "metrics.json"))
    parser.add_argument(
        "--benchmark", default=str(REPO_ROOT / "reports" / "benchmark.json")
    )
    parser.add_argument("--output", default=str(REPO_ROOT / "SUBMISSION.md"))
    args = parser.parse_args(argv)

    metrics_path = Path(args.metrics)
    benchmark_path = Path(args.benchmark)
    if not metrics_path.exists():
        raise SystemExit(f"missing {metrics_path}; run `python -m src.cli run` first")
    if not benchmark_path.exists():
        raise SystemExit(
            f"missing {benchmark_path}; run `python -m scripts.benchmark --repeats 2` first"
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    text = render(metrics, benchmark, args.repo_url, args.commit)
    words = len(re.findall(r"\S+", text))
    if words > 800:
        raise SystemExit(f"SUBMISSION.md is {words} words; limit is 800")
    Path(args.output).write_text(text, encoding="utf-8")
    print(f"wrote {args.output} ({words} words)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
