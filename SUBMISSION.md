Problem Number & Title: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Dhruv Kumar
Institution & Roll Identifier: VIT Bhopal University | 23BCE10160
GitHub Repository Link: https://github.com/Dm9582/yubi-challenge-2
Target Commit Hash: fa20cf6c396a2a00c8f0cc2743546e93e903f5c0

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

Environment: Windows-10-10.0.26300-SP0, 12 logical CPUs, 15.68 GB RAM, Python 3.11.15, NumPy 2.1.3, scikit-learn 1.5.2, CPU-only, single-thread BLAS. Synthetic normal market: 360 issuers, 1,483 training rows/174 issuers, 179 test instruments. Point: MAE 20.83 bps, RMSE 34.93 bps, R² 0.874, price MAE 0.634, MAPE 0.667%. Baselines: matrix 38.88, last trade 25.27, comparables 39.15, structural 27.25, GBM 21.26 bps. Coverage: 50% 57.5%, 80% 86.6%, 90% 91.1% (width 111.48 bps), 95% 95.5%. Lowest-σ 50% book: MAE 12.69 bps. Stress (439): gated MAE 99.36/R² 0.775 versus ungated 197.76/R² 0.046; static 90% 70.6% (fails), ACI 88.8% at 485.40 bps width.

End-to-end 30.7 s (train 7.04 s, stress evaluation 17.18 s). Batch 179: p50 3.75 s, 47.8 req/s; single p50 35.6 ms/p95 61.4 ms; API p50 42.8/p95 97.0 ms; RSS 187.1 MB. Docker/Make were unavailable on the benchmark host; native numbers are reported.

## 7. Trade-Off Analysis & Scalability Limits

Accuracy vs interpretability: the stack wins MAE while structural/comparable views stay auditable. Width vs coverage: normalized conformal is wider but passes 90%; Gaussian/quantile fail. Gate vs recall: the gate prevents catastrophic shift pricing but lowers normal coverage. Static vs adaptive: static is simple but fails under shift; ACI recovers coverage at extra width. At 10× (≈3.6k issuers/28k trades), pairwise comparables, repeated curve evaluation and per-baseline stress evaluation dominate; remediation is precomputed indices, vectorized peer kernels, curve caching, parallel grouped folds, batched conformal scores and incremental retraining.

## 8. AI Assistance Audit Log

Engines: DeepSeek V4.1 Flash Free via OpenCode; pypdf; uv, pytest, Hypothesis, ruff, mypy. Human review approved every change.

Flawed AI logic 1: `yield_from_price` solved in decimal but returned percent, so 7.5% became 0.075; the round-trip test exposed the factor-of-100 error. Fixed by solving in percent with bracket [-50, 200] and adding explicit round-trip tests. Flawed AI logic 2: the first ACI froze its calibration scores, so stress coverage stalled at 73.3% against 90%; the stress test showed alpha adapting without new residuals. Added a 300-score buffer and gamma=0.02, raising stress coverage to 88.8%. Third: a WindowsPath pickle failed on Linux/Vercel; fixed by path-free serialization and a portable unpickler. Full trail: `AI_LOG_DRAFT.md`.
