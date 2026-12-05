# Yubi Engineering Campus Challenge — Problem 2

**Illiquid Asset Valuation & Uncertainty Calibration**

A deterministic, offline valuation system for thinly traded Indian corporate
bonds. It produces an option-adjusted spread (OAS), a clean/dirty price, a
yield, calibrated prediction intervals, an abstention decision, and an
explanation for every request.

Candidate: **Dhruv Kumar** · VIT Bhopal University · 23BCE10160

## Live deployment

| Surface | URL |
|---|---|
| Self-contained report | [yubi-challenge-2.vercel.app](https://yubi-challenge-2.vercel.app) |
| API console (CDN-free) | [yubi-challenge-2.vercel.app/api/docs](https://yubi-challenge-2.vercel.app/api/docs) |
| API health | [yubi-challenge-2.vercel.app/api/health](https://yubi-challenge-2.vercel.app/api/health) |

Vercel serves the report at `/` and the FastAPI inference engine at `/api/*`
(Python 3.12 function, pinned `requirements.txt`, bundled model and sample
market). The API console uses only inline CSS/JS, so it renders without any
external CDN; `/docs` and `/health` are short aliases for the same pages.
Deployment details, bundle reasoning and curl examples are in
[`DEPLOYMENT.md`](DEPLOYMENT.md).

## One-command run

```bash
make run
```

This trains the ensemble on the bundled sample market, calibrates conformal
intervals, evaluates normal and stressed markets, and writes all artifacts to
`reports/`. On the reference laptop it completes in about **31 seconds** (the
challenge ceiling is 3 minutes). No GPU, network, Docker or external data is
needed once dependencies are installed.

Equivalent direct command:

```bash
uv sync --frozen --all-groups
uv run --frozen python -m src.cli run
```

Docker:

```bash
docker build -t yubi-challenge-2 .
docker run --rm yubi-challenge-2
```

Vercel (already linked to `venator1/yubi-challenge-2`):

```bash
vercel deploy --prod --scope venator1
```

The Vercel build intentionally excludes `pyproject.toml`/`uv.lock` so the
function uses Python 3.12 + `requirements.txt`; the repository, Docker image
and test suite remain pinned to Python 3.11.15.

## What is produced

| Artifact | Description |
|---|---|
| `reports/model.pkl` | Versioned model bundle: ensemble, conformal calibrators, recalibration, feature list |
| `reports/metrics.json` | Point, interval, baseline, stress, ACI, stage-timing and environment metrics |
| `reports/predictions_test.csv` | Held-out test predictions with intervals and explanations |
| `reports/predictions_stress.csv` | Stress-regime predictions (all flagged low-confidence) |
| `reports/report.html` | Self-contained HTML report: no CDN, no JavaScript dependency |
| `reports/benchmark.json` | Measured end-to-end, stage, inference, API and memory benchmarks |
| `reports/reliability.csv`, `reports/coverage_by_bucket.csv` | Calibration diagnostics |

## Quick start

```bash
# 1. Install Python 3.11 + uv, then:
uv sync --frozen --all-groups

# 2. Train, calibrate, evaluate, render
uv run --frozen python -m src.cli run

# 3. Run the invariant suite (124 tests)
uv run --frozen python -m pytest -q

# 4. Lint and type-check
uv run --frozen ruff check src scripts tests
uv run --frozen mypy src scripts

# 5. Reproduce the benchmark
uv run --frozen python -m scripts.benchmark --repeats 2
```

## Repository layout

```text
yubi-challenge-2/
├── README.md
├── SUBMISSION.md              # 8-section challenge report (<= 800 words)
├── AI_LOG_DRAFT.md            # full AI incident trail behind Section 8
├── Dockerfile                 # Python 3.11.15, hash-locked uv environment
├── Makefile
├── pyproject.toml             # exact pinned dependencies
├── uv.lock                    # hash-locked resolution
├── vercel.json                # static report + /api function routing
├── requirements.txt           # pinned Vercel runtime dependencies
├── api/index.py               # Vercel ASGI entrypoint for FastAPI
├── DEPLOYMENT.md              # live URLs, platform notes, curl examples
├── configs/sample.json        # runtime configuration
├── data/
│   ├── sample/                # normal market + hidden/truth.csv
│   └── stress/                # separately generated stress market + truth
├── src/
│   ├── pricing/               # day counts, schedules, curves, bond math
│   ├── data/                  # generator, validated CSV loader
│   ├── model/                 # features, structural, GBM, OOD, ensemble, engine
│   ├── calibration/           # normalized/Mondrian conformal, ACI
│   ├── metrics/               # evaluation, coverage bands, HTML/PNG report
│   ├── api/app.py             # FastAPI service
│   ├── pipeline.py            # train -> calibrate -> evaluate -> report
│   └── cli.py                 # argparse entry point
├── scripts/
│   ├── benchmark.py           # real measured benchmark harness
│   └── fill_submission.py     # numbers pulled from measured JSON artifacts
├── docs/SUBMISSION_CHECKLIST.md
└── tests/                     # 124 invariant, unit, API and CLI tests
```

## Method in one page

1. **Deterministic data layer.** A seeded generator creates 360 issuers, 774
   instruments and 2,782 trades for the normal market, plus a separate 200-issuer
   stress market (seed 4242, spreads ×3, liquidity ×0.3, noise ×1.5). All CSVs
   pass pydantic validation, primary-key and foreign-key checks. The hidden truth
   is loaded only by the evaluator and never enters the feature builder.
2. **Point-in-time features.** For each trade or inference request: instrument
   terms, NSS curve level/slope/curvature, own prior trades strictly before the
   query date, comparable-peer statistics (rating/sector/tenor kernel), rating
   and liquidity buckets, and a market spread-regime level. The current trade is
   excluded from its own features.
3. **Pricing core.** Continuously compounded ACT/365F discounting; contractual
   day counts (30/360, ACT/360, ACT/365, ACT/ACT ISDA) for coupon accrual.
   Backward-anchored schedules with EOM handling, odd first/last coupons,
   callable/putable yield-to-worst, accrued interest, duration and convexity.
   `price = Σ CF_t · exp(−(z(t) + s)·t)`, solved for `s` (OAS) with a bracketed
   monotone solver; price ↔ yield and price ↔ spread round-trip to 1e-8/1e-6.
   The served `yield_pct` is the OAS-implied yield (benchmark zero at maturity
   plus OAS), matching the generator's truth definition; `yield_from_price` is
   the separate price-to-YTM primitive exercised by the round-trip tests.
4. **Ensemble.** Comparable-only estimate, ridge structural model, monotone
   HistGradientBoosting with economically signed constraints, and a
   rating-grouped out-of-fold stacked meta-learner. A Huber affine
   recalibration (`truth = a + b · raw`) is fitted on the calibration split with
   issuer-grouped two-fold cross-fitting, so conformal scores are honest.
5. **Uncertainty.** Split conformal with normalized locally adaptive scores and
   Mondrian rating/liquidity buckets, using the finite-sample
   `ceil((n+1)(1−α))` order statistic. Plain conformal, Gaussian and quantile-GBM
   intervals are retained as baselines. An online ACI layer with a 300-score
   buffer and `γ = 0.02` adapts under stress.
6. **Decision layer.** A training-range regime gate (market level above the
   training p99) falls back to recalibrated comparables and marks every request
   LOW confidence. OOD score, sigma ceiling, interval width and regime shift all
   trigger abstention with human-readable reasons.
7. **Serving.** The same engine powers the CLI, the FastAPI service and the
   static HTML report; the persisted `model.pkl` is the single source of truth.

## Validation

`pytest` covers the ten mandated invariant areas:

| Area | Tests |
|---|---|
| Interval nesting | `test_conformal_coverage.py` |
| Price positivity, monotonicity, round-trip | `test_pricing_invariants.py` |
| Day-count correctness | `test_day_count_and_schedule.py` |
| Empirical coverage with binomial bands | `test_conformal_coverage.py` |
| Determinism, batch = single, order invariance | `test_determinism_and_batch.py` |
| No leakage / grouped CV | `test_leakage_and_cv.py` |
| Monotonic constraints | `test_monotonic_constraints.py` |
| Robustness / adversarial inputs | `test_robustness_and_validation.py` |
| Stress regime / ACI | `test_stress_regime.py` |
| No hardcoding / sensitivity | `test_no_hardcoding.py` |

Plus API/CLI integration tests (`test_api_and_cli.py`), concurrent-request
determinism through the serialized inference lock, and hand-computed
day-count/schedule reference cases.

## CLI

```bash
python -m src.cli run                    # full pipeline
python -m src.cli train                  # fit and persist the model
python -m src.cli evaluate               # re-evaluate a saved artifact
python -m src.cli predict --input requests.csv --output out.csv
python -m src.cli predict --input requests.csv --output out.json --format json
python -m src.cli serve --host 0.0.0.0 --port 8000
python -m src.cli benchmark --repeats 2
python -m src.cli generate-data --regime both
```

The prediction CSV needs the columns of `src.schemas.PriceRequest`:
`instrument_id, issuer_id, rating, sector, total_assets_cr, coupon_rate,
coupon_frequency, issue_date, maturity_date, seniority, callable, putable,
day_count, currency, as_of`.

## API

`GET /health`, `GET /model`, `POST /predict`, `POST /predict/batch`.

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"instrument_id":"X1","issuer_id":"I1","rating":"A","sector":"Industrials",
       "total_assets_cr":5000,"coupon_rate":7.5,"coupon_frequency":2,
       "issue_date":"2021-01-15","maturity_date":"2031-01-15",
       "seniority":"SENIOR_UNSECURED","callable":false,"putable":false,
       "day_count":"30/360","currency":"INR","as_of":"2025-01-15"}'
```

Validation failures return `422`; an unavailable model returns a degraded
`/health` and `503` on prediction. Inference is serialized by a lock because the
feature builder keeps small point-in-time caches.

## Determinism and constraints

- Fixed seeds (`42` normal, `4242` stress); `PYTHONHASHSEED=42`; single-thread
  BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).
- float64 financial math; no instrument identifier is a model feature.
- Same artifact + same request = byte-identical response; batch and single
  requests agree; request order is irrelevant.
- Training never reads `hidden/truth.csv`; tests copy the market without the
  hidden directory and reproduce the training matrix exactly.

## Honest limitations

- The stress market is synthetic and separately generated; it tests regime
  detection and ACI, not a historical crisis.
- Static conformal under stress is reported as a **failure** (70.6% at 90%);
  the gate and ACI are mitigation, not a guarantee under arbitrary distribution
  shift.
- Docker and GNU Make were authored for the evaluation environment; the
  benchmark numbers in `reports/benchmark.json` were measured natively on the
  Windows host recorded inside that file.
- The HTML report is intentionally static and dependency-free; interactive
  exploration is available through the API and CLI.

## Submission checklist

[`docs/SUBMISSION_CHECKLIST.md`](docs/SUBMISSION_CHECKLIST.md) maps every
mandate to repository evidence, lists the reproduction commands, and gives the
exact commit/tag/SHA freeze procedure.

## AI assistance

The full audit trail is in [`AI_LOG_DRAFT.md`](AI_LOG_DRAFT.md); the condensed
mandatory section is in [`SUBMISSION.md`](SUBMISSION.md).
