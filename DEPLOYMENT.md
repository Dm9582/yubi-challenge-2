# Deployment — Vercel

## Live surfaces

| Surface | URL |
|---|---|
| Self-contained HTML report | https://yubi-challenge-2.vercel.app |
| Self-contained API console | https://yubi-challenge-2.vercel.app/api/docs |
| FastAPI health | https://yubi-challenge-2.vercel.app/api/health |
| Model metadata | https://yubi-challenge-2.vercel.app/api/model |
| OpenAPI schema | https://yubi-challenge-2.vercel.app/api/openapi.json |

Short aliases: `https://yubi-challenge-2.vercel.app/docs` and
`https://yubi-challenge-2.vercel.app/health`.

Vercel project: `venator1/yubi-challenge-2`  
Latest verified production deployment: `dpl_9nYZL151sH9LihVCrpePzgxc3fqG`  
Core bundle: 272.82 MB uncompressed before Vercel dependency optimization;
the emitted function is 49.08 MB, below the 500 MB Python limit.

## What is deployed

- `/` and `/report` serve `reports/report.html`, the dependency-free report
  generated from measured `reports/metrics.json` (no CDN, no build step).
- `/api/*` is a single Python 3.12 Vercel Function running the same FastAPI app
  as local `src/api/app.py`.
- `api/index.py` maps `/api/<route>` to the FastAPI route by restoring the path
  from the `__route` rewrite parameter; it also strips a literal `/api` prefix
  as a fallback.
- The function bundle contains `reports/model.pkl`, `data/sample/**`,
  `configs/**` and `src/**` via `includeFiles` in `vercel.json`.
- `/api/health` is the readiness probe; `/api/model` returns training and
  calibration metadata; `/api/predict` and `/api/predict/batch` return point
  estimates, conformal intervals, abstention flags and explanations.
- `/api/docs` is a fully self-contained API console (inline CSS/JS, no CDN),
  with live health/model checks and an editable prediction form. This avoids
  the blank-page failure that can occur when a public CDN is blocked.
- `/api` returns a small JSON index of the service and its routes.

## Live checks

```bash
curl https://yubi-challenge-2.vercel.app/
curl https://yubi-challenge-2.vercel.app/api/health
# {"status":"ok","model_loaded":true,"model_version":"1.0.0","as_of":"2025-01-15"}

curl -X POST https://yubi-challenge-2.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"instrument_id":"TEST-INS-1","issuer_id":"TEST-ISS-1","rating":"A",
       "sector":"Industrials","total_assets_cr":5000,"coupon_rate":7.5,
       "coupon_frequency":2,"issue_date":"2021-01-15",
       "maturity_date":"2031-01-15","seniority":"SENIOR_UNSECURED",
       "callable":false,"putable":false,"day_count":"30/360",
       "currency":"INR","as_of":"2025-01-15"}'
```

Measured live response: OAS `184.35 bps`, 90% interval
`[112.87, 255.83] bps`, confidence `HIGH`, `abstain=false`.

## Why `requirements.txt` on Vercel

The challenge runtime is pinned to Python 3.11.15 (`Dockerfile`, `uv.lock`).
Vercel's current Python runtime supports 3.12–3.14, so it cannot use the 3.11
lockfile. The Vercel upload therefore excludes `pyproject.toml` and `uv.lock`
via `.vercelignore` and installs the same exact package versions from
`requirements.txt` under Python 3.12. The repository, Docker image, tests and
benchmarks still use Python 3.11.15; the deployed function was smoke-tested
against the live endpoints above.

The model artifact is path-flavour independent: `ModelBundle.__getstate__`
stores the config as plain data, and `load_bundle` maps legacy
`WindowsPath`/`PosixPath` pickle entries to pure-path classes. This is what
allows a model trained on Windows to load in Vercel's Linux function.

## Redeploy

```bash
vercel link --yes --scope venator1 --project yubi-challenge-2
vercel deploy --prod --yes --scope venator1
vercel inspect https://yubi-challenge-2.vercel.app --scope venator1
```

The project is also connected to the GitHub repository, so a push to `main`
triggers a production deployment with the same `vercel.json` contract.

## Limits and failure behaviour

- Vercel's filesystem is read-only; the API only reads the bundled artifact and
  CSVs, and performs no writes at request time.
- `maxDuration` is 60 seconds. A cold start loads the 1.7 MB pickle and the
  sample CSVs once, then reuses the process-wide engine.
- If the artifact is missing or cannot be loaded, `/api/health` reports
  `degraded` and `/api/model`/`/api/predict` return 503 rather than a silent
  fallback.
- Preview deployments require team SSO; the production alias is public and was
  verified without authentication.
