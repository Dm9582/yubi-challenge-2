# Submission Checklist — Yubi Challenge 2

This file maps every non-negotiable mandate to repository evidence and lists
the exact commands that freeze the submission. It is intentionally excluded
from the Docker build context.

## 1. Mandate → evidence

| Mandate | Evidence |
|---|---|
| Required root structure (`README.md`, `SUBMISSION.md`, `Dockerfile`, `src/`, `tests/`) | All present at the repository root. `pyproject.toml`, `uv.lock`, `Makefile`, `configs/`, `data/sample/`, `data/stress/`, `scripts/`, and `reports/` are supporting artifacts. |
| One-command end-to-end execution under 3 minutes | `make run` and `docker run` are documented in `README.md`; the measured cold pipeline is 30.7 s (median of real runs) in `reports/benchmark.json`. |
| Live deployment and API | `vercel.json`, `api/index.py`, `requirements.txt`, `DEPLOYMENT.md`; public report, CDN-free console and FastAPI at https://yubi-challenge-2.vercel.app. Verified `/api/health` (`model_loaded=true`), `/api/docs` (no external assets) and `/api/predict` (OAS 184.35 bps). |
| Strict dependency pinning and reproducible build | Exact versions in `pyproject.toml`; resolved hashes in `uv.lock`; Python 3.11.15 and uv 0.11.3 pinned in `Dockerfile`; `uv sync --frozen --all-groups` in `Makefile` and CI. |
| Automated invariant / empirical proof | 124 tests in `tests/`; last native run: `124 passed`. Test-to-mandate map below. |
| Dynamic and adversarial generalization; no hardcoding | `src/data/generator.py` produces seeded synthetic markets; `src/model/` trains on features only; hidden truth is isolated under `data/*/hidden/` and is never joined into features. `tests/test_no_hardcoding.py` checks sensitivity to economically meaningful inputs and the absence of identifier features. `tests/test_robustness_and_validation.py` covers adversarial inputs. |
| Codebase freeze and exact SHA | Commands in section 4 below. The challenge deadline is Sunday 5:00 PM IST; do not push after the cutoff. |

## 2. Ten invariant areas → tests

| Invariant area | Test file |
|---|---|
| Interval nesting | `tests/test_conformal_coverage.py` |
| Price positivity, price-yield monotonicity, round-trip | `tests/test_pricing_invariants.py` |
| Day-count correctness | `tests/test_day_count_and_schedule.py` |
| Empirical coverage with binomial/Wilson bands | `tests/test_conformal_coverage.py` |
| Determinism, batch = single, order invariance | `tests/test_determinism_and_batch.py` |
| No leakage / grouped CV | `tests/test_leakage_and_cv.py` |
| Monotonic constraints | `tests/test_monotonic_constraints.py` |
| Robustness / adversarial inputs | `tests/test_robustness_and_validation.py` |
| Stress regime / adaptive conformal | `tests/test_stress_regime.py` |
| No hardcoding / sensitivity | `tests/test_no_hardcoding.py` |

Additional integration coverage: `tests/test_api_and_cli.py` (health, single,
batch, schema errors, degraded service, CLI CSV/JSON, concurrent-request
determinism). Shared fixtures and hand-computed reference cases are in
`tests/conftest.py` and `tests/helpers.py`.

## 3. Reproduce everything

Native, from a clean checkout with Python 3.11 and uv installed:

```bash
uv sync --frozen --all-groups
uv run --frozen python -m src.cli run
uv run --frozen python -m pytest -q
uv run --frozen ruff check src scripts tests api
uv run --frozen mypy src scripts api
uv run --frozen python -m scripts.benchmark --repeats 2
uv run --frozen python -m scripts.fill_submission
```

Docker:

```bash
docker build -t yubi-challenge-2 .
docker run --rm yubi-challenge-2
```

The Docker build runs the full pipeline once as a build-time smoke test; the
runtime command runs it again. The image is offline-capable after build.

Vercel:

```bash
vercel link --yes --scope venator1 --project yubi-challenge-2
vercel deploy --prod --yes --scope venator1
curl https://yubi-challenge-2.vercel.app/api/health
```

The report is served at `/`, the FastAPI function at `/api/*`; see
`DEPLOYMENT.md` for the runtime split and live curl examples.

Measured artifacts (current working tree):

- `reports/metrics.json` — point, interval, baseline, stress, ACI, stage timings.
- `reports/benchmark.json` — cold pipeline, inference, API, memory, environment.
- `reports/report.html` — self-contained HTML report.
- `reports/predictions_test.csv`, `reports/predictions_stress.csv`.
- `reports/model.pkl` — persisted model bundle.
- `reports/reliability.csv`, `reports/coverage_by_bucket.csv`.

## 4. Freeze the exact commit

The report embeds its target SHA, so a commit cannot contain a hash of itself.
Use a two-commit freeze: the first commit is the complete code/data/report
snapshot; the second stamps that snapshot's SHA into `SUBMISSION.md`. Submit
the second SHA and treat the first SHA as the code snapshot referenced by the
report. Reviewers can verify both commits are in the same linear history.

```bash
cd C:\Users\Dhruv\yubi-challenge-2

# 1. Final verification (all must pass).
.venv\Scripts\ruff.exe check src scripts tests
.venv\Scripts\mypy.exe src scripts
.venv\Scripts\python.exe -m pytest -q

# 2. Freeze the complete snapshot with placeholders.
git add -A
git commit -m "feat: Yubi Challenge 2 illiquid valuation system"
CODE_SHA=$(git rev-parse HEAD)

# 3. Stamp the code snapshot SHA and repository URL.
.venv\Scripts\python.exe -m scripts.fill_submission \
  --repo-url "https://github.com/<your-account>/yubi-challenge-2" \
  --commit "$CODE_SHA"

# 4. Commit the stamped report and tag the submission.
git add SUBMISSION.md
git commit -m "docs: stamp submission metadata"
FINAL_SHA=$(git rev-parse HEAD)
git tag -a "submission-${FINAL_SHA:0:12}" -m "Yubi Challenge 2 submission"

# 5. Push both commits and the tag before Sunday 5:00 PM IST.
git push origin main
git push origin --tags

# 6. Record these exact values in the submission form.
git rev-parse HEAD
git rev-parse "$CODE_SHA"
```

If the submission form requires one SHA and the evaluator checks out that SHA,
submit `FINAL_SHA`. Its `SUBMISSION.md` points to `CODE_SHA`, the complete
snapshot immediately before the metadata commit. If the form instead asks for
the SHA inside the report, submit `CODE_SHA`; do not push anything after the
deadline.

## 5. Pre-submit checks

- [ ] `SUBMISSION.md` is under 800 words by the repository counter, with all
      eight required section headings unchanged.
- [ ] `Problem Number & Title`, candidate name, institution/roll, repository
      link, and target SHA are filled; no angle-bracket placeholder remains.
- [ ] `reports/benchmark.json` was generated on the same working tree that was
      committed; `reports/metrics.json` is current.
- [ ] `git status --short` is clean after the metadata commit.
- [ ] `git log --oneline -3` shows the code commit and the metadata commit.
- [ ] The repository is public (or the evaluator has access) and the exact SHA
      resolves remotely: `git ls-remote origin`.
- [ ] Docker and GNU Make were unavailable on the authoring host; the native
      measurements are real and the Docker/Make files are statically reviewed.
      This limitation is disclosed in `SUBMISSION.md` and `README.md`.
- [ ] No commit is pushed after Sunday 5:00 PM IST.

## 6. What was actually executed on the authoring host

Executed natively with the locked Python 3.11.15 environment:

- Full pipeline (`python -m src.cli run`).
- Full test suite (`124 passed`).
- Ruff and mypy.
- Real benchmark harness (`python -m scripts.benchmark --repeats 2`).
- Submission generator and word-count gate.

Not executable on the authoring host: Docker, GNU Make, WSL. The `Dockerfile`,
`Makefile`, and CI workflow are authored and statically checked but must be
validated on a Docker/Make-capable host before the deadline if possible.
