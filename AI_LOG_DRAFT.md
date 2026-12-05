# AI Assistance Audit Log (working draft)

This is the contemporaneous engineering log behind **Section 8** of
`SUBMISSION.md`.  It records only incidents that actually occurred while
building this repository, with the failing observation, diagnosis and fix.
The final submission distils the two most consequential entries; this file
keeps the full trail.

## Engines and development utilities used

- **DeepSeek V4.1 Flash Free**, served through the **OpenCode** coding agent,
  for code generation, refactoring, test authoring, shell orchestration and
  document drafting.
- **pypdf** (system Python) to extract the challenge PDF text; no candidate
  data, hidden truth, or private information was sent to any external service.
- **uv 0.11.3** for Python 3.11.15 environment creation and hash-locked
  dependency resolution; **pytest 8.3.3**, **Hypothesis 6.118.7**,
  **ruff 0.7.4**, **mypy 1.13.0**, **pydantic 2.9.2**,
  **scikit-learn 1.5.2** for verification.
- Human review: Dhruv Kumar reviewed every generated file, ran the commands,
  and approved each accepted change.

## Incident 1 — yield solver returned a decimal in a percent API

**What the AI wrote.** `yield_from_price` solved for a decimal yield but then
multiplied the result by 100, while `price_from_yield` treated its argument as
a percentage.  A 7.5% input round-tripped as 0.075 (and could appear as 750 in
the other direction).

**How it surfaced.** The first round-trip invariant test failed with a factor
of 100.  The bug was not visible in point estimates because the pricing path
used spreads, but it corrupted any consumer of the yield solver.

**Diagnosis.** The solver bracket `[-0.5, 2.0]` was expressed in decimals while
`price_from_yield` expected percent.  The conversion at the boundary was
applied twice.

**Fix.** Solve directly in percent with bracket `[-50, 200]` and return that
value unchanged; added `test_yield_round_trip` for several yields and retained
a separate spread round-trip test.

## Incident 2 — seasoned callables priced at zero

**What the AI wrote.** The call/put scenario generator included every coupon
date after issue, including dates already in the past.  For a seasoned
callable, the "call" cash-flow set could therefore contain no future flows,
producing a present value of zero and an absurd yield-to-worst.

**How it surfaced.** A callable bond priced far below its straight sibling in
the pricing invariant tests, and an internal assertion on positive prices
failed during an early pipeline run.

**Diagnosis.** The scenario list was anchored at issue date instead of
settlement date; `cashflows_after` correctly dropped flows at or before
settlement, leaving an empty set.

**Fix.** Filter scenario dates with `d > settlement` before pricing each
redemption scenario; added the callable/putable price-ordering and call-date
tests.

## Incident 3 — synthetic quote noise was 100× too large

**What the AI wrote.** The generator added noise drawn in *percentage points*
to a spread stored in *basis points*, then labelled the column `bps`.

**How it surfaced.** Training residuals were an order of magnitude larger than
the configured noise, and the calibration slope collapsed toward zero.

**Diagnosis.** A unit mismatch at the generator boundary; the column name made
the error look correct downstream.

**Fix.** Divide quote noise by 100 before adding it to the bps series, pin the
normal/stress seeds, and assert the generator is reproducible from its seed.

## Incident 4 — truth merge collided with prediction columns

**What the AI wrote.** `_merge_truth` merged the entire hidden-truth frame into
the prediction frame.  Columns such as `coupon_rate` and `maturity_date`
collided, producing `_x`/`_y` suffixes and breaking metric code.

**How it surfaced.** The first end-to-end calibration run raised a `KeyError`
on a renamed column.

**Diagnosis.** The merge selected all truth columns instead of the two needed
for evaluation.

**Fix.** Select only `instrument_id` and `true_spread_bps` before merging; the
truth frame is still never joined into features.

## Incident 5 — calibration frame lost the metadata needed for baselines

**What the AI wrote.** After fitting the affine correction, `engine.calibrate`
kept only prediction and truth columns.  The baseline recalibrators later
needed rating, liquidity, component, tenor and own-history columns and failed
with `KeyError`.

**Diagnosis.** The retained frame was narrower than the documented contract.

**Fix.** Retain the complete inference frame plus truth/corrected/cross-fit
columns, and add a test that baseline recalibration consumes it.

## Incident 6 — raw ensemble carried a systematic level bias

**What the AI wrote.** The first ensemble reported raw out-of-fold MAE without
a held-out correction.  Because trade prints are stale and noisy, the raw
prediction inherited a systematic level bias; the AI initially described this
as irreducible model error.

**How it surfaced.** Residual mean was non-zero and calibration-split MAE was
consistently worse than training MAE.

**Diagnosis.** A level bias that a monotone booster cannot remove because the
feature vector does not identify the as-of print level.

**Fix.** Fit a Huber affine correction `truth = a + b * raw` on the calibration
split only, with issuer-grouped two-fold cross-fitting for honest conformal
scores.  Raw calibration MAE fell from 27.61 bps to 19.04 bps in-sample and
19.94 bps cross-fitted; the correction is persisted in the artifact.

## Incident 7 — ACI never ingested post-shift residuals

**What the AI wrote.** The first adaptive-conformal implementation froze the
calibration score set at construction and only changed `alpha`.  Under a level
shift the quantile could not grow, so stress coverage plateaued at 73.3% even
though the target was 90%.

**How it surfaced.** The stress-regime test expected recovery but the
second-half coverage did not improve.

**Diagnosis.** ACI updates the miscoverage rate, but the score distribution
must also see recent residuals.  With a frozen buffer, the adaptation had no
new information.

**Fix.** Append every observed absolute residual to a bounded score buffer
(`window=300`), update `alpha` with `gamma=0.02` and clip it to `[0.01, 0.4]`.
Stress 90% coverage rose to 88.8% (static normalized conformal stayed at
70.6%, honestly reported as a failure).

## Incident 8 — stress tests used the wrong market

**What the AI wrote.** The session fixture called `predict_split("stress")` on
the normal market.  The normal `splits.csv` has no `stress` rows, so the
feature builder selected zero instruments and raised `DataValidationError`.

**Diagnosis.** Stress is a separately generated market, not a split of the
normal market.  The fixture had conflated the two.

**Fix.** Load `stress_dir`, construct a second `PricingEngine` with the same
artifact, and use that engine for stress predictions.

## Incident 9 — wrong expectation in an odd-coupon test

**What the AI wrote.** A test expected the first period of a 15-Mar-2023 to
30-Sep-2024 semiannual bond to end on 30-Sep-2023.  The schedule is anchored at
maturity, so the correct first stub is 15-Mar-2023 to 31-Mar-2023.

**Diagnosis.** The test encoded a forward-anchored mental model; the engine
uses backward anchoring, which is the documented convention.

**Fix.** Corrected the expected date and fraction to 165/360; the engine was
not changed.

## Incident 10 — monotonic test demanded movement from a dead split

**What the AI wrote.** The monotonicity test required every constrained feature
to move predictions.  The fitted booster contained one unreachable `putable`
split, so probing that feature changed nothing and the test failed.

**Diagnosis.** Correct monotonicity is a one-sided constraint; an unused or
unreachable split legitimately yields a constant.  Requiring movement from
every feature tested the data, not the constraint.

**Fix.** Continue asserting the fitted `monotonic_cst` signs and the one-sided
prediction ordering for every feature, but exempt `putable` from the
non-vacuity movement check with a comment; the other six economically active
features provide the movement evidence.

## Incident 11 — benchmark note contradicted the measured batch size

**What the AI wrote.** The first benchmark note said "complete 86-instrument
test split", deriving the number from the 86 test *issuers*.  The measured
batch contained 179 instruments.

**Diagnosis.** Issuer count was mistaken for instrument count; the JSON already
contained the true `n_requests`.

**Fix.** Replaced the hardcoded number with a reference to
`inference.batch.n_requests` and kept the measured count in the payload.

## Incident 12 — Windows-only model pickle failed on Vercel/Linux

**What the AI wrote.** `ModelBundle` was pickled with its full `AppConfig`,
including `pathlib.Path` fields.  On Windows this embedded `WindowsPath`;
Vercel's Linux function then raised
`NotImplementedError: cannot instantiate 'WindowsPath' on your system` during
cold start.  `/api/health` returned `degraded` and `/api/model` returned 503
even though the same artifact worked locally.

**Diagnosis.** The live deployment exposed a portability bug that the
platform-specific test suite could not see.  Pickle reconstructs the nested
`WindowsPath` object before `ModelBundle.__setstate__` runs, so adding a load
hook alone is insufficient for legacy artifacts.

**Fix.** Added `ModelBundle.__getstate__`/`__setstate__` to serialize the config
as plain data (model/calibration policy plus path strings), added a
`_PortableUnpickler` that maps legacy `WindowsPath`/`PosixPath` entries to
`PureWindowsPath`/`PurePosixPath`, regenerated `reports/model.pkl`, and
redeployed.  Live verification: `/api/health` returns
`model_loaded=true`, `/api/predict` returns 200 with OAS 184.35 bps, and
`/api/model` returns the training metadata.

## Incident 13 — API docs depended on a public CDN

**What the AI wrote.** The first deployment kept FastAPI's default Swagger UI,
which loads `swagger-ui.css` and its JavaScript from `cdn.jsdelivr.net`.  On a
network where that CDN is blocked or slow, `/api/docs` returns HTTP 200 but the
browser shows a blank or partial page, so a reviewer may conclude the API is
broken even though `/api/health` is healthy.

**Diagnosis.** The HTML was served correctly; the failure was the external
dependency, not the function.  A submission link must render without relying on
a third-party CDN.

**Fix.** Replaced Swagger UI with a self-contained console
(`src/api/console.py`): inline CSS/JS, live health and model checks, an editable
prediction form, and an endpoint table.  Added `/docs` and `/health` aliases and
a JSON index at `/api`.  A regression test asserts the page contains no
`cdn.jsdelivr.net` or `swagger-ui` reference.
