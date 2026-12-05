"""Self-contained HTML + PNG reporting (no CDN, no runtime network)."""

from __future__ import annotations

import base64
import binascii
import html
import itertools
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import AppConfig


def render_report(
    *,
    metrics: dict[str, Any],
    predictions: pd.DataFrame,
    reports_dir: Path,
    config: AppConfig,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    png = _reliability_png(metrics["test"]["reliability_curve"])
    (reports_dir / "reliability.png").write_bytes(png)
    encoded = base64.b64encode(png).decode("ascii")
    body = _html_body(metrics, predictions, encoded)
    document = _page(body, metrics)
    path = reports_dir / "report.html"
    path.write_text(document, encoding="utf-8")
    return path


def _html_body(metrics: dict[str, Any], predictions: pd.DataFrame, png_b64: str) -> str:
    point = metrics["test"]["point"]
    intervals = metrics["test"]["intervals"]
    stress = metrics["stress"]
    adaptive = metrics["adaptive_conformal"]
    ablation = metrics["stress_ablation"]
    cov90 = intervals["90"]["coverage"]
    cov95 = intervals["95"]["coverage"]
    cards = "".join(
        [
            _card("Spread MAE", f"{point['spread_mae_bps']:.1f} bps", "held-out instruments"),
            _card("Price MAE", f"{point['price_mae']:.2f}", "per 100 face"),
            _card("90% coverage", f"{cov90['coverage']:.1%}", f"Wilson {cov90['wilson_low']:.1%}–{cov90['wilson_high']:.1%}"),
            _card("95% coverage", f"{cov95['coverage']:.1%}", f"Wilson {cov95['wilson_low']:.1%}–{cov95['wilson_high']:.1%}"),
            _card("90% width", f"{intervals['90']['mean_width_bps']:.0f} bps", "mean spread interval"),
            _card("Stress ACI", f"{adaptive['aci_coverage']['coverage']:.1%}", f"static {adaptive['static_coverage']['coverage']:.1%}; MAE {stress['point']['spread_mae_bps']:.0f} bps"),
        ]
    )
    reliability_rows = "".join(
        f"<tr><td>{row['nominal']:.0%}</td><td>{row['empirical']:.1%}</td><td>{row['n']}</td></tr>"
        for row in metrics["test"]["reliability_curve"]
    )
    baseline_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{value['mae_bps']:.1f}</td><td>{value['rmse_bps']:.1f}</td><td>{value['r2']:.3f}</td></tr>"
        for name, value in metrics["test"]["baselines"].items()
    )
    interval_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{value['coverage']['coverage']:.1%}</td>"
        f"<td>{value['mean_width_bps']:.0f}</td><td>{value['mean_interval_score']:.1f}</td>"
        f"<td>{value['pinball_lower']:.2f} / {value['pinball_upper']:.2f}</td></tr>"
        for name, value in metrics["test"]["interval_comparison_90"].items()
    )
    bucket_rows = _bucket_rows(metrics["test"]["intervals"]["90"])
    stress_rows = _stress_rows(stress, adaptive)
    worst_rows = "".join(
        f"<tr><td>{html.escape(str(row['instrument_id']))}</td><td>{html.escape(str(row['rating']))}</td>"
        f"<td>{html.escape(str(row['sector']))}</td><td>{html.escape(str(row['liquidity_bucket']))}</td>"
        f"<td>{row['spread_bps']:.1f}</td><td>{row['true_spread_bps']:.1f}</td>"
        f"<td>{row['sigma_bps']:.1f}</td><td>{html.escape(str(row['confidence']))}</td></tr>"
        for row in metrics["test"]["worst_instruments"]
    )
    ablation_rows = "".join(
        f"<tr><td>{label}</td><td>{value['mae_bps']:.1f}</td><td>{value['r2']:.3f}</td>"
        f"<td>{value['static_coverage_90']:.1%}</td><td>{value['aci_coverage_90']:.1%}</td>"
        f"<td>{value['aci_width_bps']:.0f}</td><td>{value['abstain_rate']:.0%}</td></tr>"
        for label, value in (
            ("Gated (production)", ablation["gated"]),
            ("Ungated (ablation)", ablation["ungated"]),
        )
    )
    selective_rows = "".join(
        f"<tr><td>{row['retained_fraction']:.0%}</td><td>{row['n']}</td>"
        f"<td>{row['mae_bps']:.1f}</td><td>{row['max_error_bps']:.1f}</td></tr>"
        for row in metrics["test"]["selective_risk"]
    )
    env = metrics["environment"]
    env_text = (
        f"{html.escape(str(env['platform']))}; {env['cpu_count']} logical CPUs; "
        f"{env['ram_gb']} GB RAM; Python {env['python']}; NumPy {env['numpy']}; "
        f"SciPy {env['scipy']}; pandas {env['pandas']}; scikit-learn {env['scikit_learn']}; "
        f"seed {metrics['seed']}; as-of {metrics['as_of']}"
    )
    point_calibration = metrics["train"]["point_calibration"]
    calibration_text = (
        f"Point recalibration: truth = {point_calibration['intercept_bps']:.2f} + "
        f"{point_calibration['slope']:.3f} × raw spread ({point_calibration['method']}, "
        f"{point_calibration['folds']} issuer folds; cross-fitted MAE "
        f"{point_calibration['calib_mae_crossfit_bps']:.1f} bps). Regime gate: "
        f"{ablation['regime_threshold_bps']:.0f} bps training p99, fallback "
        f"{html.escape(str(metrics['train']['model'].get('regime_fallback', 'comparables')))}."
    )
    return f"""
    <section class="hero">
      <div>
        <div class="eyebrow">Yubi Engineering Campus Challenge · Problem 2</div>
        <h1>Illiquid bond valuation with calibrated uncertainty</h1>
        <p class="sub">Point estimates are spread/OAS predictions converted through a deterministic
        cash-flow pricer. A held-out affine recalibration removes the trade-print basis. Intervals
        are split-conformal, normalized and Mondrian-calibrated by rating and liquidity bucket.
        A training-range regime gate falls back to peer comparables when the observable market
        level leaves the normal range. Hidden truth is used for evaluation only.</p>
      </div>
      <div class="badge">HIGH confidence = no abstention trigger<br/>LOW = indicative / abstain</div>
    </section>
    <section class="cards">{cards}</section>
    <section class="grid">
      <div class="panel">
        <h2>Reliability curve</h2>
        <img alt="Reliability curve" src="data:image/png;base64,{png_b64}"/>
        <p class="muted">Nominal coverage (x) vs empirical coverage (y) on the held-out issuer split.
        The dashed diagonal is perfect calibration.</p>
        <table><thead><tr><th>Nominal</th><th>Empirical</th><th>n</th></tr></thead>
        <tbody>{reliability_rows}</tbody></table>
      </div>
      <div class="panel">
        <h2>Coverage by observable bucket</h2>
        <table><thead><tr><th>Partition</th><th>Bucket</th><th>n</th><th>Coverage</th><th>Wilson low</th><th>Pass</th></tr></thead>
        <tbody>{bucket_rows}</tbody></table>
        <p class="muted">Pass = observed coverage ≥ nominal − 5pp and one-sided binomial test
        against the nominal target does not reject at 1%.</p>
      </div>
    </section>
    <section class="grid">
      <div class="panel">
        <h2>Point accuracy vs baselines</h2>
        <table><thead><tr><th>Model</th><th>MAE bps</th><th>RMSE bps</th><th>R²</th></tr></thead>
        <tbody>{baseline_rows}</tbody></table>
        <p class="muted">Every baseline receives its own held-out affine recalibration, so the
        comparison is about model skill rather than inherited trade-print bias.</p>
      </div>
      <div class="panel">
        <h2>90% interval comparison</h2>
        <table><thead><tr><th>Method</th><th>Coverage</th><th>Width bps</th><th>Interval score</th><th>Pinball L/U</th></tr></thead>
        <tbody>{interval_rows}</tbody></table>
        <p class="muted">Normalized conformal should dominate plain conformal on width while
        retaining coverage; Gaussian and quantile GBM are honest comparison baselines.</p>
      </div>
    </section>
    <section class="panel">
      <h2>Regime-shift stress test</h2>
      <table><thead><tr><th>Method</th><th>Coverage</th><th>Wilson low</th><th>Mean width bps</th></tr></thead>
      <tbody>{stress_rows}</tbody></table>
      <p class="muted">Stress data uses a different seed, 3× credit spreads, 0.3× trade intensity,
      1.5× quote noise. The observable market level exceeds the training p99 threshold
      ({ablation['regime_threshold_bps']:.0f} bps), so the gate falls back to peer comparables and
      marks every instrument LOW confidence. Static conformal still undercovers; ACI updates α
      online and restores long-run coverage. Final α = {adaptive['alpha_final']:.3f}.</p>
    </section>
    <section class="grid">
      <div class="panel">
        <h2>Regime gate ablation</h2>
        <table><thead><tr><th>Variant</th><th>MAE bps</th><th>R²</th><th>Static 90%</th><th>ACI 90%</th><th>ACI width</th><th>Abstain</th></tr></thead>
        <tbody>{ablation_rows}</tbody></table>
        <p class="muted">The gate is defined only from the training distribution of the trailing
        market spread level. The ungated row is the same model with the gate disabled; it shows
        why the fallback exists rather than hiding the GBM's extrapolation failure.</p>
      </div>
      <div class="panel">
        <h2>Selective prediction by σ</h2>
        <table><thead><tr><th>Retained</th><th>n</th><th>MAE bps</th><th>Max error bps</th></tr></thead>
        <tbody>{selective_rows}</tbody></table>
        <p class="muted">Sorting by predicted σ and retaining the lowest-uncertainty fraction
        reduces MAE, so σ is informative even when no hard abstention threshold fires.</p>
      </div>
    </section>
    <section class="panel">
      <h2>Largest held-out misses</h2>
      <table><thead><tr><th>Instrument</th><th>Rating</th><th>Sector</th><th>Liquidity</th><th>Pred bps</th><th>Truth bps</th><th>σ bps</th><th>Flag</th></tr></thead>
      <tbody>{worst_rows}</tbody></table>
    </section>
    <section class="panel">
      <h2>Reproducibility</h2>
      <p>{env_text}</p>
      <p>{calibration_text}</p>
      <p class="muted">Artifacts: metrics.json, predictions_test.csv, predictions_stress.csv,
      reliability.csv, reliability.png, coverage_by_bucket.csv, benchmark.json, model.pkl.
      Synthetic sample: {metrics['dataset']['sample_instruments']} instruments /
      {metrics['dataset']['sample_trades']} trades. Stress: {metrics['dataset']['stress_instruments']}
      instruments / {metrics['dataset']['stress_trades']} trades. Test: {metrics['dataset']['test_instruments']}
      instruments. Train time: {metrics['train']['train_seconds']:.2f}s. Total pipeline:
      {metrics.get('runtime_seconds') or 0:.2f}s.</p>
    </section>
    """


def _card(label: str, value: str, note: str) -> str:
    return (
        f'<div class="card"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div>'
        f'<div class="note">{html.escape(note)}</div></div>'
    )


def _bucket_rows(interval: dict[str, Any]) -> str:
    rows = []
    for group_type, label in (
        ("coverage_by_rating", "Rating"),
        ("coverage_by_liquidity", "Liquidity"),
    ):
        for item in interval[group_type]:
            rows.append(
                f"<tr><td>{label}</td><td>{html.escape(str(item['group']))}</td><td>{item['n']}</td>"
                f"<td>{item['coverage']:.1%}</td><td>{item['wilson_low']:.1%}</td>"
                f"<td>{'yes' if item['passes'] else 'no'}</td></tr>"
            )
    return "".join(rows)


def _stress_rows(stress: dict[str, Any], adaptive: dict[str, Any]) -> str:
    rows = [
        (
            "Static conformal",
            adaptive["static_coverage"],
            adaptive["static_mean_width_bps"],
        ),
        (
            "Adaptive conformal (ACI)",
            adaptive["aci_coverage"],
            adaptive["aci_mean_width_bps"],
        ),
    ]
    return "".join(
        f"<tr><td>{label}</td><td>{summary['coverage']:.1%}</td>"
        f"<td>{summary['wilson_low']:.1%}</td><td>{width:.0f}</td></tr>"
        for label, summary, width in rows
    )


def _page(body: str, metrics: dict[str, Any]) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Yubi Problem 2 · Illiquid Asset Valuation</title>
<style>
:root {{ --ink:#172033; --muted:#64748b; --line:#e2e8f0; --accent:#0f766e; --bg:#f8fafc; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }}
.hero {{ display:flex; justify-content:space-between; gap:24px; padding:36px 44px 24px;
  background:linear-gradient(120deg,#0f172a,#134e4a); color:white; }}
.hero h1 {{ margin:6px 0 10px; font-size:32px; line-height:1.15; }}
.eyebrow {{ text-transform:uppercase; letter-spacing:.16em; font-size:11px; opacity:.8; }}
.sub {{ max-width:820px; color:#d1fae5; line-height:1.55; }}
.badge {{ align-self:flex-start; border:1px solid rgba(255,255,255,.3); padding:10px 12px;
  border-radius:8px; font-size:12px; line-height:1.5; color:#ecfdf5; }}
.cards {{ display:grid; grid-template-columns:repeat(6,1fr); gap:12px; padding:20px 44px; }}
.card {{ background:white; border:1px solid var(--line); border-radius:10px; padding:14px; }}
.card .label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.06em; }}
.card .value {{ font-size:24px; font-weight:700; margin:4px 0; }}
.card .note {{ color:var(--muted); font-size:11px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; padding:0 44px 16px; }}
.panel {{ background:white; border:1px solid var(--line); border-radius:10px; padding:18px 20px; margin:0 44px 16px; }}
.grid .panel {{ margin:0; }}
h2 {{ font-size:16px; margin:0 0 12px; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; }}
th,td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); }}
th {{ color:var(--muted); font-weight:600; }}
img {{ width:100%; max-width:720px; display:block; margin:0 auto 8px; }}
.muted {{ color:var(--muted); font-size:12px; line-height:1.5; }}
@media (max-width:1100px) {{ .cards {{ grid-template-columns:repeat(3,1fr); }} .grid {{ grid-template-columns:1fr; }} }}
@media (max-width:700px) {{ .cards {{ grid-template-columns:repeat(2,1fr); }} .hero {{ flex-direction:column; }} }}
</style>
</head>
<body>
{body}
<footer style="padding:12px 44px 30px;color:#64748b;font-size:11px">
Generated {html.escape(str(metrics.get('generated_at_utc','')))} · deterministic artifacts are
regenerated by <code>make run</code> · no external assets.
</footer>
</body>
</html>"""


def _reliability_png(curve: list[dict[str, Any]], width: int = 720, height: int = 420) -> bytes:
    """Minimal dependency-free RGB PNG line chart."""

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    left, right, top, bottom = 70, 30, 30, 60
    x0, x1 = left, width - right
    y0, y1 = height - bottom, top
    _line(canvas, x0, y0, x1, y0, (30, 41, 59), 2)
    _line(canvas, x0, y0, x0, y1, (30, 41, 59), 2)
    for frac in np.linspace(0.5, 1.0, 6):
        px = int(x0 + (frac - 0.5) / 0.5 * (x1 - x0))
        py = int(y0 - (frac - 0.5) / 0.5 * (y0 - y1))
        _line(canvas, x0, py, x1, py, (226, 232, 240), 1)
        _line(canvas, px, y0, px, y1, (226, 232, 240), 1)
    _line(canvas, x0, y0, x1, y1, (148, 163, 184), 1)
    points = []
    for row in curve:
        nominal = float(row["nominal"])
        empirical = float(row["empirical"])
        px = int(x0 + (nominal - 0.5) / 0.5 * (x1 - x0))
        py = int(y0 - (empirical - 0.5) / 0.5 * (y0 - y1))
        points.append((px, py))
    for first, second in itertools.pairwise(points):
        _line(canvas, first[0], first[1], second[0], second[1], (15, 118, 110), 3)
    for px, py in points:
        _dot(canvas, px, py, 5, (15, 118, 110))
    return _encode_png(canvas)


def _line(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], thickness: int) -> None:
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        _dot(canvas, x0, y0, thickness, color)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _dot(canvas: np.ndarray, x: int, y: int, radius: int, color: tuple[int, int, int]) -> None:
    height, width, _ = canvas.shape
    for yy in range(max(0, y - radius), min(height, y + radius + 1)):
        for xx in range(max(0, x - radius), min(width, x + radius + 1)):
            canvas[yy, xx] = color


def _encode_png(canvas: np.ndarray) -> bytes:
    height, width, _ = canvas.shape
    raw = b"".join(b"\x00" + canvas[y].tobytes() for y in range(height))

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", binascii.crc32(kind + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


__all__ = ["render_report"]
