"""Self-contained API console served at ``/docs``.

FastAPI's default Swagger UI loads its CSS and JavaScript from a public CDN.
That is fine on a normal network, but a blocked or slow CDN leaves the page
blank even though the API itself is healthy.  This page uses only inline CSS
and JavaScript, so it renders anywhere and can call the same-origin endpoints
directly.
"""

from __future__ import annotations

API_CONSOLE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Illiquid Asset Valuation API - Console</title>
<style>
  :root {
    --ink: #172033;
    --muted: #5b6475;
    --line: #dbe2ee;
    --bg: #f5f7fb;
    --card: #ffffff;
    --accent: #1f5fbf;
    --ok: #117a4b;
    --bad: #b42318;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  }
  header {
    background: #101a2e;
    color: #fff;
    padding: 34px 20px 30px;
  }
  .wrap { max-width: 980px; margin: 0 auto; }
  .eyebrow {
    margin: 0 0 8px;
    text-transform: uppercase;
    letter-spacing: .16em;
    font-size: 11px;
    opacity: .75;
  }
  h1 { margin: 0 0 8px; font-size: 30px; line-height: 1.15; }
  header p.sub { margin: 0 0 18px; max-width: 760px; color: #c9d4e8; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .pill {
    display: inline-block;
    padding: 5px 11px;
    border-radius: 999px;
    background: #2a3a58;
    font-size: 12px;
    font-weight: 600;
  }
  .pill.ok { background: #0d5c3a; }
  .pill.bad { background: #7a1d14; }
  header a { color: #dbe7ff; font-size: 13px; }
  main { max-width: 980px; margin: 0 auto; padding: 22px 20px 50px; }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 20px;
    margin: 16px 0;
    box-shadow: 0 1px 2px rgba(16, 26, 46, .04);
  }
  h2 { margin: 0 0 6px; font-size: 18px; }
  .hint { margin: 0 0 14px; color: var(--muted); font-size: 13px; }
  button {
    cursor: pointer;
    border: 0;
    border-radius: 8px;
    background: var(--accent);
    color: #fff;
    padding: 9px 15px;
    font-size: 14px;
    font-weight: 600;
  }
  button.secondary { background: #e8eef9; color: var(--accent); }
  button:active { transform: translateY(1px); }
  textarea {
    width: 100%;
    min-height: 250px;
    margin: 10px 0 12px;
    padding: 12px;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: #fbfcfe;
    color: var(--ink);
    font: 12px/1.5 ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace;
    resize: vertical;
  }
  pre {
    margin: 12px 0 0;
    padding: 14px;
    min-height: 54px;
    border-radius: 8px;
    background: #0f1729;
    color: #d6e2f8;
    overflow: auto;
    font: 12px/1.55 ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace;
    white-space: pre-wrap;
    word-break: break-word;
  }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
  th { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .05em; }
  code {
    background: #eef2f9;
    border-radius: 5px;
    padding: 1px 6px;
    font: 12px ui-monospace, SFMono-Regular, Consolas, monospace;
  }
  .mono { font: 12px ui-monospace, SFMono-Regular, Consolas, monospace; }
  footer { margin-top: 20px; color: var(--muted); font-size: 12px; }
</style>
</head>
<body>
<header>
  <div class="wrap">
    <p class="eyebrow">Yubi Challenge Problem 2</p>
    <h1>Illiquid Asset Valuation API</h1>
    <p class="sub">Point estimates, conformal prediction intervals and abstention
    signals for thinly traded fixed-income instruments. This console is fully
    self-contained: no CDN, no build step.</p>
    <div class="row">
      <span id="status" class="pill">checking model status...</span>
      <a href="../">Valuation report</a>
      <a id="openapi" href="openapi.json">OpenAPI schema</a>
    </div>
  </div>
</header>
<main>
  <section class="card">
    <h2>Quick checks</h2>
    <p class="hint">Same-origin requests; the response is shown below.</p>
    <div class="row">
      <button data-get="health">GET /health</button>
      <button class="secondary" data-get="model">GET /model</button>
    </div>
  </section>

  <section class="card">
    <h2>POST /predict</h2>
    <p class="hint">Edit the JSON payload and run a live valuation. Validation
    failures return 422 with a field-level explanation.</p>
    <textarea id="payload" spellcheck="false">{
  "instrument_id": "DEMO-INS-1",
  "issuer_id": "DEMO-ISS-1",
  "rating": "A",
  "sector": "Industrials",
  "total_assets_cr": 5000.0,
  "coupon_rate": 7.5,
  "coupon_frequency": 2,
  "issue_date": "2021-01-15",
  "maturity_date": "2031-01-15",
  "seniority": "SENIOR_UNSECURED",
  "callable": false,
  "putable": false,
  "day_count": "30/360",
  "currency": "INR",
  "as_of": "2025-01-15"
}</textarea>
    <div class="row">
      <button id="run">Run prediction</button>
      <button id="batch" class="secondary">Run as batch</button>
    </div>
    <pre id="out">Select a quick check or run a prediction.</pre>
  </section>

  <section class="card">
    <h2>Endpoints</h2>
    <table>
      <thead><tr><th>Method</th><th>Path</th><th>Purpose</th></tr></thead>
      <tbody>
        <tr><td>GET</td><td><code>/api/health</code></td><td>Readiness and loaded model version</td></tr>
        <tr><td>GET</td><td><code>/api/model</code></td><td>Training, calibration and regime metadata</td></tr>
        <tr><td>POST</td><td><code>/api/predict</code></td><td>OAS, prices, yield, intervals, abstention and drivers</td></tr>
        <tr><td>POST</td><td><code>/api/predict/batch</code></td><td>Batch valuation; order-independent and identical to singles</td></tr>
        <tr><td>GET</td><td><code>/api/openapi.json</code></td><td>Machine-readable OpenAPI 3.1 schema</td></tr>
      </tbody>
    </table>
    <p class="hint" style="margin-top:12px">Short aliases: <code>/health</code>,
    <code>/docs</code>. The report is at <code>/</code>.</p>
  </section>

  <footer>
    Deterministic, CPU-only inference. The API reads a bundled model artifact
    and never writes at request time. Full notes:
    <span class="mono">DEPLOYMENT.md</span> in the repository.
  </footer>
</main>
<script>
(function () {
  var base = location.pathname.replace(/\\/docs\\/?$/, "");
  var out = document.getElementById("out");
  var status = document.getElementById("status");

  function show(value) {
    out.textContent = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  }

  async function call(path, options) {
    try {
      var response = await fetch(base + path, options);
      var text = await response.text();
      var body;
      try { body = JSON.parse(text); } catch (error) { body = text; }
      show({ status: response.status, body: body });
      return body;
    } catch (error) {
      show("Request failed: " + error);
      return null;
    }
  }

  async function refreshHealth() {
    var body = await call("/health");
    if (body && body.status === "ok") {
      status.textContent = "live - model loaded";
      status.className = "pill ok";
    } else {
      status.textContent = "degraded - model unavailable";
      status.className = "pill bad";
    }
  }

  var buttons = document.querySelectorAll("[data-get]");
  for (var i = 0; i < buttons.length; i++) {
    buttons[i].addEventListener("click", function () {
      call("/" + this.getAttribute("data-get"));
    });
  }

  document.getElementById("run").addEventListener("click", function () {
    call("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: document.getElementById("payload").value
    });
  });

  document.getElementById("batch").addEventListener("click", function () {
    var payload = JSON.parse(document.getElementById("payload").value);
    payload.instrument_id = payload.instrument_id + "-B";
    call("/predict/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ requests: [payload] })
    });
  });

  document.getElementById("openapi").setAttribute("href", base + "/openapi.json");
  refreshHealth();
})();
</script>
</body>
</html>
"""
