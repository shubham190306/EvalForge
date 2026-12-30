"""EvalForge dashboard UI: one self-contained HTML file (no server, no CDN,
no dependencies) with run trend, ship gate, parameters, failure explorer
and a human-annotation queue that exports labels as JSON.

Generate:  evalforge dashboard --db runs.db --out dashboard.html
       or: evalforge dashboard --runs run1.json run2.json --out dashboard.html
Serve:     evalforge dashboard --db runs.db --serve 8765
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from .core import RunResult, evaluate_gate, build_review_queue


def _esc(value) -> str:
    return html.escape("" if value is None else str(value))


def _trend_svg(runs: list[RunResult]) -> str:
    if not runs:
        return "<p class='muted'>No runs yet.</p>"
    width, height, pad = 720, 180, 28
    points = []
    for i, run in enumerate(runs):
        x = pad + (width - 2 * pad) * (i / max(len(runs) - 1, 1))
        y = height - pad - (height - 2 * pad) * run.pass_rate
        points.append((x, y, run))
    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
    gate_y = height - pad - (height - 2 * pad) * 0.85
    dots = "".join(
        f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5' class='dot'>"
        f"<title>{_esc(r.model or r.name)}: {r.pass_rate:.1%}</title></circle>"
        f"<text x='{x:.1f}' y='{y - 12:.1f}' class='dotlabel'>{r.pass_rate:.0%}</text>"
        for x, y, r in points)
    return (f"<svg viewBox='0 0 {width} {height}' class='chart'>"
            f"<line x1='{pad}' y1='{gate_y:.1f}' x2='{width - pad}' y2='{gate_y:.1f}' class='gateline'/>"
            f"<text x='{width - pad}' y='{gate_y - 6:.1f}' class='dotlabel' text-anchor='end'>ship gate 85%</text>"
            f"<polyline points='{polyline}' class='trendline'/>{dots}</svg>")


def render_dashboard(runs: list[RunResult], title: str = "EvalForge") -> str:
    """Render the full dashboard HTML for a list of runs (oldest first)."""
    latest = runs[-1] if runs else None
    gate = evaluate_gate(latest) if latest else None
    queue = build_review_queue(latest) if latest else []

    run_rows = "".join(
        f"<tr><td>{_esc(r.name)}</td><td>{_esc(r.model)}</td>"
        f"<td class='num'>{r.pass_rate:.1%}</td><td class='num'>{r.passed_count}/{r.total}</td>"
        f"<td class='num'>{r.critical_failures}</td>"
        f"<td class='num'>${r.cost_per_pass:.4f}</td>"
        f"<td class='mono'>{_esc(r.dataset_fingerprint)}</td></tr>"
        for r in reversed(runs))

    category_bars = ""
    if latest:
        for cat, stats in sorted(latest.by_category.items()):
            pct = stats["pass_rate"] * 100
            cls = "ok" if pct >= 85 else ("warn" if pct >= 70 else "bad")
            category_bars += (
                f"<div class='bar-row'><span>{_esc(cat)}</span>"
                f"<div class='bar'><div class='fill {cls}' style='width:{pct:.0f}%'></div></div>"
                f"<span class='num'>{pct:.0f}%</span></div>")

    param_cards = ""
    if latest:
        p = latest.parameters
        cards = [("Pass rate", f"{latest.pass_rate:.1%}"),
                 ("Judge score", f"{latest.avg_judge_score:.3f}" if latest.avg_judge_score is not None else "—"),
                 ("Critical failures", latest.critical_failures),
                 ("Cost / pass", f"${latest.cost_per_pass:.4f}"),
                 ("Latency p95", f"{p.get('latency_p95_ms', 0):.0f} ms"),
                 ("Tokens", p.get("total_tokens", "—")),
                 ("Refusal rate", f"{p.get('refusal_rate', 0):.1%}"),
                 ("Citation rate", f"{p.get('citation_rate', 0):.1%}")]
        param_cards = "".join(
            f"<div class='card'><div class='card-label'>{_esc(k)}</div>"
            f"<div class='card-value'>{_esc(v)}</div></div>" for k, v in cards)

    failure_rows = ""
    if latest:
        for c in latest.cases:
            if c.passed:
                continue
            failure_rows += (
                f"<tr data-cat='{_esc(c.category)}'><td class='mono'>{_esc(c.case_id)}</td>"
                f"<td>{_esc(c.category)}</td><td>{_esc(c.severity)}</td>"
                f"<td>{_esc(', '.join(c.failure_types))}</td>"
                f"<td class='output'>{_esc(c.output[:220])}</td></tr>")

    queue_items = ""
    for item in queue:
        cid = item["case_id"] if isinstance(item, dict) else str(item)
        reason = ", ".join(item.get("reasons", [])) if isinstance(item, dict) else ""
        queue_items += (
            f"<div class='queue-item' data-case='{_esc(cid)}'>"
            f"<div><span class='mono'>{_esc(cid)}</span> "
            f"<span class='muted'>{_esc(reason)}</span></div>"
            f"<div class='queue-actions'>"
            f"<button onclick=\"annotate('{_esc(cid)}','pass',this)\">Pass</button>"
            f"<button onclick=\"annotate('{_esc(cid)}','fail',this)\">Fail</button>"
            f"</div></div>")

    verdict = gate.decision if gate else "NO RUNS"
    verdict_cls = "ship" if gate and gate.passed else "noship"
    reasons = "".join(f"<li>{_esc(r)}</li>" for r in (gate.reasons if gate else []))

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)} dashboard</title>
<style>
:root{{--bg:#0d1117;--surface:#161b22;--border:#30363d;--text:#e6edf3;--muted:#8b949e;
--accent:#d4a24e;--ok:#3fb950;--warn:#d29922;--bad:#f85149}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);
font-family:-apple-system,'Segoe UI',Roboto,sans-serif;padding:28px;max-width:1080px;margin:auto}}
h1{{font-size:26px;margin:0}}h2{{font-size:16px;margin:28px 0 12px;color:var(--accent)}}
.muted{{color:var(--muted)}}.mono{{font-family:ui-monospace,monospace;font-size:12px}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}
header{{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}}
.verdict{{font-size:20px;font-weight:800;padding:10px 22px;border-radius:999px;border:2px solid}}
.verdict.ship{{color:var(--ok);border-color:var(--ok)}}
.verdict.noship{{color:var(--bad);border-color:var(--bad)}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px;margin-top:18px}}
.card{{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px}}
.card-label{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}}
.card-value{{font-size:22px;font-weight:700;margin-top:4px}}
.panel{{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px}}
.chart{{width:100%;height:auto}}.trendline{{fill:none;stroke:var(--accent);stroke-width:2.5}}
.dot{{fill:var(--accent)}}.dotlabel{{fill:var(--muted);font-size:12px;text-anchor:middle}}
.gateline{{stroke:var(--ok);stroke-dasharray:5 5;opacity:.6}}
.bar-row{{display:grid;grid-template-columns:130px 1fr 52px;gap:12px;align-items:center;margin:8px 0}}
.bar{{background:#21262d;border-radius:999px;height:10px;overflow:hidden}}
.fill{{height:100%}}.fill.ok{{background:var(--ok)}}.fill.warn{{background:var(--warn)}}.fill.bad{{background:var(--bad)}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--border);vertical-align:top}}
th{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}}
.output{{color:var(--muted);max-width:380px}}
input,select{{background:#0d1117;color:var(--text);border:1px solid var(--border);
border-radius:8px;padding:8px 12px;margin-bottom:12px}}
button{{background:#21262d;color:var(--text);border:1px solid var(--border);border-radius:8px;
padding:6px 14px;cursor:pointer}}button:hover{{border-color:var(--accent)}}
button.picked{{background:var(--accent);color:#0d1117;font-weight:700}}
.queue-item{{display:flex;justify-content:space-between;align-items:center;gap:12px;
padding:10px 0;border-bottom:1px solid var(--border)}}
footer{{color:var(--muted);font-size:12px;margin-top:32px}}
</style></head><body>
<header><div><h1>⚒️ {_esc(title)}</h1>
<div class="muted">AI evaluation dashboard · latest run: {_esc(latest.name if latest else '—')}
· model {_esc(latest.model if latest else '—')}</div></div>
<div class="verdict {verdict_cls}">{verdict}</div></header>
<ul class="muted">{reasons}</ul>
<div class="cards">{param_cards}</div>

<h2>Pass-rate trend</h2><div class="panel">{_trend_svg(runs)}</div>

<h2>Categories (latest run)</h2><div class="panel">{category_bars or '<p class="muted">No data.</p>'}</div>

<h2>Run history</h2><div class="panel"><table>
<tr><th>Run</th><th>Model</th><th class="num">Pass rate</th><th class="num">Passed</th>
<th class="num">Critical</th><th class="num">Cost/pass</th><th>Dataset</th></tr>
{run_rows}</table></div>

<h2>Failures (latest run)</h2><div class="panel">
<input id="filter" placeholder="Filter failures…" oninput="filterFailures(this.value)">
<table id="failures"><tr><th>Case</th><th>Category</th><th>Severity</th><th>Failure</th><th>Output</th></tr>
{failure_rows or '<tr><td colspan="5" class="muted">No failures 🎉</td></tr>'}</table></div>

<h2>Human annotation queue</h2><div class="panel">
<p class="muted">Label queued cases, then export — labels feed judge calibration
(<span class="mono">evalforge calibrate</span>).</p>
{queue_items or '<p class="muted">Queue empty.</p>'}
<p><button onclick="exportLabels()">Export labels JSON</button>
<span id="label-count" class="muted"></span></p></div>

<footer>Generated by EvalForge · self-contained file, no server or tracking ·
synthetic/demo data is labelled in its dataset.</footer>
<script>
const labels = {{}};
function annotate(caseId, label, btn) {{
  labels[caseId] = label;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('picked'));
  btn.classList.add('picked');
  document.getElementById('label-count').textContent =
    Object.keys(labels).length + ' labelled';
}}
function exportLabels() {{
  const blob = new Blob([JSON.stringify(labels, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'human-labels.json'; a.click();
}}
function filterFailures(q) {{
  q = q.toLowerCase();
  document.querySelectorAll('#failures tr[data-cat]').forEach(row => {{
    row.style.display = row.textContent.toLowerCase().includes(q) ? '' : 'none';
  }});
}}
</script></body></html>"""


def write_dashboard(runs: list[RunResult], path: str | Path,
                    title: str = "EvalForge") -> Path:
    out = Path(path)
    out.write_text(render_dashboard(runs, title=title), encoding="utf-8")
    return out


def serve_dashboard(runs: list[RunResult], port: int = 8765) -> None:
    """Serve the dashboard locally with the stdlib HTTP server."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    page = render_dashboard(runs).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *args):
            pass

    print(f"EvalForge dashboard at http://localhost:{port} (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
