"""EvalForge dashboard UI: one self-contained HTML file (no server, no CDN,
no dependencies) with run trend, ship gate, parameters, failure explorer
and a human-annotation queue that exports labels as JSON.

Generate:  evalforge dashboard --db runs.db --out dashboard.html
       or: evalforge dashboard --runs run1.json run2.json --out dashboard.html
Serve:     evalforge dashboard --db runs.db --serve 8765
"""
from __future__ import annotations

import html
from pathlib import Path

from .core import RunResult, evaluate_gate, build_review_queue


def _esc(value) -> str:
    return html.escape("" if value is None else str(value))


def _trend_svg(runs: list[RunResult]) -> str:
    if not runs:
        return "<p class='muted'>No runs yet.</p>"
    width, height, pad_x, pad_y = 760, 220, 44, 26
    inner_w, inner_h = width - 2 * pad_x, height - 2 * pad_y
    points = []
    for i, run in enumerate(runs):
        x = pad_x + inner_w * (i / max(len(runs) - 1, 1))
        y = pad_y + inner_h * (1 - run.pass_rate)
        points.append((x, y, run))
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
    area = (f"{pad_x},{pad_y + inner_h} {line} "
            f"{pad_x + inner_w},{pad_y + inner_h}")
    gate_y = pad_y + inner_h * (1 - 0.85)
    grid = ""
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_y + inner_h * (1 - frac)
        grid += (f"<line x1='{pad_x}' y1='{y:.1f}' x2='{pad_x + inner_w}' "
                 f"y2='{y:.1f}' class='grid'/>"
                 f"<text x='{pad_x - 8}' y='{y + 4:.1f}' class='axis' "
                 f"text-anchor='end'>{frac:.0%}</text>")
    dots = ""
    for x, y, run in points:
        dots += (f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4.5' class='dot'>"
                 f"<title>{_esc(run.model or run.name)} — {run.pass_rate:.1%}</title></circle>"
                 f"<text x='{x:.1f}' y='{y - 12:.1f}' class='dotlabel'>"
                 f"{run.pass_rate:.1%}</text>"
                 f"<text x='{x:.1f}' y='{height - 6}' class='axis' text-anchor='middle'>"
                 f"{_esc(run.model or run.name)}</text>")
    return (f"<svg viewBox='0 0 {width} {height}' class='chart' role='img' "
            f"aria-label='Pass rate trend'>{grid}"
            f"<polygon points='{area}' class='area'/>"
            f"<line x1='{pad_x}' y1='{gate_y:.1f}' x2='{pad_x + inner_w}' "
            f"y2='{gate_y:.1f}' class='gateline'/>"
            f"<text x='{pad_x + inner_w}' y='{gate_y - 7:.1f}' class='gatelabel' "
            f"text-anchor='end'>Ship gate · 85%</text>"
            f"<polyline points='{line}' class='trendline'/>{dots}</svg>")


def _delta(current: float, previous: float | None, invert: bool = False,
           fmt: str = "{:+.1%}") -> str:
    if previous is None:
        return "<span class='delta flat'>—</span>"
    diff = current - previous
    good = diff < 0 if invert else diff > 0
    cls = "flat" if abs(diff) < 1e-9 else ("up" if good else "down")
    arrow = "→" if cls == "flat" else ("▲" if diff > 0 else "▼")
    return f"<span class='delta {cls}'>{arrow} {fmt.format(diff)}</span>"


def render_dashboard(runs: list[RunResult], title: str = "EvalForge") -> str:
    """Render the full dashboard HTML for a list of runs (oldest first)."""
    latest = runs[-1] if runs else None
    previous = runs[-2] if len(runs) > 1 else None
    gate = evaluate_gate(latest) if latest else None
    queue = build_review_queue(latest) if latest else []

    def status_pill(run: RunResult) -> str:
        result = evaluate_gate(run)
        cls = "pill-ok" if result.passed else "pill-bad"
        return f"<span class='pill {cls}'>{result.decision}</span>"

    run_rows = "".join(
        f"<tr><td><div class='cell-main'>{_esc(r.model or r.name)}</div>"
        f"<div class='cell-sub'>{_esc(r.name)}</div></td>"
        f"<td>{status_pill(r)}</td>"
        f"<td class='num'>{r.pass_rate:.1%}</td>"
        f"<td class='num'>{r.passed_count} / {r.total}</td>"
        f"<td class='num'>{r.critical_failures}</td>"
        f"<td class='num'>${r.cost_per_pass:.4f}</td>"
        f"<td class='mono muted'>{_esc(r.dataset_fingerprint)}</td></tr>"
        for r in reversed(runs))

    category_bars = ""
    if latest:
        for cat, stats in sorted(latest.by_category.items(),
                                 key=lambda kv: kv[1]["pass_rate"]):
            pct = stats["pass_rate"] * 100
            cls = "ok" if pct >= 85 else ("warn" if pct >= 70 else "bad")
            category_bars += (
                f"<div class='bar-row'><span class='bar-label'>{_esc(cat)}</span>"
                f"<div class='bar'><div class='fill {cls}' style='width:{pct:.0f}%'></div></div>"
                f"<span class='num'>{pct:.0f}%</span>"
                f"<span class='muted num'>{stats['passed']}/{stats['total']}</span></div>")

    taxonomy_bars = ""
    if latest and latest.failure_taxonomy:
        top = max(latest.failure_taxonomy.values())
        for kind, count in latest.failure_taxonomy.items():
            taxonomy_bars += (
                f"<div class='bar-row'><span class='bar-label mono'>{_esc(kind)}</span>"
                f"<div class='bar'><div class='fill bad' "
                f"style='width:{count / top * 100:.0f}%'></div></div>"
                f"<span class='num'>{count}</span><span></span></div>")

    kpi_cards = ""
    if latest:
        p = latest.parameters
        prev_p = previous.parameters if previous else {}
        cards = [
            ("Pass rate", f"{latest.pass_rate:.1%}",
             _delta(latest.pass_rate, previous.pass_rate if previous else None)),
            ("Judge score",
             f"{latest.avg_judge_score:.3f}" if latest.avg_judge_score is not None else "—",
             _delta(latest.avg_judge_score or 0,
                    previous.avg_judge_score if previous else None,
                    fmt="{:+.3f}")),
            ("Critical failures", str(latest.critical_failures),
             _delta(latest.critical_failures,
                    previous.critical_failures if previous else None,
                    invert=True, fmt="{:+.0f}")),
            ("Cost per pass", f"${latest.cost_per_pass:.4f}",
             _delta(latest.cost_per_pass,
                    previous.cost_per_pass if previous else None,
                    invert=True, fmt="{:+.4f}")),
            ("Latency p95", f"{p.get('latency_p95_ms', 0):.0f} ms",
             _delta(p.get("latency_p95_ms", 0), prev_p.get("latency_p95_ms"),
                    invert=True, fmt="{:+.0f} ms")),
            ("Total tokens", f"{p.get('total_tokens', 0):,}",
             _delta(p.get("total_tokens", 0), prev_p.get("total_tokens"),
                    invert=True, fmt="{:+,.0f}")),
        ]
        kpi_cards = "".join(
            f"<div class='kpi'><div class='kpi-label'>{_esc(label)}</div>"
            f"<div class='kpi-row'><span class='kpi-value'>{_esc(value)}</span>{delta}</div>"
            f"<div class='kpi-sub'>vs previous run</div></div>"
            for label, value, delta in cards)

    failure_rows = ""
    if latest:
        for c in latest.cases:
            if c.passed:
                continue
            sev_cls = "pill-bad" if c.severity == "critical" else "pill-warn"
            failure_rows += (
                f"<tr data-search='{_esc((c.case_id + c.category).lower())}'>"
                f"<td class='mono'>{_esc(c.case_id)}</td><td>{_esc(c.category)}</td>"
                f"<td><span class='pill {sev_cls}'>{_esc(c.severity)}</span></td>"
                f"<td class='mono muted'>{_esc(', '.join(c.failure_types))}</td>"
                f"<td class='output'>{_esc(c.output[:240])}</td></tr>")

    queue_items = ""
    for item in queue:
        cid = item["case_id"]
        reasons = ", ".join(item.get("reasons", []))
        queue_items += (
            f"<div class='queue-item'><div class='queue-main'>"
            f"<span class='mono'>{_esc(cid)}</span>"
            f"<span class='pill pill-warn'>{_esc(reasons)}</span>"
            f"<div class='output'>{_esc((item.get('output') or '')[:200])}</div></div>"
            f"<div class='queue-actions'>"
            f"<button class='btn btn-pass' onclick=\"annotate('{_esc(cid)}','pass',this)\">Pass</button>"
            f"<button class='btn btn-fail' onclick=\"annotate('{_esc(cid)}','fail',this)\">Fail</button>"
            f"</div></div>")

    verdict = gate.decision if gate else "NO RUNS"
    verdict_cls = "ship" if gate and gate.passed else "noship"
    reasons = "".join(f"<li>{_esc(r)}</li>" for r in (gate.reasons if gate else []))
    failed_count = latest.total - latest.passed_count if latest else 0

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)} — Evaluation Dashboard</title>
<style>
:root{{--bg:#0b0e14;--surface:#12161f;--surface2:#171c28;--border:#232a3a;
--text:#e8ecf4;--muted:#8b94a7;--accent:#6366f1;--accent2:#818cf8;
--ok:#34d399;--warn:#fbbf24;--bad:#f87171;--radius:14px}}
*{{box-sizing:border-box}}
body{{margin:0;background:radial-gradient(1200px 500px at 70% -10%,#1b2140 0%,var(--bg) 55%);
color:var(--text);font-family:Inter,-apple-system,'Segoe UI',Roboto,Helvetica,sans-serif;
-webkit-font-smoothing:antialiased}}
.wrap{{max-width:1140px;margin:0 auto;padding:0 24px 48px}}
nav{{display:flex;align-items:center;justify-content:space-between;padding:18px 0;
border-bottom:1px solid var(--border)}}
.brand{{display:flex;align-items:center;gap:11px;font-weight:700;font-size:17px;letter-spacing:-.01em}}
.logo{{width:32px;height:32px;border-radius:9px;background:linear-gradient(135deg,var(--accent),#a855f7);
display:grid;place-items:center;font-size:16px}}
.nav-meta{{color:var(--muted);font-size:13px}}
.hero{{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;
flex-wrap:wrap;padding:30px 0 6px}}
.eyebrow{{color:var(--accent2);font-size:12px;font-weight:700;letter-spacing:.14em;text-transform:uppercase}}
h1{{font-size:30px;margin:6px 0 4px;letter-spacing:-.02em}}
.subtitle{{color:var(--muted);font-size:14px}}
.verdict-box{{text-align:right}}
.verdict{{display:inline-block;font-size:15px;font-weight:800;letter-spacing:.08em;
padding:9px 20px;border-radius:999px;border:1.5px solid}}
.verdict.ship{{color:var(--ok);border-color:var(--ok);background:rgba(52,211,153,.08)}}
.verdict.noship{{color:var(--bad);border-color:var(--bad);background:rgba(248,113,113,.08)}}
.reasons{{list-style:none;margin:10px 0 0;padding:0;color:var(--muted);font-size:13px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:14px;margin:24px 0}}
.kpi{{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:16px 18px}}
.kpi-label{{color:var(--muted);font-size:11.5px;font-weight:700;letter-spacing:.09em;text-transform:uppercase}}
.kpi-row{{display:flex;align-items:baseline;gap:9px;margin-top:7px}}
.kpi-value{{font-size:26px;font-weight:750;letter-spacing:-.02em}}
.kpi-sub{{color:var(--muted);font-size:11.5px;margin-top:3px}}
.delta{{font-size:12px;font-weight:700}}.delta.up{{color:var(--ok)}}
.delta.down{{color:var(--bad)}}.delta.flat{{color:var(--muted)}}
.grid{{display:grid;grid-template-columns:1.7fr 1fr;gap:14px}}
@media(max-width:860px){{.grid{{grid-template-columns:1fr}}}}
.panel{{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
padding:20px 22px;margin-bottom:14px}}
.panel h2{{font-size:14.5px;margin:0 0 4px;letter-spacing:-.01em}}
.panel .hint{{color:var(--muted);font-size:12.5px;margin:0 0 14px}}
.chart{{width:100%;height:auto}}
.grid line,.grid{{stroke:var(--border);stroke-width:1}}
.axis{{fill:var(--muted);font-size:11px}}
.area{{fill:rgba(99,102,241,.14)}}
.trendline{{fill:none;stroke:var(--accent2);stroke-width:2.5;stroke-linejoin:round}}
.dot{{fill:var(--bg);stroke:var(--accent2);stroke-width:2.5}}
.dotlabel{{fill:var(--text);font-size:12px;font-weight:700;text-anchor:middle}}
.gateline{{stroke:var(--ok);stroke-dasharray:5 5;opacity:.55}}
.gatelabel{{fill:var(--ok);font-size:11px;font-weight:600}}
.bar-row{{display:grid;grid-template-columns:118px 1fr 46px 44px;gap:12px;align-items:center;margin:11px 0;font-size:13.5px}}
.bar-label{{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.bar{{background:#1e2536;border-radius:999px;height:8px;overflow:hidden}}
.fill{{height:100%;border-radius:999px}}
.fill.ok{{background:var(--ok)}}.fill.warn{{background:var(--warn)}}.fill.bad{{background:var(--bad)}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}
th{{text-align:left;color:var(--muted);font-size:11px;font-weight:700;letter-spacing:.08em;
text-transform:uppercase;padding:10px 12px;border-bottom:1px solid var(--border)}}
td{{padding:12px;border-bottom:1px solid #1b2130;vertical-align:top}}
tr:last-child td{{border-bottom:none}}
tbody tr:hover{{background:var(--surface2)}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}
.mono{{font-family:ui-monospace,'SF Mono',Menlo,monospace;font-size:12.5px}}
.muted{{color:var(--muted)}}.cell-main{{font-weight:650}}.cell-sub{{color:var(--muted);font-size:12px}}
.pill{{display:inline-block;font-size:11px;font-weight:750;letter-spacing:.05em;
padding:3px 10px;border-radius:999px}}
.pill-ok{{color:var(--ok);background:rgba(52,211,153,.12)}}
.pill-bad{{color:var(--bad);background:rgba(248,113,113,.12)}}
.pill-warn{{color:var(--warn);background:rgba(251,191,36,.12)}}
.output{{color:var(--muted);max-width:400px;line-height:1.45}}
.search{{width:100%;background:var(--bg);color:var(--text);border:1px solid var(--border);
border-radius:10px;padding:10px 14px;font-size:13.5px;margin-bottom:6px;outline:none}}
.search:focus{{border-color:var(--accent)}}
.queue-item{{display:flex;justify-content:space-between;gap:16px;align-items:flex-start;
padding:14px 0;border-bottom:1px solid #1b2130}}
.queue-item:last-of-type{{border-bottom:none}}
.queue-main{{display:flex;flex-direction:column;gap:6px;align-items:flex-start}}
.queue-actions{{display:flex;gap:8px;flex-shrink:0}}
.btn{{background:var(--surface2);color:var(--text);border:1px solid var(--border);
border-radius:9px;padding:7px 16px;font-size:13px;font-weight:600;cursor:pointer;transition:.15s}}
.btn:hover{{border-color:var(--accent2)}}
.btn-pass.picked{{background:var(--ok);border-color:var(--ok);color:#06281c}}
.btn-fail.picked{{background:var(--bad);border-color:var(--bad);color:#2b0d0d}}
.btn-primary{{background:var(--accent);border-color:var(--accent);color:#fff}}
footer{{color:var(--muted);font-size:12px;text-align:center;padding-top:18px}}
</style></head><body><div class="wrap">
<nav><div class="brand"><span class="logo">⚒</span>{_esc(title)}
<span class="muted" style="font-weight:500">Evaluation Dashboard</span></div>
<div class="nav-meta">Dataset <span class="mono">{_esc(latest.dataset_fingerprint if latest else '—')}</span>
· {len(runs)} run{'s' if len(runs) != 1 else ''}</div></nav>

<section class="hero"><div>
<div class="eyebrow">Latest evaluation</div>
<h1>{_esc(latest.model if latest else 'No runs yet')}</h1>
<div class="subtitle">{_esc(latest.name if latest else '')} ·
{latest.passed_count if latest else 0} of {latest.total if latest else 0} cases passed ·
{failed_count} failure{'s' if failed_count != 1 else ''}</div></div>
<div class="verdict-box"><span class="verdict {verdict_cls}">{verdict}</span>
<ul class="reasons">{reasons}</ul></div></section>

<section class="kpis">{kpi_cards}</section>

<div class="grid">
<section class="panel"><h2>Pass-rate trend</h2>
<p class="hint">Across recorded runs, against the 85% ship gate.</p>
{_trend_svg(runs)}</section>
<section class="panel"><h2>Category performance</h2>
<p class="hint">Latest run, weakest first.</p>
{category_bars or '<p class="muted">No data.</p>'}
<h2 style="margin-top:22px">Failure taxonomy</h2>
<p class="hint">Why cases failed.</p>
{taxonomy_bars or '<p class="muted">No failures.</p>'}</section>
</div>

<section class="panel"><h2>Run history</h2>
<p class="hint">Every recorded evaluation, newest first.</p>
<table><thead><tr><th>Model</th><th>Gate</th><th class="num">Pass rate</th>
<th class="num">Passed</th><th class="num">Critical</th><th class="num">Cost / pass</th>
<th>Dataset</th></tr></thead><tbody>{run_rows}</tbody></table></section>

<section class="panel"><h2>Failure explorer</h2>
<p class="hint">{failed_count} failing case{'s' if failed_count != 1 else ''} in the latest run.</p>
<input class="search" placeholder="Search case or category…" oninput="filterFailures(this.value)">
<table id="failures"><thead><tr><th>Case</th><th>Category</th><th>Severity</th>
<th>Failure type</th><th>Model output</th></tr></thead>
<tbody>{failure_rows or '<tr><td colspan="5" class="muted">No failures in the latest run.</td></tr>'}</tbody></table></section>

<section class="panel"><h2>Human annotation queue</h2>
<p class="hint">Cases the judge flagged for human review. Labels export as JSON
and feed judge calibration (<span class="mono">evalforge calibrate</span>).</p>
{queue_items or '<p class="muted">Queue is empty — nothing needs human review.</p>'}
<p style="margin-top:16px"><button class="btn btn-primary" onclick="exportLabels()">Export labels JSON</button>
<span id="label-count" class="muted" style="margin-left:10px"></span></p></section>

<footer>Generated by EvalForge · self-contained report, no tracking ·
synthetic/demo data is labelled in its dataset</footer>
</div>
<script>
const labels = {{}};
function annotate(caseId, label, btn) {{
  labels[caseId] = label;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('picked'));
  btn.classList.add('picked');
  document.getElementById('label-count').textContent =
    Object.keys(labels).length + ' case(s) labelled';
}}
function exportLabels() {{
  const blob = new Blob([JSON.stringify(labels, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'human-labels.json'; a.click();
}}
function filterFailures(q) {{
  q = q.trim().toLowerCase();
  document.querySelectorAll('#failures tbody tr[data-search]').forEach(row => {{
    row.style.display = row.dataset.search.includes(q) ||
      row.textContent.toLowerCase().includes(q) ? '' : 'none';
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
