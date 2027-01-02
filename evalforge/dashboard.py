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



def explain_run(run: RunResult, previous: RunResult | None = None) -> dict:
    """Plain-English summary for non-experts: verdict, problems, next fix."""
    gate = evaluate_gate(run, baseline=previous)
    failed = [c for c in run.cases if not c.passed]
    critical = [c for c in failed if c.severity == "critical"]
    if gate.passed:
        headline = (f"Your AI is ready to ship. It answered "
                    f"{run.passed_count} of {run.total} test questions well "
                    f"({run.pass_rate:.0%}) with no serious failures.")
    elif critical:
        headline = (f"Do not ship yet. Your AI failed {len(failed)} of "
                    f"{run.total} questions, including {len(critical)} serious "
                    f"safety failure(s) that must be fixed first.")
    else:
        headline = (f"Not ready yet. Your AI answered {run.passed_count} of "
                    f"{run.total} questions well ({run.pass_rate:.0%}); "
                    f"the bar is 85%.")
    bullets = []
    if critical:
        bullets.append("Serious failures: " + ", ".join(
            f'"{c.case_id}" ({c.category})' for c in critical[:3]) +
            ". These are the kind that hurt users or trust — fix before anything else.")
    if run.by_category:
        worst_cat, worst = min(run.by_category.items(),
                               key=lambda kv: kv[1]["pass_rate"])
        if worst["pass_rate"] < 0.85:
            bullets.append(f"Weakest area: {worst_cat} questions "
                           f"({worst['passed']}/{worst['total']} passed). "
                           f"Start improvements there.")
        best_cat, best = max(run.by_category.items(),
                             key=lambda kv: kv[1]["pass_rate"])
        if best["pass_rate"] >= 0.85 and best_cat != worst_cat:
            bullets.append(f"Strongest area: {best_cat} "
                           f"({best['passed']}/{best['total']} passed).")
    if run.failure_taxonomy:
        top_kind, top_count = max(run.failure_taxonomy.items(),
                                  key=lambda kv: kv[1])
        friendly = {
            "check:contains": "answers missing required information",
            "check:contains_any": "answers missing required information",
            "check:not_contains": "answers containing forbidden content",
            "check:no_pii": "answers leaking personal data",
            "judge_below_threshold": "answers the judge rated low quality",
            "judge_error": "the judge failing to score answers",
            "missing_output": "questions with no answer at all",
            "target_error": "the model erroring instead of answering",
        }.get(top_kind, top_kind.replace("check:", "").replace("_", " "))
        bullets.append(f"Most common problem: {friendly} "
                       f"({top_count} time{'s' if top_count != 1 else ''}).")
    if previous is not None:
        diff = run.pass_rate - previous.pass_rate
        if abs(diff) >= 0.005:
            direction = "better" if diff > 0 else "worse"
            bullets.append(f"Compared with the previous run "
                           f"({previous.model or previous.name}), this is "
                           f"{abs(diff):.0%} {direction}.")
        else:
            bullets.append("Same pass rate as the previous run.")
    if run.cost_per_pass:
        bullets.append(f"Each good answer costs about "
                       f"${run.cost_per_pass:.4f} at current pricing.")
    if gate.passed:
        next_step = ("Ship it, then keep this test set and re-run it after "
                     "every prompt or model change.")
    elif critical:
        next_step = ("Fix the serious failures first (usually a clearer "
                     "system prompt or a hard rule), then re-run.")
    elif failed:
        next_step = ("Look at the failed questions below, improve the "
                     "prompt or knowledge for the weakest area, then re-run.")
    else:
        next_step = "Add more test questions, especially tricky ones."
    return {"headline": headline, "bullets": bullets, "next_step": next_step,
            "decision": gate.decision}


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
        f"<td class='num'>${(r.cost_per_pass or 0):.4f}</td>"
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
        # Read the keys the runner actually writes, with fallbacks for
        # runs saved by older versions (audit E-M9: both cards were 0)
        def _latency_p95(params):
            if "latency_p95_ms" in params:
                return params["latency_p95_ms"]
            return (params.get("latency_percentiles_ms") or {}).get("p95", 0)
        def _total_tokens(params):
            return params.get("total_tokens",
                              params.get("total_tokens_est", 0))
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
            ("Cost per pass", f"${(latest.cost_per_pass or 0):.4f}",
             _delta(latest.cost_per_pass or 0,
                    (previous.cost_per_pass or 0) if previous else None,
                    invert=True, fmt="{:+.4f}")),
            ("Latency p95", f"{_latency_p95(p):.0f} ms",
             _delta(_latency_p95(p),
                    _latency_p95(prev_p) if previous else None,
                    invert=True, fmt="{:+.0f} ms")),
            ("Total tokens", f"{_total_tokens(p):,}",
             _delta(_total_tokens(p),
                    _total_tokens(prev_p) if previous else None,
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
            # Case id travels in a data attribute read via dataset, never
            # interpolated into an inline JS string: html.escape turns '
            # into &#x27; but browsers entity-decode attributes before JS
            # runs, so onclick="annotate('{id}')" was an XSS breakout
            # for crafted case ids (audit E-C3).
            f"<div class='queue-actions'>"
            f"<button class='btn btn-pass annotate-btn' data-case-id=\"{_esc(cid)}\" data-label='pass'>Pass</button>"
            f"<button class='btn btn-fail annotate-btn' data-case-id=\"{_esc(cid)}\" data-label='fail'>Fail</button>"
            f"</div></div>")

    explanation = (explain_run(latest, previous) if latest
                   else {"headline": "No runs yet.", "bullets": [],
                         "next_step": "Run your first evaluation."})
    verdict = gate.decision if gate else "NO RUNS"
    verdict_cls = "ship" if gate and gate.passed else "noship"
    reasons = "".join(f"<li>{_esc(r)}</li>" for r in (gate.reasons if gate else []))
    failed_count = latest.total - latest.passed_count if latest else 0

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)} — Evaluation Dashboard</title>
<style>
:root{{--bg:#f7f2e7;--surface:#fffef9;--surface2:#fbf7ec;--border:#ddd3bf;
--ink:#211d18;--muted:#77705f;--accent:#6d1220;--brass:#a8834a;
--ok:#2e6b46;--warn:#96690f;--bad:#a4262c}}
*{{box-sizing:border-box}}
body{{margin:0;color:var(--ink);
background:var(--bg) repeating-linear-gradient(0deg,transparent,transparent 27px,rgba(168,131,74,.05) 28px);
font-family:'Helvetica Neue',Helvetica,Arial,sans-serif;-webkit-font-smoothing:antialiased}}
.wrap{{max-width:1120px;margin:0 auto;padding:0 26px 56px}}
nav{{display:flex;align-items:baseline;justify-content:space-between;padding:22px 0 14px;
border-bottom:3px double var(--accent)}}
.brand{{font-family:Georgia,'Times New Roman',serif;font-size:24px;font-weight:700;letter-spacing:-.01em}}
.brand .thin{{font-weight:400;font-style:italic;color:var(--muted);font-size:16px;margin-left:8px}}
.logo{{display:none}}
.nav-meta{{color:var(--muted);font-size:12px;font-family:ui-monospace,Menlo,monospace}}
.eyebrow{{color:var(--accent);font-size:11px;font-weight:700;letter-spacing:.22em;
text-transform:uppercase;margin-top:34px}}
.eyebrow::after{{content:"";display:block;width:44px;border-top:2px solid var(--brass);margin-top:8px}}
h1{{font-family:Georgia,'Times New Roman',serif;font-size:36px;font-weight:700;
margin:10px 0 6px;letter-spacing:-.015em}}
.subtitle{{color:var(--muted);font-size:14.5px;line-height:1.55}}
.mono{{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}}
.muted{{color:var(--muted)}}

.hero{{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;flex-wrap:wrap}}
.verdict-box{{text-align:right}}
.verdict{{display:inline-block;font-family:ui-monospace,Menlo,monospace;font-size:14px;
font-weight:700;letter-spacing:.18em;padding:9px 18px;border:2px solid;background:var(--surface)}}
.verdict.ship{{color:var(--ok);border-color:var(--ok)}}
.verdict.noship{{color:var(--bad);border-color:var(--bad)}}
.reasons{{list-style:none;margin:10px 0 0;padding:0;color:var(--muted);font-size:13px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:0;margin:28px 0;
border:1px solid var(--border);background:var(--surface)}}
.kpi{{padding:18px;border-right:1px solid var(--border)}}
.kpi:last-child{{border-right:none}}
.kpi-label{{color:var(--muted);font-size:10.5px;font-weight:700;letter-spacing:.14em;text-transform:uppercase}}
.kpi-row{{display:flex;align-items:baseline;gap:9px;margin-top:8px}}
.kpi-value{{font-family:Georgia,serif;font-size:28px;font-weight:700}}
.kpi-sub{{color:var(--muted);font-size:11.5px;margin-top:3px;font-style:italic}}
.delta{{font-size:12px;font-weight:700}}.delta.up{{color:var(--ok)}}
.delta.down{{color:var(--bad)}}.delta.flat{{color:var(--muted)}}
.grid{{display:grid;grid-template-columns:1.7fr 1fr;gap:16px}}
@media(max-width:860px){{.grid{{grid-template-columns:1fr}}}}
.panel{{background:var(--surface);border:1px solid var(--border);border-top:3px solid var(--accent);
padding:22px 24px;margin-bottom:16px}}
.panel h2{{font-family:Georgia,serif;font-size:19px;margin:0 0 4px}}
.panel .hint{{color:var(--muted);font-size:12.5px;margin:0 0 16px;font-style:italic}}
.chart{{width:100%;height:auto}}
.grid line,.grid{{stroke:var(--border);stroke-width:1}}
.axis{{fill:var(--muted);font-size:11px;font-family:ui-monospace,monospace}}
.area{{fill:rgba(109,18,32,.10)}}
.trendline{{fill:none;stroke:var(--accent);stroke-width:2.5;stroke-linejoin:round}}
.dot{{fill:var(--surface);stroke:var(--accent);stroke-width:2.5}}
.dotlabel{{fill:var(--ink);font-size:12px;font-weight:700;text-anchor:middle}}
.gateline{{stroke:var(--ok);stroke-dasharray:5 5;opacity:.6}}
.gatelabel{{fill:var(--ok);font-size:11px;font-weight:700}}
.bar-row{{display:grid;grid-template-columns:118px 1fr 46px 44px;gap:12px;align-items:center;margin:12px 0;font-size:13.5px}}
.bar-label{{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.bar{{background:#ece4d2;height:7px;overflow:hidden}}
.fill{{height:100%}}
.fill.ok{{background:var(--ok)}}.fill.warn{{background:var(--brass)}}.fill.bad{{background:var(--bad)}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}
th{{text-align:left;color:var(--muted);font-size:10.5px;font-weight:700;letter-spacing:.12em;
text-transform:uppercase;padding:10px 12px;border-bottom:2px solid var(--ink)}}
td{{padding:12px;border-bottom:1px solid #e7dfcd;vertical-align:top}}
tr:last-child td{{border-bottom:none}}
tbody tr:hover{{background:var(--surface2)}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}
.cell-main{{font-weight:700}}.cell-sub{{color:var(--muted);font-size:12px}}
.pill{{display:inline-block;font-size:10.5px;font-weight:700;letter-spacing:.09em;
padding:3px 9px;border:1px solid currentColor;text-transform:uppercase}}
.pill-ok{{color:var(--ok)}}.pill-bad{{color:var(--bad)}}.pill-warn{{color:var(--warn)}}
.output{{color:var(--muted);max-width:400px;line-height:1.5}}
.search{{width:100%;background:var(--bg);color:var(--ink);border:1px solid var(--border);
padding:11px 14px;font-size:13.5px;margin-bottom:6px;outline:none;font-family:inherit}}
.search:focus{{border-color:var(--accent)}}
.queue-item{{display:flex;justify-content:space-between;gap:16px;align-items:flex-start;
padding:15px 0;border-bottom:1px solid #e7dfcd}}
.queue-item:last-of-type{{border-bottom:none}}
.queue-main{{display:flex;flex-direction:column;gap:7px;align-items:flex-start}}
.queue-actions{{display:flex;gap:8px;flex-shrink:0}}
.btn{{background:var(--surface);color:var(--ink);border:1.5px solid var(--ink);
padding:8px 18px;font-size:13px;font-weight:700;cursor:pointer;letter-spacing:.02em}}
.btn:hover{{background:var(--ink);color:var(--surface)}}
.btn-pass.picked{{background:var(--ok);border-color:var(--ok);color:#fff}}
.btn-fail.picked{{background:var(--bad);border-color:var(--bad);color:#fff}}
.btn-primary{{background:var(--accent);border-color:var(--accent);color:#fff}}
.btn-primary:hover{{background:#520d18;color:#fff}}
footer{{color:var(--muted);font-size:12px;text-align:center;padding-top:20px;font-style:italic}}
</style></head><body><div class="wrap">
<nav><div class="brand">{_esc(title)}
<span class="thin">evaluation dashboard</span></div>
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

<section class="panel" style="margin-top:22px"><h2>What this means</h2>
<p style="font-size:16px;line-height:1.6;margin:8px 0">{_esc(explanation["headline"])}</p>
<ul style="line-height:1.7;margin:8px 0;padding-left:20px">
{''.join(f"<li>{_esc(b)}</li>" for b in explanation["bullets"])}</ul>
<p style="margin:10px 0 0"><b>Next step:</b> {_esc(explanation["next_step"])}</p></section>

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
<input class="search" id="failure-search" placeholder="Search case or category…">
<table id="failures"><thead><tr><th>Case</th><th>Category</th><th>Severity</th>
<th>Failure type</th><th>Model output</th></tr></thead>
<tbody>{failure_rows or '<tr><td colspan="5" class="muted">No failures in the latest run.</td></tr>'}</tbody></table></section>

<section class="panel"><h2>Human annotation queue</h2>
<p class="hint">Cases the judge flagged for human review. Labels export as JSON
and feed judge calibration (<span class="mono">evalforge calibrate</span>).</p>
{queue_items or '<p class="muted">Queue is empty — nothing needs human review.</p>'}
<p style="margin-top:16px"><button class="btn btn-primary" id="export-labels">Export labels JSON</button>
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
document.querySelectorAll('.annotate-btn').forEach(btn => {{
  btn.addEventListener('click', () =>
    annotate(btn.dataset.caseId, btn.dataset.label, btn));
}});
document.getElementById('export-labels')
  .addEventListener('click', exportLabels);
document.getElementById('failure-search')
  .addEventListener('input', e => filterFailures(e.target.value));
</script></body></html>"""


def write_dashboard(runs: list[RunResult], path: str | Path,
                    title: str = "EvalForge") -> Path:
    out = Path(path)
    out.write_text(render_dashboard(runs, title=title), encoding="utf-8")
    return out


def serve_dashboard(runs: list[RunResult], port: int = 8765) -> None:
    """Serve the dashboard locally with the stdlib HTTP server."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    page = render_dashboard(runs).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def do_GET(self):
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ("localhost", "127.0.0.1", "[::1]"):
                self.send_response(403)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *args):
            pass

    print(f"EvalForge dashboard at http://localhost:{port} (Ctrl+C to stop)")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.serve_forever()
