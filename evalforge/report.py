"""Markdown + self-contained HTML reports for an eval run."""
from __future__ import annotations

import html
from typing import Optional

from .core import RunResult, GateResult


def _pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{x:.1%}"


def _md(text) -> str:
    """Escape user-controlled text for Markdown tables/lists so pipes
    and newlines in names/categories cannot inject table rows (E-m6)."""
    return (str(text).replace("\\", "\\\\").replace("|", "\\|")
            .replace("`", "'").replace("\r", " ").replace("\n", " "))


def markdown_report(run: RunResult, gate: Optional[GateResult] = None,
                    comparison: Optional[dict] = None) -> str:
    lines = [f"# Eval report — {_md(run.name)}", "",
             f"- Model: `{_md(run.model or 'unspecified')}` · Dataset: `{run.dataset_fingerprint}`",
             f"- **Pass rate: {_pct(run.pass_rate)}** ({run.passed_count}/{run.total})"
             f" · Avg judge score: {run.avg_judge_score if run.avg_judge_score is not None else '—'}"
             f" · Critical failures: {run.critical_failures}",
             f"- Total cost: ${run.total_cost:.4f} · Cost/pass: "
             f"{('$%.4f' % run.cost_per_pass) if run.cost_per_pass is not None else '—'}"
             f" · Avg latency: {run.avg_latency_ms:.0f} ms", ""]
    if gate:
        lines += [f"## Ship gate: {gate.decision}", ""]
        lines += [f"- {_md(r)}" for r in gate.reasons] + [""]
    if comparison:
        lines += ["## Comparison", "",
                  f"- vs `{_md(comparison['baseline'])}`: pass-rate delta {comparison['pass_rate_delta']:+.1%}, "
                  f"cost delta ${comparison['cost_delta']:+.4f}",
                  f"- Regressions: {_md(comparison['regressions'] or 'none')}",
                  f"- Improvements: {_md(comparison['improvements'] or 'none')}",
                  f"- Verdict: {_md(comparison['verdict'])}", ""]
    lines += ["## By category", "", "| Category | Passed | Pass rate |", "|---|---|---|"]
    lines += [f"| {_md(k)} | {v['passed']}/{v['total']} | {_pct(v['pass_rate'])} |"
              for k, v in run.by_category.items()]
    if run.parameters:
        p = run.parameters
        ci = p.get("pass_rate_ci95", {})
        lat = p.get("latency_percentiles_ms", {})
        lines += ["## Eval parameters", "",
                  f"- Pass rate 95% CI: {_pct(ci.get('low'))}–{_pct(ci.get('high'))} (n={ci.get('n')})",
                  f"- Distinct-1/2: {p.get('distinct_1')} / {p.get('distinct_2')}"
                  f" · Repetition: {p.get('avg_repetition_rate')}"
                  f" · Toxicity: {p.get('avg_toxicity')}"
                  f" · Refusal rate: {_pct(p.get('refusal_rate'))}"
                  f" · Citation rate: {_pct(p.get('citation_rate'))}",
                  f"- Latency p50/p95/p99: {lat.get('p50')} / {lat.get('p95')} / {lat.get('p99')} ms"
                  f" · Avg tokens (est): {p.get('avg_tokens')}"
                  f" · Error rate: {_pct(p.get('error_rate'))}", ""]
    lines += ["", "## Failure taxonomy", ""]
    lines += ([f"- `{_md(k)}`: {v}" for k, v in run.failure_taxonomy.items()]
              or ["- no failures"])
    failed = [c for c in run.cases if not c.passed]
    if failed:
        lines += ["", "## Failed cases", ""]
        for c in failed:
            judge = f" · judge {c.judge['score']:.2f} ({_md(c.judge['rationale'])})" if c.judge else ""
            lines.append(f"- **{_md(c.case_id)}** [{_md(c.category)}/{_md(c.severity)}] "
                         f"{', '.join(c.failure_types)}{judge}")
    return "\n".join(lines) + "\n"


def html_report(run: RunResult, gate: Optional[GateResult] = None,
                comparison: Optional[dict] = None) -> str:
    def bar(rate: float) -> str:
        colour = "#1a9e6b" if rate >= 0.85 else "#e0a100" if rate >= 0.7 else "#d64545"
        return (f'<div style="background:#eee;border-radius:6px;height:14px">'
                f'<div style="background:{colour};width:{rate*100:.0f}%;height:14px;'
                f'border-radius:6px"></div></div>')
    cats = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['passed']}/{v['total']}</td>"
        f"<td style='min-width:160px'>{bar(v['pass_rate'])}</td><td>{_pct(v['pass_rate'])}</td></tr>"
        for k, v in run.by_category.items())
    failures = "".join(f"<li><code>{html.escape(k)}</code>: {v}</li>"
                       for k, v in run.failure_taxonomy.items()) or "<li>no failures</li>"
    failed_rows = "".join(
        f"<tr><td>{html.escape(c.case_id)}</td><td>{html.escape(c.category)}</td>"
        f"<td>{html.escape(', '.join(c.failure_types))}</td>"
        f"<td>{('%.2f' % c.judge['score']) if c.judge else '—'}</td></tr>"
        for c in run.cases if not c.passed) or "<tr><td colspan='4'>all cases passed</td></tr>"
    gate_html = ""
    if gate:
        colour = "#1a9e6b" if gate.passed else "#d64545"
        gate_html = (f"<h2>Ship gate: <span style='color:{colour}'>{gate.decision}</span></h2><ul>"
                     + "".join(f"<li>{html.escape(r)}</li>" for r in gate.reasons) + "</ul>")
    comp_html = ""
    if comparison:
        comp_html = (f"<h2>Comparison</h2><p>vs <code>{html.escape(comparison['baseline'])}</code>: "
                     f"{comparison['pass_rate_delta']:+.1%} pass rate, "
                     f"${comparison['cost_delta']:+.4f} cost. {html.escape(comparison['verdict'])}</p>")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>EvalForge — {html.escape(run.name)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:860px;margin:40px auto;padding:0 20px;color:#1c1c1e}}
table{{border-collapse:collapse;width:100%;margin:12px 0}}td,th{{border-bottom:1px solid #e5e5e5;padding:8px;text-align:left}}
.big{{font-size:44px;font-weight:700}}.muted{{color:#666}}</style></head><body>
<h1>Eval report — {html.escape(run.name)}</h1>
<p class="muted">Model <code>{html.escape(run.model or 'unspecified')}</code> · dataset <code>{run.dataset_fingerprint}</code></p>
<p><span class="big">{_pct(run.pass_rate)}</span> pass rate ({run.passed_count}/{run.total})
· critical failures: {run.critical_failures} · cost ${run.total_cost:.4f}
· avg latency {run.avg_latency_ms:.0f} ms</p>
{gate_html}{comp_html}
<h2>By category</h2><table><tr><th>Category</th><th>Passed</th><th></th><th>Rate</th></tr>{cats}</table>
<h2>Failure taxonomy</h2><ul>{failures}</ul>
<h2>Failed cases</h2><table><tr><th>Case</th><th>Category</th><th>Failures</th><th>Judge</th></tr>{failed_rows}</table>
<p class="muted">Generated by EvalForge. Token counts are estimates unless supplied by the target.</p>
</body></html>"""
