#!/usr/bin/env python3
"""Render a PR comment (Markdown) from a saved EvalForge run JSON,
optionally with pass-rate delta vs a baseline run. Used by action.yml."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evalforge import RunResult, compare_runs, evaluate_gate  # noqa: E402


def render(run: RunResult, baseline: RunResult | None = None) -> str:
    gate = evaluate_gate(run, baseline=baseline)
    verdict = "✅ SHIP" if gate.passed else "❌ NO-SHIP"
    lines = [f"## EvalForge gate: {verdict}", "",
             f"**{run.name}** · model `{run.model or 'n/a'}` · "
             f"pass rate **{run.pass_rate:.1%}** ({run.passed_count}/{run.total}) · "
             f"critical failures **{run.critical_failures}** · "
             f"cost-per-pass ${run.cost_per_pass:.4f}"]
    if baseline is not None:
        delta = compare_runs(baseline, run)
        lines.append(f"vs baseline `{baseline.model or baseline.name}`: "
                     f"**{delta['pass_rate_delta']:+.1%}** pass rate, "
                     f"{len(delta['regressions'])} regression(s), "
                     f"{len(delta['improvements'])} improvement(s)")
    if gate.reasons:
        lines += ["", "Gate reasons:"] + [f"- {r}" for r in gate.reasons]
    failed = [c for c in run.cases if not c.passed][:10]
    if failed:
        lines += ["", "| Failed case | Category | Failure |",
                  "|---|---|---|"] + [
            f"| {c.case_id} | {c.category} | {', '.join(c.failure_types)} |"
            for c in failed]
    lines += ["", "<sub>EvalForge · synthetic/demo data is labelled in the dataset; "
              "gate thresholds in the run report.</sub>"]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--baseline")
    args = parser.parse_args()
    run = RunResult.load(args.run)
    baseline = RunResult.load(args.baseline) if args.baseline else None
    print(render(run, baseline))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
