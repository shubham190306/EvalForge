"""EvalForge CLI.

  python -m evalforge stats   --dataset golden.json
  python -m evalforge run     --dataset golden.json --outputs outputs.json \
                              --name v2 --model cheap-1 --cost-per-1k 0.002 \
                              --report report.md --html report.html --save run.json
  python -m evalforge compare --baseline run_v1.json --candidate run_v2.json
  python -m evalforge demo

`run` exits 1 when the ship gate says NO-SHIP, so it can gate CI.
Exit codes: 0 = ok/SHIP, 1 = gate/regression failure, 2 = usage or
input error (missing file, bad dataset, invalid comparison) — so CI
logs can tell 'model regressed' from 'command was wrong' (audit E-m3).
`compare` exits 1 on a >2pt regression, 2 across different datasets;
`history` exits 1 when the regression alert fires; `stats --strict`
exits 1 when coverage warnings exist.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import (load_dataset, dataset_stats, run_eval, HeuristicJudge, LLMJudge,
                   GateConfig, evaluate_gate, compare_runs, RunResult, build_review_queue)
from .report import markdown_report, html_report


def _judge(kind: str):
    if kind == "none":
        return None
    if kind == "llm":
        return LLMJudge.from_env()
    return HeuristicJudge()


def main(argv=None) -> int:
    try:
        return _main(argv)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="evalforge", description="AI evaluation harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("stats", help="audit golden-dataset coverage")
    p.add_argument("--dataset", required=True)
    p.add_argument("--strict", action="store_true",
                   help="exit 1 when coverage warnings exist")

    p = sub.add_parser("run", help="run offline evals and apply the ship gate")
    p.add_argument("--dataset", required=True)
    p.add_argument("--outputs", required=True, help="JSON {case_id: output}")
    p.add_argument("--name", default="run")
    p.add_argument("--model", default="")
    p.add_argument("--cost-per-1k", type=float, default=0.0)
    p.add_argument("--judge", choices=["heuristic", "llm", "none"], default="heuristic")
    p.add_argument("--min-pass-rate", type=float, default=0.85)
    p.add_argument("--min-cases", type=int, default=1,
                   help="evidence floor: minimum cases for SHIP")
    p.add_argument("--baseline", help="saved run JSON for regression check")
    p.add_argument("--report", help="write markdown report here")
    p.add_argument("--html", help="write HTML report here")
    p.add_argument("--save", help="save run JSON here")
    p.add_argument("--review-queue", help="write human-review queue JSONL here")

    p = sub.add_parser("compare", help="compare two saved runs")
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)

    p = sub.add_parser("prompts", help="list the judge prompt library, or show one")
    p.add_argument("--show", help="prompt name to print in full")

    sub.add_parser("techniques", help="list implemented eval techniques")

    p = sub.add_parser("parameters", help="list all available eval parameters")
    p.add_argument("--category", help="filter by category")

    p = sub.add_parser("calibrate", help="validate a judge against human labels")
    p.add_argument("--dataset", default="examples/calibration_set.json")
    p.add_argument("--judge", choices=["heuristic", "llm", "anthropic",
                                       "gemini", "ollama"],
                   default="heuristic",
                   help="llm=OpenAI-compatible; keys from env "
                        "(OPENAI/ANTHROPIC/GEMINI_API_KEY), ollama=local")
    p.add_argument("--model", help="judge model override, e.g. gemini-2.5-flash")

    p = sub.add_parser("history", help="run history, trend and regression alert")
    p.add_argument("--db", default="evalforge_runs.db")
    p.add_argument("--name", help="eval name to trend")
    p.add_argument("--save-run", help="saved run JSON to store first")

    p = sub.add_parser("diff", help="diff two golden dataset versions")
    p.add_argument("--old", required=True)
    p.add_argument("--new", required=True)

    p = sub.add_parser("import-traces", help="import production traces as eval events")
    p.add_argument("--traces", required=True)

    p = sub.add_parser("dashboard", help="generate/serve the dashboard UI")
    p.add_argument("--db", help="RunStore SQLite db to read runs from")
    p.add_argument("--name", help="eval name filter for --db")
    p.add_argument("--runs", nargs="*", default=[], help="saved run JSON files")
    p.add_argument("--out", default="dashboard.html")
    p.add_argument("--serve", type=int, metavar="PORT", help="serve instead of writing")

    p = sub.add_parser("app", help="web app: input page + run + dashboard")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--db", default="evalforge_runs.db", help="run history store")

    sub.add_parser("demo", help="run the bundled synthetic support-bot demo")
    args = parser.parse_args(argv)

    if args.cmd == "stats":
        stats = dataset_stats(load_dataset(args.dataset))
        print(json.dumps(stats, indent=2))
        return 1 if args.strict and stats["warnings"] else 0
    if args.cmd == "compare":
        result = compare_runs(RunResult.load(args.baseline), RunResult.load(args.candidate))
        print(json.dumps(result, indent=2))
        if not result["comparable"]:
            return 2
        return 1 if result["pass_rate_delta"] < -0.02 else 0
    if args.cmd == "prompts":
        from .prompts import PROMPTS, list_prompts
        if args.show:
            if args.show not in PROMPTS:
                print(f"unknown prompt {args.show!r}; try: python -m evalforge prompts")
                return 2
            p = PROMPTS[args.show]
            print(f"# {p.name} v{p.version}\nTechnique: {p.technique}\n"
                  f"When: {p.when_to_use}\n\n{p.template}")
        else:
            for p in list_prompts():
                print(f"{p['name']:<28} {p['technique']}")
        return 0
    if args.cmd == "techniques":
        from . import techniques as tech
        names = [n for n in dir(tech) if not n.startswith("_")
                 and callable(getattr(tech, n))
                 and getattr(getattr(tech, n), "__module__", "") == tech.__name__]
        print("Techniques in evalforge.techniques:")
        for n in sorted(names):
            doc = (getattr(tech, n).__doc__ or "").strip().splitlines()
            print(f"  {n:<28} {doc[0] if doc else ''}")
        print("\nJudge prompts: python -m evalforge prompts")
        print("Full taxonomy: docs/TECHNIQUES.md")
        return 0
    if args.cmd == "parameters":
        from .techniques import list_parameters
        params = list_parameters()
        if args.category:
            params = [x for x in params if x["category"] == args.category]
        current = None
        for x in params:
            if x["category"] != current:
                current = x["category"]
                print(f"\n[{current}]")
            arrow = "↑" if x["higher_is_better"] else "↓" if x["higher_is_better"] is False else "·"
            print(f"  {arrow} {x['name']:<28} {x['description']}")
        print(f"\n{len(params)} parameters")
        return 0
    if args.cmd == "calibrate":
        from .credibility import load_calibration_set, calibrate_judge
        if args.judge == "heuristic":
            judge = HeuristicJudge()
        elif args.judge == "llm":
            judge = LLMJudge.from_env()
        else:
            from .scale import AnthropicJudge, GeminiJudge, OllamaJudge
            judge_cls = {"anthropic": AnthropicJudge, "gemini": GeminiJudge,
                         "ollama": OllamaJudge}[args.judge]
            judge = judge_cls(model=args.model) if args.model else judge_cls()
        result = calibrate_judge(judge, load_calibration_set(args.dataset))
        print(json.dumps(result, indent=2))
        return 0 if (result["kappa"] or 0) >= 0.6 else 1
    if args.cmd == "history":
        from .scale import RunStore
        store = RunStore(args.db)
        if args.save_run:
            run_id = store.save_run(RunResult.load(args.save_run))
            print(f"saved run id {run_id}")
        print(json.dumps(store.list_runs(name=args.name), indent=2))
        if args.name:
            print("trend:", json.dumps(store.trend(args.name)))
            alert = store.regression_alert(args.name)
            print("regression alert:", json.dumps(alert))
            return 1 if alert["alert"] else 0
        return 0
    if args.cmd == "diff":
        from .scale import dataset_diff
        print(json.dumps(dataset_diff(load_dataset(args.old),
                                      load_dataset(args.new)), indent=2, default=str))
        return 0
    if args.cmd == "import-traces":
        from .scale import import_traces
        events = import_traces(args.traces)
        print(json.dumps(events, indent=2))
        print(f"{len(events)} trace events imported")
        return 0
    if args.cmd == "dashboard":
        from .dashboard import write_dashboard, serve_dashboard
        runs = [RunResult.load(path) for path in args.runs]
        if args.db:
            from .scale import RunStore
            store = RunStore(args.db)
            runs += [store.get_run(r["id"]) for r in
                     reversed(store.list_runs(name=args.name, limit=100))]
        if not runs:
            print("no runs found: pass --runs run.json or --db runs.db")
            return 2
        if args.serve:
            serve_dashboard(runs, port=args.serve)
            return 0
        out = write_dashboard(runs, args.out)
        print(f"dashboard written to {out} ({len(runs)} runs)")
        return 0
    if args.cmd == "app":
        from .webapp import serve_app
        serve_app(port=args.port, db_path=args.db)
        return 0
    if args.cmd == "demo":
        from examples.demo import run_demo
        return run_demo()

    cases = load_dataset(args.dataset)
    outputs = json.loads(Path(args.outputs).read_text(encoding="utf-8"))
    run = run_eval(cases, outputs=outputs, judge=_judge(args.judge), name=args.name,
                   model=args.model, cost_per_1k_tokens=args.cost_per_1k)
    baseline = RunResult.load(args.baseline) if args.baseline else None
    gate = evaluate_gate(run, GateConfig(min_pass_rate=args.min_pass_rate,
                                         min_cases=args.min_cases), baseline)
    comparison = compare_runs(baseline, run) if baseline else None
    print(markdown_report(run, gate, comparison))
    if args.report:
        Path(args.report).write_text(markdown_report(run, gate, comparison), encoding="utf-8")
    if args.html:
        Path(args.html).write_text(html_report(run, gate, comparison), encoding="utf-8")
    if args.save:
        run.save(args.save)
    if args.review_queue:
        lines = [json.dumps(q) for q in build_review_queue(run)]
        Path(args.review_queue).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return 0 if gate.passed else 1


if __name__ == "__main__":
    sys.exit(main())
