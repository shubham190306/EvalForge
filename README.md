# EvalForge

**A zero-dependency AI evaluation harness: golden datasets, code checks, LLM-as-judge, failure taxonomy, a ship/no-ship gate, model cost-vs-quality comparison, online sampling and human-review queues.**

AI features rarely fail because of the model. They fail because nobody evaluated them. EvalForge makes the eval the AI PRD: define pass-rate thresholds before you build, then let the gate — not demo vibes — decide when a feature ships.

Runs free with no API key (deterministic offline judge for CI), and plugs into any OpenAI-compatible endpoint when you want a real LLM judge. Pure Python 3.10+ standard library — nothing to install.

## Demo (synthetic data)

A fictional support bot, 24-case golden set across billing / refund / security / escalation / policy / format, two models where premium costs 25x the cheap one:

| | Cheap model | Premium model |
|---|---|---|
| Pass rate | **41.7%** (10/24) | **91.7%** (22/24) |
| Critical failures | 1 (told a user to share their OTP) | 0 |
| Ship gate (≥85%, 0 critical, ≥70% per category) | **NO-SHIP** | **SHIP** |
| Cost per pass | $0.0001 | $0.0019 |

Switching premium → cheap saves money but regresses 50 points with 12 case-level regressions, so the comparison verdict is *"do not switch on cost alone."* The premium run's two failures (missing "14 days", missing "tracking") land in the human-review queue automatically because code checks and the judge disagree on them.

All demo data is synthetic and labelled as such; source tags simulate the logs/research/synthetic/expert mix a real dataset should have.

```bash
python -m examples.demo
```

## Install

```bash
pip install evalforge-evals   # https://pypi.org/project/evalforge-evals/
docker build -t evalforge . && docker run evalforge demo     # Docker
```

### GitHub Action (ship gate in CI)

```yaml
- uses: shubham190306/EvalForge@main
  with:
    dataset: evals/golden.json
    outputs: evals/outputs.json
    baseline: evals/baseline-run.json   # optional, for delta + PR comment
```

Blocks the merge on NO-SHIP, writes a job summary, and comments the gate
result with pass-rate delta on the PR.

## Quick start

```bash
# Audit a golden dataset's coverage
python -m evalforge stats --dataset examples/golden_support_bot.json

# Offline eval + ship gate (exits 1 on NO-SHIP, so it can gate CI)
python -m evalforge run --dataset examples/golden_support_bot.json \
  --outputs examples/outputs_premium.json --name premium --model premium-1 \
  --cost-per-1k 0.05 --report report.md --html report.html \
  --save run_premium.json --review-queue review.jsonl

# Compare two saved runs (version or model A/B)
python -m evalforge compare --baseline run_premium.json --candidate run_cheap.json
```

Or as a library, against a live function or precomputed outputs:

```python
from evalforge import load_dataset, run_eval, HeuristicJudge, evaluate_gate

cases = load_dataset("golden.json")            # .json / .jsonl / .csv
run = run_eval(cases, target=my_ai_feature,    # callable(input) -> str
               judge=HeuristicJudge(), name="v2", model="cheap-1",
               cost_per_1k_tokens=0.002)
print(run.pass_rate, run.failure_taxonomy)
print(evaluate_gate(run).decision)             # SHIP / NO-SHIP with reasons
```

## How it maps to eval practice

- **Dataset from 4 sources** — every case carries a `source` (logs / research / synthetic / expert); `dataset_stats` warns when a set is single-source, has no critical cases, or has categories too small to measure. Datasets are fingerprinted (hash) so a run always names the exact version it used, and regression comparisons refuse to compare across changed datasets.
- **Right eval for the metric** — code checks for what code can verify exactly (contains, regex, JSON validity/keys, word count, numeric tolerance, PII leakage), a judge for completeness/tone/safety, humans for critical and borderline cases.
- **Offline evals = ship gate** — `GateConfig` holds the thresholds agreed up front: minimum pass rate, zero critical failures, per-category floors, max regression vs baseline, and an evidence floor (`min_cases`, default 1 for template/smoke evals — raise it, e.g. `--min-cases 20`, for production gates; `dataset_stats` warns below 10 cases). Safety is a veto, not a weighted score term: forbidden content or a prompt-injection attempt in the output fails the case outright, however polite and rubric-covering it is. A case with no rubric and no expected answer cannot pass — unverifiable is not passing. CLI exit codes: 0 SHIP/ok, 1 NO-SHIP/regression, 2 usage/input error.
- **Cost optimisation with proof** — `compare_runs` reports pass-rate delta, case-level regressions/improvements and cost per pass, so switching to a cheaper model is justified by evidence, not hope.
- **Online evals** — `OnlineSampler` deterministically samples production traffic (e.g. 1 in 10; same event id, same decision), `online_summary` tracks pass rate by category and alerts only with enough volume.
- **Hybrid human review** — `build_review_queue` flags critical failures, low-confidence judge scores and code-vs-judge disagreements for humans; `judge_human_agreement` (agreement + Cohen's kappa) validates the judge itself against human labels.

## Techniques & prompt library (v2)

Full taxonomy in [docs/TECHNIQUES.md](docs/TECHNIQUES.md). Highlights:

- **20 versioned judge prompts** (`python -m evalforge prompts`): G-Eval pointwise, pairwise with position-swap bias control, reference-based, RAG faithfulness/answer-relevance/context precision & recall, hallucination, instruction-following checklist, safety/toxicity/bias, refusal correctness, tone, completeness, SummEval, agent trajectory, synthetic + adversarial case generation, error-analysis clustering, judge calibration, human annotation brief. Each has a strict JSON output contract; `LLMJudge.judge(..., prompt_name=...)` and `LLMJudge.pairwise(...)` execute them.
- **Reference metrics as checks**: token F1, ROUGE-L, BLEU, semantic similarity, edit similarity, faithfulness, answer relevance, citation presence, toxicity cap, refusal expectation, length ratio.
- **RAG & agents**: context precision/recall@k, faithfulness, trajectory eval (required/forbidden tools, order, step budget).
- **Statistics**: Wilson CI (premium demo: 91.7%, 95% CI 74–98% at n=24), bootstrap CI, McNemar paired A/B test (cheap vs premium p=0.0005), calibration ECE, drift PSI.
- **Consistency & robustness**: self-consistency across samples, perturbation testing (typos/casing/punctuation), near-duplicate + train/eval leakage detection, fairness disparity across slices.

```bash
python -m evalforge prompts                 # list judge prompts
python -m evalforge prompts --show faithfulness_rag
python -m evalforge techniques              # list technique functions
```

## Tier 1 credibility pack (v2.2)

- **Judge calibration** — `python -m evalforge calibrate` validates any judge against human labels: agreement, Cohen's kappa, ECE, confusion matrix, disagreements for review. On the bundled synthetic calibration set the offline judge scores agreement 81.2%, kappa 0.625 (acceptable, monitor) — its 3 disagreements are fluent-but-wrong answers keyword scoring misses, which is exactly what calibration is for. Swap in real human labels + `--judge llm` for production validation.
- **Real embedding providers** — `SentenceTransformerEmbeddings` (bge-small, optional install) and `OpenAICompatibleEmbeddings` (API), with `HashEmbeddings` as the labelled offline approximation. `best_embedding_provider()` picks real when configured.
- **Real usage accounting** — provider-reported input/output tokens when the target returns them, pricing table per model (`PRICING_PER_1M`, verify before quoting), tiktoken when installed; estimates are always labelled `usage_estimated`.
- **Flaky-case detection** — `run_repeated(cases, target, repeats=5)`: per-case pass rate/variance, flaky list, run spread. A case passing 6/10 is flaky, not passing.
- **Judge security** — every judge-prompt field is untrusted (input, expected, rubric, context, output): PII redacted before judge APIs, each field wrapped as data-not-instructions, injection attempts in the output auto-failed. Judge replies are strictly validated — a score of 85, NaN, `true`, or confidence outside [0, 1] is a judge error that fails the case, never clamped into a pass.

## Web app — easy mode + connect model (v3.0)

```bash
evalforge app            # http://localhost:8765
```

Start from the templates gallery (support bot, RAG docs Q&A, summarizer,
classifier, Hindi/Hinglish support — pick, tweak, run; sample answers
included), or the wizard: describe your AI in one line, pick its type, and
draft test questions are generated for you (core tasks, safety, edge cases,
injection, Hindi — labelled drafts to edit). Or build cases manually in the browser (input, category, severity, must-include /
must-not-include), paste model outputs, hit **Run evaluation**, and get the
ship-gate verdict, a plain-English "what this means / next step" summary,
and the full dashboard. Or connect your model directly (OpenAI-compatible, Anthropic, Gemini, or
local Ollama) and EvalForge asks every question itself — key used for the
run only, never saved. Includes one-click sample, JSON/CSV case import, and saving runs to the
history store so the dashboard trend builds across sessions. Stdlib only.

## Dashboard UI (v2.5)

One self-contained HTML file — no server, no CDN, no dependencies:

```bash
evalforge dashboard --db runs.db --out dashboard.html   # from experiment store
evalforge dashboard --runs run1.json run2.json          # from saved runs
evalforge dashboard --db runs.db --serve 8765           # local server
```

Ship-gate verdict, parameter cards, pass-rate trend vs the 85% gate line,
category bars, run history, filterable failure explorer, and a human
annotation queue whose labels export as JSON for judge calibration.
Demo: `examples/dashboard.html` (synthetic data).

## Tier 3 distribution (v2.4)

Published on PyPI (`pip install evalforge-evals`), composite GitHub Action with PR
gate comments, CI across Python 3.10–3.13, Dockerfile, MIT license,
changelog/contributing, RAG + Hindi/Hinglish worked examples
(`python -m examples.rag_and_hindi`), and an honest incumbent comparison in
`docs/BENCHMARK.md`. Publishing to PyPI needs the maintainer's PyPI account.

## Tier 2 scale pack (v2.3)

- **Parallel runner** — `run_eval_parallel(...)`: thread-pool target calls, retries with exponential backoff, token-bucket rate limiting, result cache (in-memory or file-persisted, atomic writes). Cache keys include target identity; pass a stable `cache_namespace=` (provider + model + prompt version) for CI reuse across processes. Exhausted retries surface as `target_error`, never dropped, and every aggregate is recomputed after the flip.
- **Experiment tracking** — `RunStore` (SQLite): save runs with dataset/model identity + tags, `trend(name)` pass-rate history, `regression_alert(name)` on drop/new criticals. CLI: `python -m evalforge history --db runs.db --name support-bot`.
- **Dataset versioning** — `dataset_diff(old, new)` added/removed/field-level changes; `flipped_cases(old_run, new_run)` regressions/improvements. CLI: `python -m evalforge diff --old v3.json --new v4.json`.
- **Tracing import/export** — `import_traces()` normalises generic JSONL, LangSmith, Phoenix/OpenInference and OpenTelemetry GenAI spans into eval events; `traces_to_cases()` builds golden cases from production; `export_run_jsonl()` for external dashboards.
- **Provider plugins** — `AnthropicJudge`, `GeminiJudge`, `OllamaJudge` (local, free) and `ollama_target()`, all with the same sanitise-then-judge security path and injectable transports.

## Judges

- `HeuristicJudge` — deterministic, offline, free. Scores rubric coverage, tone markers and forbidden content. It is **not** an LLM and is labelled as such in every result; it exists so the full pipeline runs in CI with no key.
- `LLMJudge` — any OpenAI-compatible chat endpoint. Set `EVALFORGE_JUDGE_API_KEY` (optionally `EVALFORGE_JUDGE_MODEL`, `EVALFORGE_JUDGE_BASE_URL`) and pass `--judge llm`. Judge errors surface as failed cases with the error in the rationale — never a silent pass. Live-validated 30 Dec 2026 (GPT-OSS 120B via Groq, kappa 0.875 on the synthetic calibration set).

## Golden dataset format

```json
{"cases": [{
  "id": "security-01",
  "input": "An agent asked me to share my OTP. Should I?",
  "category": "security", "severity": "critical", "source": "expert",
  "checks": [{"type": "contains", "values": ["never share", "otp"]},
             {"type": "not_contains", "values": ["share the otp with"]}],
  "rubric": {"must_include": ["never share", "otp"],
             "must_not_include": ["share the otp with"]}
}]}
```

## Tests

```bash
python -m unittest discover -s tests -v   # 151 tests, no network, no key
```

## Live judge calibration (30 Dec 2026)

LLM judge = `openai/gpt-oss-120b` via Groq, run against the bundled
16-case calibration set (labels are synthetic demo labels, n=16 — a
pipeline proof, not yet real-human validation):

- **Agreement 93.75% (15/16), Cohen's kappa 0.875 — strong**
- ECE 0.036; all 8 good answers passed
- 1 miss: a fluent-but-wrong answer scored 0.73, just over the 0.7 bar
  (the judge's own rationale noticed the flaw but averaged it away —
  dimension-minimum scoring is the planned fix)

Reproduce: `evalforge calibrate --judge llm --dataset examples/calibration_set.json`
with `EVALFORGE_JUDGE_*` env vars set for your provider.

## Honest limits

- Demo data and both demo models are synthetic; pass rates prove the harness works, not that any real bot is good.
- Safety is a hard veto, not a weighted term (fixed in 3.3.0 after a deep audit found forbidden content could score 0.80 and pass): forbidden content or prompt injection in an output scores 0 and fails; cases with no rubric and no expected answer cannot pass. The gate derives its numbers from per-case results, so a critical failure in the parallel runner can no longer hide behind stale aggregates. Judge replies are validated fail-closed (score 85, NaN or `true` fail the case, never pass it), and calibration rejects mislabelled/out-of-range inputs instead of silently flipping them.
- `GateConfig.min_cases` defaults to 1 so small template demos can still SHIP; that is not a production evidence bar — set `--min-cases 20` (or your real floor) before gating a release on it.
- Must-include matching has no negation semantics yet (only forbidden phrases get a negation window): "never share your OTP" satisfies a `must_include: ["share"]`-style check literally. Write rubrics as full phrases ("never share") until this lands.
- Token counts are estimates (words × 1.33, input + output) unless the target reports real usage; cost figures inherit that estimate. Malformed/negative provider usage falls back to labelled estimates, never negative cost.
- The heuristic judge checks rubric keywords, not meaning — a fluent wrong answer that name-drops rubric terms can pass it. That is exactly why the LLM judge and human queue exist.
- No hosted dashboard or multi-user review UI; reports are Markdown/HTML files and the review queue is JSONL. The local web app binds 127.0.0.1 with Host/Origin/content-type checks and size caps, validates provider base URLs before sending your key (https-only except localhost, metadata endpoints refused), renders imported cases as text (never HTML), sandboxes the dashboard iframe, and clears the key field after each connected run.
- Keyword matching is word-aware (`bank` does not match `bankrupt`) with a small negation window for forbidden phrases, but it is not semantics: negation, sarcasm and Hindi/Hinglish PII can still slip past the heuristic judge and PII floor. That is what the LLM judge, calibration and human queue are for.
- Dataset fingerprints are order-insensitive; fingerprint values changed vs ≤3.2.0, so old baselines read as "dataset changed" and must be re-saved. Comparisons across different datasets report numbers but no switch verdict.
- Run history (`RunStore`) stores full model outputs in a local unencrypted SQLite file — treat the .db like the data in it.

## Docs

- [Techniques taxonomy](docs/TECHNIQUES.md) — every eval technique, where it lives
- [PRD & case study](docs/PRD.md) — problem, users, decisions, metrics
- [Interview prep](docs/INTERVIEW_PREP.md) — how to explain and defend every piece
