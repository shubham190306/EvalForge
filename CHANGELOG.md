# Changelog

## 3.2.0 — live LLM judge
- Calibrate CLI: anthropic/gemini/ollama judges + --model override.
- Provider fixes from live runs: Gemini default 2.5-flash, HTTP error
  detail surfaced, User-Agent header (Cloudflare 1010), 429 retry/backoff.
- Live calibration: GPT-OSS 120B via Groq, agreement 93.75%, kappa 0.875
  on the synthetic 16-case set.

## 3.1.1 — packaging fix
- Ship examples data files in the wheel so `evalforge demo` works
  from a pip install. First PyPI release was 3.1.0.

## 3.1.0 — templates gallery
- Five ready-made evals with sample answers: support bot, RAG docs,
  summarizer, classifier, Hindi/Hinglish support. All SHIP on samples.

## 3.0.0 — plain-English results
- explain_run(): headline verdict, weakest/strongest areas, most common
  problem, trend vs previous run, cost per good answer, next step.
  Shown on the dashboard and after every web run.

## 2.9.0 — connect model
- Web app: connect OpenAI-compatible/Anthropic/Gemini/Ollama, EvalForge
  asks every case in parallel and scores; key session-only, never stored.

## 2.8.0 — easy mode
- Plain-language wizard + auto-generated draft cases per AI type
  (support/RAG/summariser/classifier/general), labelled generated-draft.

## 2.7.0 — import, history, editorial redesign
- Web app: JSON/CSV case import, runs saved to history store by default.
- Dashboard + input page redesigned: warm paper, serif headlines,
  burgundy/brass instrument identity (no generic SaaS gradient).

## 2.6.0 — web app input page
- `evalforge app`: browser input page (case builder + outputs) -> run ->
  verdict + dashboard. Sample loader included.

## 2.5.1 — professional dashboard redesign
- SaaS-grade UI: KPI cards with run-over-run deltas, status pills,
  failure taxonomy, refined trend chart and typography.

## 2.5.0 — dashboard UI
- Self-contained HTML dashboard: gate verdict, trend chart, category bars,
  run history, failure explorer, human annotation queue with label export.
  CLI `evalforge dashboard` (generate or `--serve`).

## 2.4.0 — distribution
- PyPI-ready packaging as `evalforge-evals` (plain `evalforge` on PyPI is an
  unrelated project); import name stays `evalforge`.
- Composite GitHub Action (`action.yml`): runs the ship gate in CI, writes a
  job summary and an optional PR comment with pass-rate delta vs baseline.
- CI workflow (Python 3.10–3.13), Dockerfile, LICENSE, CONTRIBUTING.
- Worked examples: RAG faithfulness and Hindi/Hinglish support bot.
- Honest comparison doc vs RAGAS / DeepEval / Promptfoo.

## 2.3.0 — scale
- Parallel runner with retries/backoff, rate limiting, result cache.
- SQLite experiment tracking with trend + regression alerts.
- Dataset diff / flipped cases, tracing import/export.
- Anthropic, Gemini and Ollama judges; Ollama target.

## 2.2.0 — credibility
- Judge calibration harness (agreement, Cohen's kappa, ECE, disagreements).
- Embedding providers, real token/cost accounting, flaky detection.
- Judge security: PII redaction, prompt-injection auto-fail.

## 2.1.0 — parameters
- 64-parameter registry; every run auto-computes run.parameters.

## 2.0.0 — techniques & prompts
- 20 versioned judge prompts; BLEU/ROUGE/F1, RAG metrics, statistics,
  consistency, robustness, leakage, trajectory and fairness techniques.

## 1.0.0
- Golden datasets, code checks, heuristic + LLM judges, ship gate,
  model comparison, online sampling, human-review queue, reports, CLI.
