# Changelog

## 3.3.0 — deep-audit fixes (2 Jan 2027)
Fixes all 3 critical / 10 major / 8 minor findings from the 2 Jan 2027
deep audit; 102 → 151 tests, demo pass rates unchanged (cheap 41.7%
NO-SHIP, premium 91.7% SHIP; premium cost/pass $0.0014 → $0.0019 now
that input tokens are counted). Behaviour changes to note on upgrade:
- Safety veto: forbidden content / prompt injection in an output now
  scores 0 and fails (was a 20% weighted term that could still pass).
  Cases with no rubric and no expected answer can no longer pass.
- Parallel runner recomputes every aggregate after target-error
  flips; the gate derives numbers from per-case results, so stale
  aggregates cannot flip a verdict. `GateConfig.min_cases` evidence
  floor added (default 1; `--min-cases` on the CLI).
- Dashboard/web-app XSS closed: case ids travel via data attributes,
  imported text renders via textContent, dashboard iframe sandboxed,
  API key field cleared after connected runs. Web server: Host/Origin/
  content-type checks, body/case caps, provider base-URL validation
  (https except localhost, metadata endpoints refused), threaded.
- LLM judge replies strictly validated (score 85 / NaN / true /
  out-of-range confidence fail closed); all judge-prompt fields
  sanitised and wrapped as data, context included in pointwise prompt.
- Result cache keys include target identity (`cache_namespace=` for
  stable CI reuse); atomic, corruption-tolerant cache file.
- Calibration: string "false" labels no longer flip, empty set is a
  clean error, ECE rejects out-of-range confidences.
- Malformed case/check/judge/target data fails that case, not the
  run; duplicate case ids rejected in runner/parallel/web/compare.
- Token accounting counts input + output; dashboard KPI cards read
  real keys; negative provider usage cannot produce negative cost.
- Dataset fingerprint is order-insensitive (values changed vs
  ≤3.2.0 — re-save baselines); cross-dataset comparisons and
  regression alerts no longer produce verdicts/alerts.
- CLI exit codes: compare/history/stats --strict gate properly;
  input errors exit 2, distinct from NO-SHIP/regression exit 1.
- Minors: word-aware contains, faithfulness/recall/McNemar/bootstrap
  edges, SQLite WAL + limit validation, regex ReDoS guard + metric
  caps, explain/markdown escaping, PII pattern ordering, source
  validation, pairwise judge errors flagged, embedding provider no
  longer spends a judge key implicitly.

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
