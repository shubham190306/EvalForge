# EvalForge — Industry-Ready Roadmap

Current state (v2.1): feature-complete eval library, 58 tests, synthetic
demo. Resume/demo-ready. Not yet industry-ready: the gaps below are what a
real team would hit in week one.

## Tier 1 — credibility ✅ built in v2.2 (live-judge run pending an API key + real human labels)
1. **Real LLM judge validation** — run prompts against a live endpoint,
   publish judge-vs-human kappa/ECE on a labelled calibration set.
   Today: fake-transport tested only.
2. **Real embeddings** — replace hashed-token semantic similarity with
   bge-small / provider embeddings behind the same signature.
3. **Real usage accounting** — actual token counts + provider pricing
   tables instead of word-count estimates.
4. **Flaky-case detection** — run each case N times, report per-case
   variance; a case passing 6/10 is not a pass.
5. **Judge security** — outputs are untrusted input to the judge:
   prompt-injection guard, PII redaction before sending to judge APIs,
   data-retention note.

## Tier 2 — scale & reliability ✅ built in v2.3
6. **Parallel/async runner** with concurrency limits, retries with
   backoff, rate-limit handling, result caching (same case+model = reuse).
7. **Experiment tracking** — run history store (SQLite) with dataset/model/
   prompt versions, trend charts, regression alerts between runs.
8. **Dataset versioning & diff** — what changed between golden v3 and v4,
   which cases flipped and why.
9. **Tracing integrations** — import production traces (JSONL /
   OpenTelemetry / LangSmith / Phoenix export formats) into online evals;
   export EvalForge results back.
10. **Provider plugins** — native Anthropic/Gemini/local (Ollama) judges
    and targets beyond OpenAI-compatible.

## Tier 3 — adoption 🔶 distribution built in v2.4 (PyPI publish + dashboard pending)
11. **CI/CD packaging** — GitHub Action + Docker image + PyPI release,
    PR comment with pass-rate delta and gate decision.
12. **Web dashboard + annotation UI** — run comparison, failure browsing,
    human labelling with agreement tracking (today: JSONL queue).
13. **Worked examples per use case** — RAG chatbot, agent, classifier,
    summariser, Hindi/Hinglish support bot.
14. **Code quality gates** — type checking (mypy), lint (ruff), coverage
    reporting, changelog, semantic versioning, CONTRIBUTING guide.
15. **Benchmark vs incumbents** — same dataset through RAGAS / DeepEval /
    Promptfoo; publish where EvalForge wins/loses honestly.
16. **Alerts & scheduling** — Slack/email on online-eval drift or gate
    failure; scheduled regression runs.

## Tier 4 — product (only if it becomes a business)
Multi-user workspaces, RBAC, hosted datasets, billing, audit logs,
SOC2-style data handling, SLA. Explicitly out of scope for the
open-source/library form.

## My recommended order
Tier 1 (1→5) first: trust is the product. Then 11 (CI packaging) because
it makes every later improvement visible in real repos. Then Tier 2.
Dashboard (12) is the most visible but least differentiating — incumbents
already have it; calibrated judges + CI gating are the wedge.
