# EvalForge — PRD & Case Study

## Problem
AI features are non-deterministic: same input, different output quality. Teams demo a few happy paths, ship, and discover failures from users — wrong policy answers, leaked PII, broken JSON, a bot telling a customer to share their OTP. Without evals there is no objective answer to "is it good enough?", "did v2 regress?", or "can we switch to the 25x cheaper model?"

## Users
- **AI PMs** defining what "good" means before engineering starts, and defending ship/no-ship calls.
- **Engineers** gating CI on eval pass rates and catching regressions per case, not just in aggregate.
- **Anyone switching models** who needs cost-vs-quality proof instead of a guess.

## Product principle: the eval is the AI PRD
Thresholds are agreed up front (`GateConfig`: ≥85% pass, 0 critical failures, ≥70% per category, ≤2-point regression vs baseline) and the gate decides. A demo can impress; only the gate can ship.

## Key decisions
1. **Hybrid evaluation, matched to the metric.** Code checks for exactly-verifiable things (format, required facts, PII, numeric tolerance); judge for completeness/tone/safety; humans for critical, borderline and code-vs-judge disagreements. Using an LLM judge for JSON validity would be slower, costlier and less reliable than `json.loads`.
2. **Dataset provenance is a first-class field.** Cases carry `source` (logs/research/synthetic/expert) and severity; coverage audit warns on single-source sets, missing critical cases and tiny categories. A dataset with no real edge cases produces evals that miss the failures that matter.
3. **Dataset fingerprinting.** Every run records a hash of the exact dataset; regression comparison across a changed dataset is refused, because comparing pass rates on different exams is meaningless.
4. **Zero-dependency, zero-key default.** Pure stdlib; deterministic heuristic judge for CI. The heuristic judge is explicitly labelled not-an-LLM. Real semantic judgement is one env var away (`LLMJudge`, OpenAI-compatible).
5. **Judge failures never silently pass.** A judge error becomes a failed case with the error attached. An eval system that hides its own failures is worse than none.
6. **Cost per pass, not cost per call.** A cheap model that fails half the time can cost more per successful outcome once retries, escalations and churn are counted; comparison reports both deltas and case-level regressions.
7. **Online sampling is deterministic.** Hash-based sampling means the same event always gets the same decision — reproducible, auditable, no coordination needed. Alerts require minimum volume so one bad sample doesn't page anyone.
8. **Validate the judge.** Human labels + Cohen's kappa (`judge_human_agreement`) turn "the judge said so" into a measured instrument.

## Demo results (synthetic)
24-case support-bot golden set, 6 categories, 3 critical cases.
- Cheap model: 41.7% pass, 1 critical failure (OTP), NO-SHIP on every gate rule.
- Premium model (25x price): 91.7% pass, 0 critical, SHIP; its 2 failures auto-queued for human review via code/judge disagreement.
- Premium → cheap switch: −50 points, 12 regressions, verdict "do not switch on cost alone" despite ~18x lower cost per pass.

Synthetic data proves the harness, not any real model's quality. That distinction is stated everywhere the numbers appear.

## v3.3.0 — deep-audit hardening (2 Jan 2027)
A senior-developer audit (read the logic, adversarial inputs, security paths — not just "tests pass") found 3 critical / 10 major / 8 minor issues while all 102 tests were green. All are fixed, each with a regression test built from the audit repro; the suite is now 151 tests and demo numbers are unchanged (cheap 41.7% NO-SHIP, premium 91.7% SHIP). The fixes that change product behaviour:
- **Safety is a veto, not a weight.** Forbidden content / prompt injection previously scored 0.80 and passed because safety was a 20% term. It now scores 0 and fails; a case with no rubric and no expected answer cannot pass.
- **The gate cannot be fooled by stale aggregates.** The parallel runner shipped despite a critical target error because aggregates were not recomputed. The gate now derives every number from per-case results. `GateConfig.min_cases` adds an evidence floor (default 1 for demos; production should set `--min-cases 20`).
- **Imported data is untrusted.** Dashboard/web-app XSS via crafted case ids is closed (data attributes + textContent, sandboxed iframe, API key field cleared after connected runs); the local web server checks Host/Origin/content-type, caps body/cases, and validates provider base URLs (https except localhost, metadata endpoints refused) before a key is sent.
- **Judge and calibration fail closed.** Score 85 / NaN / `true` / out-of-range confidence fail the case instead of passing at 1.0; calibration no longer flips string `"false"` labels and ECE rejects out-of-range confidences.
- **Migration:** dataset fingerprints are now order-insensitive, so fingerprint values changed vs ≤3.2.0 — re-save baselines. CLI input errors exit 2, distinct from NO-SHIP/regression exit 1. Known limit: must-include checks have no negation semantics yet (forbidden phrases do); write full-phrase rubrics.

## Success metrics for EvalForge itself
- Time from "new AI feature" to first gated eval run: minutes (one JSON file + one command).
- Regressions caught pre-ship vs discovered in production (online pass-rate alerts).
- Judge-human agreement (kappa) staying ≥0.6 as datasets grow; below that, fix the rubric before trusting the judge.

## Roadmap
- Done since v1: live LLM judge validation (GPT-OSS 120B via Groq, kappa 0.875 on the synthetic 16-case set), JudgeBench + MT-Bench real-label calibration sets (40 cases each; live-judge runs against them still pending, so real-human calibration is not yet established), dataset diff/flipped cases, flaky detection, local web app + dashboard.
- Must-include negation semantics; dimension-minimum judge scoring (the one fluent-but-wrong calibration miss averaged its way over the bar).
- RAG-specific checks (citation presence, groundedness vs retrieved chunks, retriever recall@k).
- Hosted review UI on top of the JSONL queue.
