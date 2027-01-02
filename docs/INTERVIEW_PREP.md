# EvalForge — Interview Prep

## 30-second pitch
"EvalForge is an AI evaluation harness I built because AI features fail when nobody evaluates them. You define a golden dataset with categories, severity and provenance, run code checks plus an LLM judge, and a ship gate decides go/no-go on thresholds agreed up front — pass rate, zero critical failures, per-category floors, regression vs baseline. It also compares models on cost per pass, samples production traffic for online evals, and queues borderline cases for human review. Zero dependencies, 151 tests, demo on synthetic data: cheap model 41.7% NO-SHIP, premium 91.7% SHIP."

## Core concepts, simply
- **Golden set** = exam paper with an answer key. Cases you *know* the right behaviour for, run on every change.
- **Offline evals** = pre-launch quality gate on the golden set. **Online evals** = sampling real production traffic after launch to catch drift and new failure modes. You need both.
- **Code checks vs LLM judge vs humans**: code for exactly-verifiable (JSON valid? contains refund window? leaked an email?), judge for meaning (complete? right tone? safe?), humans for compliance and edge cases. Match the tool to the metric.
- **Failure taxonomy** = grouping failures by type (missing facts, format, tone, safety) so you fix the biggest bucket first instead of reading 200 transcripts.
- **Ship gate** = thresholds decided before building. Evals are the AI PRD: engineers iterate until pass rate crosses the line.
- **Cost per pass** = total cost ÷ successful outcomes. Cheaper per call can be dearer per success.
- **Cohen's kappa** = judge-human agreement corrected for chance. Validates the judge itself.

## Likely questions
**Why not just use an LLM judge for everything?**
Cost, latency and reliability. JSON validity via `json.loads` is exact and free; an LLM judge can itself hallucinate a pass. Hybrid: code where exact, judge where semantic, humans where risky.

**Your heuristic judge isn't an LLM. Isn't that fake?**
It's labelled not-an-LLM everywhere and exists so CI runs free and deterministically. The architecture is judge-agnostic: `LLMJudge` drops into the same interface for any OpenAI-compatible endpoint, and the review queue + kappa exist precisely because no judge should be trusted unvalidated.

**How do you build the dataset?**
Four sources: production logs (real failures), desk research (competitor/policy edge cases), synthetic generation (coverage), domain experts (compliance). EvalForge audits the mix and warns on single-source sets, no critical cases, tiny categories.

**Pass rate went up but users still complain. Why?**
Dataset doesn't match production distribution, or aggregate hides a category collapse. That's why there are per-category floors, source breakdowns, and online sampling to feed real failures back into the golden set.

**How do you decide thresholds like 85%?**
By failure cost. A wrong refund window is annoying; an OTP leak is critical — hence 0 critical allowed regardless of overall rate. Thresholds are a product decision made with stakeholders before building, then tightened as the dataset grows.

**How would you eval a RAG feature with this?**
Add retrieval cases (recall@k on known-relevant chunks) plus generation checks: citation present, answer grounded in retrieved text (judge), refusal when retrieval is empty. Same gate/comparison machinery.

**What breaks first at scale?**
Dataset maintenance and judge cost. Mitigations: fingerprinting + versioning, sampling online instead of scoring everything, code checks filtering before judge calls, human review only on flagged cases.

**Which eval techniques do you know? (v2 answer)**
Dataset: golden sets from logs/research/synthetic/expert, severity tiers, dedupe, leakage checks, slice analysis. Scoring: code checks, reference metrics (token F1, ROUGE-L, BLEU, semantic similarity), LLM judge pointwise (G-Eval) and pairwise with position-swap, RAG faithfulness/context precision-recall, agent trajectory, safety/refusal/toxicity. Trust: Wilson/bootstrap CIs, McNemar for paired A/B, kappa + calibration ECE for the judge itself, drift PSI online, self-consistency and perturbation robustness. All implemented in EvalForge with a 20-prompt versioned library — taxonomy in docs/TECHNIQUES.md.

**LLM judge biases?**
Position bias (judge prefers first answer — fix: swap A/B, count only consistent wins), verbosity bias (longer looks better — fix: explicit anti-length instruction + length-ratio check), self-preference (judge favours its own model family — fix: different judge model + human calibration), and score drift (fix: versioned prompts, temperature 0, kappa/ECE monitoring).

## Honest limits to volunteer
Synthetic demo data; heuristic judge checks rubric keywords not meaning; token counts estimated; LLM judge fake-transport tested, not live-validated; no hosted UI. Volunteering limits before being asked reads as senior.
