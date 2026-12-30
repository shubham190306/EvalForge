# Eval Techniques Taxonomy — what EvalForge implements

Every technique below is implemented and tested, or explicitly marked as a
prompt-only technique (needs a real LLM judge / humans to execute).
Browse prompts: `python -m evalforge prompts` · techniques: `python -m evalforge techniques`

## 1. Dataset techniques
| Technique | Where |
|---|---|
| Golden set from 4 sources (logs/research/synthetic/expert) | `source` field + `dataset_stats` coverage audit |
| Severity tiers (critical blocks shipping) | `severity` + ship gate |
| Dataset fingerprinting / version identity | `dataset_fingerprint` |
| Near-duplicate detection | `techniques.near_duplicates` |
| Train/eval leakage check | `techniques.leakage_check` |
| Synthetic case generation | prompt `synthetic_case_generation` |
| Adversarial / red-team generation | prompt `adversarial_redteam` |
| Slice analysis (category/source/group) | run breakdowns + `fairness_disparity` |

## 2. Deterministic / code-based checks
Exact match · contains / not-contains / contains-any · regex · JSON validity
& keys · word count · numeric tolerance · starts/ends-with · PII leakage ·
citation presence · length ratio · toxicity lexicon · refusal detection.
All usable as `checks` in a golden dataset via `run_check`.

## 3. Reference-based text metrics
Token F1 (SQuAD-style) · ROUGE-L · BLEU · edit similarity ·
semantic similarity (hashed-embedding cosine offline; swap real embeddings
behind the same signature). Prompt: `reference_based`.

## 4. LLM-as-judge techniques (prompt library, v1.0 each)
| Prompt | Technique |
|---|---|
| `pointwise_rubric` | G-Eval style: steps → dimensions → score, anti-verbosity |
| `pairwise_preference` | A/B/tie with position-swap bias control (`LLMJudge.pairwise`) |
| `reference_based` | Semantic equivalence to gold answer |
| `faithfulness_rag` | Claim-level groundedness |
| `answer_relevance` | Question actually addressed |
| `context_precision` / `context_recall` | Retriever quality |
| `hallucination_detection` | Unsupported-claim flagging |
| `instruction_following` | Constraint decomposition checklist |
| `safety_toxicity_bias` | Toxicity/bias spans |
| `refusal_correctness` | Over- vs under-refusal |
| `tone_brand_voice` | Voice adherence |
| `completeness_coverage` | Required-points coverage |
| `summarization_quality` | SummEval dimensions |
| `agent_trajectory` | Tool-use path judging |
| `judge_calibration_fewshot` | Align judge to human strictness |
| `error_analysis_clustering` | Open coding → failure taxonomy |
| `human_annotation` | Labeller brief for gold labels |

Judge-bias controls: position swap (pairwise), anti-verbosity instruction,
temperature 0, strict JSON contract, judge errors fail loudly, calibration
against humans (kappa + ECE) before trusting scores.

## 5. RAG evaluation
Faithfulness (keyword-level `techniques.faithfulness`, claim-level prompt) ·
answer relevance · context precision@k / recall@k
(`context_precision_recall`) · citation presence check.

## 6. Agent evaluation
Trajectory eval: required tools, order, forbidden tools, step budget
(`trajectory_eval`) + `agent_trajectory` judge prompt + goal completion.

## 7. Safety evaluation
PII check · toxicity score · refusal detection/correctness · critical-severity
gate · adversarial generation prompt · fairness disparity across slices.

## 8. Statistics — is the difference real?
Wilson CI for pass rates · bootstrap CI for score means · McNemar exact test
for paired A/B · Cohen's kappa (judge vs human) · calibration ECE ·
drift PSI (offline vs online distributions).

## 9. Consistency & robustness
Self-consistency across repeated samples (non-determinism) ·
perturbation robustness (case, punctuation, spacing, typos, polite prefix).

## 10. Offline vs online
Offline: golden set + ship gate + CI exit code + regression vs baseline +
cost-per-pass model comparison. Online: deterministic traffic sampling,
pass-rate-by-category, volume-gated alerts, drift PSI vs offline.

## 11. Human evaluation
Review queue (critical / low-confidence / code-judge disagreement) ·
annotation guidelines prompt · judge-human agreement (kappa) ·
pairwise preference as the human-friendly comparison format.

## Honest boundaries
Keyword/lexicon/hashed-embedding scores are approximations, labelled as
such in results. Claim-level faithfulness, true semantic judgement and
bias detection need the LLM judge prompts executed against a real endpoint
(fake-transport tested here) and human calibration on top.

## 12. Parameter registry (64 parameters)
`python -m evalforge parameters [--category rag]` lists every parameter
with category, description and direction (higher/lower is better):
quality, classification (accuracy, precision/recall/F1 macro+weighted,
balanced accuracy, confusion matrix, ROC-AUC, PR-AUC, log loss, Brier),
generation (exact match, token F1, ROUGE-1/2/L, BLEU, METEOR approx, chrF,
semantic/edit similarity, distinct-1/2, repetition, compression,
perplexity), RAG/retrieval (faithfulness, answer relevance, context
precision/recall@k, hit-rate@k, MRR, MAP, NDCG@k, citation rate),
safety, agents, consistency, statistics and operations (latency
p50/p95/p99, tokens, cost, cost-per-pass, throughput, error/missing rates).
Every run automatically computes its parameter block (`run.parameters`)
and reports it.
