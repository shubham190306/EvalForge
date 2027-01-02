"""EvalForge — a zero-dependency AI evaluation harness.

Golden datasets, code checks, LLM-as-judge with a versioned prompt
library, failure taxonomy, ship gate, model comparison, online sampling,
human-review queues, plus RAG/agent/safety metrics and eval statistics.
"""
from .core import (
    EvalCase, load_dataset, dataset_stats, dataset_fingerprint,
    run_check, contains_phrase, HeuristicJudge, LLMJudge, pairwise_heuristic,
    parse_judge_result, run_eval, recompute_run_aggregates, RunResult,
    GateConfig, evaluate_gate, compare_runs,
    OnlineSampler, online_summary, build_review_queue, judge_human_agreement,
)
from .report import markdown_report, html_report
from .prompts import PROMPTS, list_prompts, render_prompt
from . import techniques, credibility, scale, dashboard, webapp
from .dashboard import render_dashboard, write_dashboard, serve_dashboard, explain_run
from .scale import (
    RateLimiter, ResultCache, run_eval_parallel, RunStore, dataset_diff,
    flipped_cases, import_traces, traces_to_cases, export_run_jsonl,
    AnthropicJudge, GeminiJudge, OllamaJudge, ollama_target,
)
from .credibility import (
    redact_pii, detect_injection, sanitize_for_judge, sanitize_field_for_judge,
    HashEmbeddings,
    SentenceTransformerEmbeddings, OpenAICompatibleEmbeddings,
    best_embedding_provider, PRICING_PER_1M, Usage, count_tokens,
    usage_from_response, run_repeated, load_calibration_set, calibrate_judge,
)
from .techniques import (
    token_f1, rouge_l, bleu, semantic_similarity, edit_similarity,
    faithfulness, answer_relevance, context_precision_recall, citation_present,
    toxicity_score, refusal_detected, wilson_ci, bootstrap_ci, mcnemar,
    calibration_ece, drift_psi, self_consistency, perturbations, robustness,
    near_duplicates, leakage_check, trajectory_eval, fairness_disparity,
    rouge_n, meteor, chrf, distinct_n, repetition_rate, compression_ratio,
    perplexity, exact_match_rate, classification_metrics, roc_auc,
    average_precision, log_loss, brier_score, hit_rate_at_k, mrr,
    mean_average_precision, ndcg_at_k, percentile, latency_percentiles,
    score_distribution, throughput, PARAMETERS, list_parameters,
)

__version__ = "3.3.0"
__all__ = [
    "EvalCase", "load_dataset", "dataset_stats", "dataset_fingerprint",
    "run_check", "contains_phrase", "HeuristicJudge", "LLMJudge",
    "pairwise_heuristic", "parse_judge_result", "recompute_run_aggregates",
    "run_eval", "RunResult", "GateConfig", "evaluate_gate", "compare_runs",
    "OnlineSampler", "online_summary", "build_review_queue",
    "judge_human_agreement", "markdown_report", "html_report",
    "PROMPTS", "list_prompts", "render_prompt", "techniques",
    "token_f1", "rouge_l", "bleu", "semantic_similarity", "edit_similarity",
    "faithfulness", "answer_relevance", "context_precision_recall",
    "citation_present", "toxicity_score", "refusal_detected", "wilson_ci",
    "bootstrap_ci", "mcnemar", "calibration_ece", "drift_psi",
    "self_consistency", "perturbations", "robustness", "near_duplicates", "leakage_check", "trajectory_eval", "fairness_disparity",
    "rouge_n", "meteor", "chrf", "distinct_n", "repetition_rate",
    "compression_ratio", "perplexity", "exact_match_rate",
    "classification_metrics", "roc_auc", "average_precision", "log_loss",
    "brier_score", "hit_rate_at_k", "mrr", "mean_average_precision",
    "ndcg_at_k", "percentile", "latency_percentiles", "score_distribution",
    "throughput", "PARAMETERS", "list_parameters", "credibility",
    "redact_pii", "detect_injection", "sanitize_for_judge",
    "sanitize_field_for_judge", "HashEmbeddings",
    "SentenceTransformerEmbeddings", "OpenAICompatibleEmbeddings",
    "best_embedding_provider", "PRICING_PER_1M", "Usage", "count_tokens",
    "usage_from_response", "run_repeated", "load_calibration_set",
    "calibrate_judge", "scale", "RateLimiter", "ResultCache",
    "run_eval_parallel", "RunStore", "dataset_diff", "flipped_cases",
    "import_traces", "traces_to_cases", "export_run_jsonl",
    "AnthropicJudge", "GeminiJudge", "OllamaJudge", "ollama_target",
    "dashboard", "render_dashboard", "write_dashboard", "serve_dashboard",
    "explain_run", "webapp",
    "__version__",
]
