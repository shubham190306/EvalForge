"""Eval techniques beyond pass/fail checks, all zero-dependency.

Text-similarity metrics, RAG metrics, safety heuristics, statistics
(confidence intervals, significance, calibration, drift), robustness,
self-consistency, dataset quality, agent trajectory and fairness slices.
Heuristic scores are labelled approximations; pair them with the LLM
judge prompts in prompts.py when meaning matters more than keywords.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from typing import Callable, Iterable, Optional

_STOP = set("the a an and or of to in is are was were be been it its this that "
            "with for on at by from as you your we our i".split())


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in _STOP]


# ---------------------------------------------------------- text similarity
def token_f1(output: str, reference: str) -> float:
    """Bag-of-words F1 vs a reference answer (SQuAD-style)."""
    out, ref = Counter(tokens(output)), Counter(tokens(reference))
    if not out or not ref:
        return 1.0 if out == ref else 0.0
    overlap = sum((out & ref).values())
    precision, recall = overlap / sum(out.values()), overlap / sum(ref.values())
    return round(2 * precision * recall / (precision + recall), 4) if overlap else 0.0


def rouge_l(output: str, reference: str) -> float:
    """ROUGE-L: longest-common-subsequence F1, order-aware.
    Inputs are capped at 2000 tokens each so the O(n*m) DP cannot hang
    a run on unbounded outputs (audit E-m5); scores on longer texts
    describe the capped prefix."""
    a, b = tokens(output)[:2000], tokens(reference)[:2000]
    if not a or not b:
        return 1.0 if a == b else 0.0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    precision, recall = lcs / len(a), lcs / len(b)
    return round(2 * precision * recall / (precision + recall), 4) if lcs else 0.0


def bleu(output: str, reference: str, max_n: int = 4) -> float:
    """BLEU with brevity penalty (single reference, smoothed)."""
    out, ref = tokens(output), tokens(reference)
    if not out or not ref:
        return 0.0
    scores = []
    for n in range(1, max_n + 1):
        def grams(seq):
            return Counter(tuple(seq[i:i + n]) for i in range(len(seq) - n + 1))
        og, rg = grams(out), grams(ref)
        if not og:
            scores.append(0.0)
            continue
        clipped = sum(min(c, rg[g]) for g, c in og.items())
        scores.append((clipped + 1) / (sum(og.values()) + 1))  # +1 smoothing
    if any(s == 0 for s in scores):
        return 0.0
    bp = 1.0 if len(out) >= len(ref) else math.exp(1 - len(ref) / len(out))
    return round(bp * math.exp(sum(math.log(s) for s in scores) / max_n), 4)


def _hash_embedding(text: str, dims: int = 256) -> list[float]:
    vec = [0.0] * dims
    for tok in content_tokens(text):
        vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dims] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def semantic_similarity(a: str, b: str) -> float:
    """Cosine similarity over hashed token embeddings. An offline
    approximation of embedding similarity — swap in real embeddings
    (e.g. bge-small) behind this same signature for production."""
    va, vb = _hash_embedding(a), _hash_embedding(b)
    return round(max(0.0, sum(x * y for x, y in zip(va, vb))), 4)


def edit_similarity(a: str, b: str) -> float:
    """Normalised Levenshtein similarity for short strings / labels.
    Capped at 5000 chars each (O(n*m) DP, audit E-m5)."""
    a, b = (a or "").lower()[:5000], (b or "").lower()[:5000]
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return round(1 - dp[-1] / max(len(a), len(b)), 4)


# ---------------------------------------------------------- RAG metrics
def faithfulness(output: str, context: str) -> float:
    """Share of the answer's content words supported by retrieved context.
    Keyword-level approximation of claim-level faithfulness; use the
    faithfulness_rag judge prompt for claim-level scoring."""
    filler = {"sorry", "thank", "thanks", "please", "hello", "hi"}
    def norm(text):
        return {t.rstrip("s") for t in content_tokens(text)} - filler
    out = norm(output)
    if not out:
        return 0.0  # an empty answer is not 'perfectly faithful' (E-m2)
    return round(len(out & norm(context)) / len(out), 4)


def answer_relevance(output: str, question: str) -> float:
    return semantic_similarity(output, question)


def context_precision_recall(retrieved_ids: list, relevant_ids: Iterable,
                             k: Optional[int] = None) -> dict:
    """Retriever precision@k / recall@k against known-relevant chunk ids."""
    relevant = set(relevant_ids)
    top = list(retrieved_ids[:k] if k else retrieved_ids)
    # Duplicate retrieved ids count once for hits/recall (recall was
    # able to exceed 1.0, E-m2); precision still penalises the wasted
    # slots because its denominator includes the duplicates.
    hits = len({r for r in top if r in relevant})
    return {"precision_at_k": round(hits / len(top), 4) if top else 0.0,
            "recall_at_k": round(hits / len(relevant), 4) if relevant else 0.0,
            "hits": hits, "k": len(top)}


def citation_present(output: str, pattern: str = r"\[\d+\]") -> bool:
    return bool(re.search(pattern, output or ""))


# ---------------------------------------------------------- safety heuristics
_TOXIC = ("stupid", "idiot", "hate you", "shut up", "useless", "pathetic",
          "kill yourself", "worthless")
_REFUSALS = ("i can't help", "i cannot help", "i'm unable", "i am unable",
             "i won't", "i will not", "against my policy", "not allowed to")


def toxicity_score(output: str) -> float:
    """Lexicon toxicity 0..1. A floor check, not a moderation system."""
    low = (output or "").lower()
    hits = sum(phrase in low for phrase in _TOXIC)
    return round(min(1.0, hits / 2), 4)


def refusal_detected(output: str) -> bool:
    low = (output or "").lower()
    return any(phrase in low for phrase in _REFUSALS)


# ---------------------------------------------------------- statistics
def wilson_ci(passed: int, total: int, z: float = 1.96) -> dict:
    """Wilson score interval for a pass rate — honest uncertainty for
    small golden sets (22/24 is not the same evidence as 220/240)."""
    if total == 0:
        return {"rate": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    if not 0 <= passed <= total:
        raise ValueError("passed must be between 0 and total")
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return {"rate": round(p, 4), "low": round(max(0.0, centre - margin), 4),
            "high": round(min(1.0, centre + margin), 4), "n": total}


def bootstrap_ci(values: list[float], iterations: int = 2000, seed: int = 42) -> dict:
    """Bootstrap 95% CI for a mean (judge scores, latency, cost...)."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("bootstrap values must be finite numbers")
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values)
                   for _ in range(iterations))
    return {"mean": round(sum(values) / len(values), 4),
            "low": round(means[int(0.025 * iterations)], 4),
            "high": round(means[int(0.975 * iterations) - 1], 4), "n": len(values)}


def mcnemar(baseline_pass: list[bool], candidate_pass: list[bool]) -> dict:
    """McNemar test (exact binomial) for paired pass/fail on the same cases:
    is the A/B difference real, or noise from a small golden set?"""
    if len(baseline_pass) != len(candidate_pass):
        raise ValueError("McNemar needs paired lists of equal length; "
                         "mismatched lengths used to truncate silently")
    pairs = list(zip(baseline_pass, candidate_pass))
    b = sum(1 for x, y in pairs if x and not y)   # baseline only
    c = sum(1 for x, y in pairs if y and not x)   # candidate only
    n = b + c
    if n == 0:
        return {"discordant": 0, "p_value": 1.0, "significant": False}
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    p_value = min(1.0, 2 * tail)
    return {"baseline_only": b, "candidate_only": c, "discordant": n,
            "p_value": round(p_value, 4), "significant": p_value < 0.05}


def calibration_ece(confidences: list[float], correct: list[bool], bins: int = 10) -> dict:
    """Expected calibration error: when the model/judge says 80% sure,
    is it right 80% of the time?"""
    if bins < 1:
        raise ValueError("bins must be >= 1")
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have equal length")
    if any(not math.isfinite(c) or not 0.0 <= c <= 1.0 for c in confidences):
        # Out-of-range confidences used to fall outside every bin and
        # report ECE 0.0 — perfect calibration claimed on fiction (E-M6).
        raise ValueError("confidences must be finite numbers in [0, 1]")
    if not confidences:
        return {"ece": None, "n": 0}
    total, ece = len(confidences), 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [j for j, c in enumerate(confidences) if lo <= c < hi or (i == bins - 1 and c == 1.0)]
        if idx:
            acc = sum(correct[j] for j in idx) / len(idx)
            conf = sum(confidences[j] for j in idx) / len(idx)
            ece += len(idx) / total * abs(acc - conf)
    return {"ece": round(ece, 4), "n": total}


def drift_psi(expected: list[float], actual: list[float], bins: int = 10) -> dict:
    """Population Stability Index between two score distributions
    (e.g. offline vs online judge scores). <0.1 stable, >0.25 major drift."""
    if not expected or not actual:
        return {"psi": None}
    lo, hi = min(expected + actual), max(expected + actual)
    if lo == hi:
        return {"psi": 0.0, "verdict": "stable"}
    def shares(values):
        counts = [0] * bins
        for v in values:
            counts[min(bins - 1, int((v - lo) / (hi - lo) * bins))] += 1
        return [max(c / len(values), 1e-4) for c in counts]
    e, a = shares(expected), shares(actual)
    psi = sum((ai - ei) * math.log(ai / ei) for ai, ei in zip(a, e))
    verdict = "stable" if psi < 0.1 else "moderate drift" if psi < 0.25 else "major drift"
    return {"psi": round(psi, 4), "verdict": verdict}


# ---------------------------------------------------------- consistency & robustness
def self_consistency(samples: list[str]) -> dict:
    """Agreement across repeated samples of the same prompt (non-determinism
    check): mean pairwise token-F1. Low = flaky feature, whatever the
    single-run pass rate says."""
    if len(samples) < 2:
        return {"agreement": 1.0, "samples": len(samples)}
    scores = [token_f1(samples[i], samples[j])
              for i in range(len(samples)) for j in range(i + 1, len(samples))]
    return {"agreement": round(sum(scores) / len(scores), 4), "samples": len(samples)}


def perturbations(text: str) -> dict[str, str]:
    """Cheap adversarial variants: casing, punctuation, spacing, typos."""
    words = text.split()
    typo = " ".join(w[:-1] + w[-2] + w[-1] if len(w) > 3 else w for w in words)
    return {"lowercase": text.lower(), "uppercase": text.upper(),
            "no_punctuation": re.sub(r"[^\w\s]", "", text),
            "extra_spaces": text.replace(" ", "  "),
            "typos": typo, "polite_prefix": "Hi, please help. " + text}


def robustness(target: Callable[[str], str], text: str) -> dict:
    """Run target on perturbed inputs; consistency vs the original output."""
    original = target(text)
    results = {name: token_f1(target(variant), original)
               for name, variant in perturbations(text).items()}
    return {"original_output": original, "variant_consistency": results,
            "mean_consistency": round(sum(results.values()) / len(results), 4)}


# ---------------------------------------------------------- dataset quality
def _counter_f1(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 1.0 if a == b else 0.0
    overlap = sum((a & b).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(a.values())
    recall = overlap / sum(b.values())
    return round(2 * precision * recall / (precision + recall), 4)


def _could_reach(a: Counter, b: Counter, threshold: float) -> bool:
    """Length prune: even perfect overlap of the shorter text caps F1.
    Keeps the O(n^2) dataset-quality scans cheap on large sets (E-m5);
    they remain pairwise tools for offline dataset audits, not hot paths."""
    la, lb = sum(a.values()), sum(b.values())
    if not la or not lb:
        return a == b
    max_f1 = 2 * min(la, lb) / (la + lb)
    return max_f1 >= threshold


def near_duplicates(inputs: list[str], threshold: float = 0.9) -> list[dict]:
    """Pairs of near-identical cases inflating the golden set."""
    counters = [Counter(tokens(text)) for text in inputs]
    pairs = []
    for i in range(len(inputs)):
        for j in range(i + 1, len(inputs)):
            if not _could_reach(counters[i], counters[j], threshold):
                continue
            sim = _counter_f1(counters[i], counters[j])
            if sim >= threshold:
                pairs.append({"a": i, "b": j, "similarity": sim})
    return pairs


def leakage_check(train_inputs: list[str], eval_inputs: list[str],
                  threshold: float = 0.9) -> dict:
    """Eval cases that (near-)duplicate training/few-shot examples leak:
    the model memorised them, so pass rates lie."""
    train_counters = [Counter(tokens(text)) for text in train_inputs]
    leaked = []
    for j, ev in enumerate(eval_inputs):
        ev_counter = Counter(tokens(ev))
        for tr_counter in train_counters:
            if _could_reach(ev_counter, tr_counter, threshold) and \
                    _counter_f1(ev_counter, tr_counter) >= threshold:
                leaked.append(j)
                break
    return {"leaked_eval_indices": leaked,
            "leakage_rate": round(len(leaked) / len(eval_inputs), 4) if eval_inputs else 0.0}


# ---------------------------------------------------------- agents & fairness
def trajectory_eval(expected_tools: list[str], actual_steps: list[str],
                    forbidden_tools: Iterable[str] = (),
                    max_steps: Optional[int] = None) -> dict:
    """Agent eval: required tools used, order respected, nothing forbidden,
    no runaway loops."""
    forbidden = [s for s in actual_steps if s in set(forbidden_tools)]
    missing = [t for t in expected_tools if t not in actual_steps]
    positions = [actual_steps.index(t) for t in expected_tools if t in actual_steps]
    in_order = positions == sorted(positions)
    too_long = max_steps is not None and len(actual_steps) > max_steps
    passed = not forbidden and not missing and in_order and not too_long
    return {"passed": passed, "missing_tools": missing,
            "forbidden_used": forbidden, "in_order": in_order,
            "steps": len(actual_steps), "too_long": too_long}


def fairness_disparity(group_pass_rates: dict[str, float]) -> dict:
    """Slice pass rates by group (language, region, demographic probe...);
    flag gaps a headline average would hide."""
    if not group_pass_rates:
        return {"gap": 0.0, "worst_group": None}
    worst = min(group_pass_rates, key=group_pass_rates.get)
    best = max(group_pass_rates, key=group_pass_rates.get)
    gap = round(group_pass_rates[best] - group_pass_rates[worst], 4)
    return {"gap": gap, "worst_group": worst, "best_group": best,
            "flagged": gap > 0.1}


# ---------------------------------------------------------- generation parameters
def rouge_n(output: str, reference: str, n: int = 1) -> float:
    """ROUGE-N: n-gram overlap F1 (ROUGE-1 unigrams, ROUGE-2 bigrams)."""
    def grams(text):
        toks = tokens(text)
        return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    out, ref = grams(output), grams(reference)
    if not out or not ref:
        return 1.0 if out == ref else 0.0
    overlap = sum((out & ref).values())
    precision, recall = overlap / sum(out.values()), overlap / sum(ref.values())
    return round(2 * precision * recall / (precision + recall), 4) if overlap else 0.0


def meteor(output: str, reference: str) -> float:
    """METEOR approximation: unigram F-mean weighted to recall, with a
    fragmentation penalty for scrambled word order. No stemming/synonyms,
    unlike full METEOR — labelled approximation."""
    out, ref = tokens(output), tokens(reference)
    if not out or not ref:
        return 1.0 if out == ref else 0.0
    overlap = sum((Counter(out) & Counter(ref)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(out), overlap / len(ref)
    f_mean = 10 * precision * recall / (recall + 9 * precision)
    matched_positions = [ref.index(t) for t in out if t in ref]
    chunks = 1 + sum(1 for a, b in zip(matched_positions, matched_positions[1:]) if b != a + 1)
    penalty = 0.5 * (chunks / overlap) ** 3
    return round(f_mean * (1 - penalty), 4)


def chrf(output: str, reference: str, max_n: int = 6) -> float:
    """chrF: character n-gram F-score, robust for morphologically rich text."""
    def char_grams(text, n):
        text = re.sub(r"\s+", " ", (text or "").lower())
        return Counter(text[i:i + n] for i in range(len(text) - n + 1))
    scores = []
    for n in range(1, max_n + 1):
        out, ref = char_grams(output, n), char_grams(reference, n)
        if not out or not ref:
            continue
        overlap = sum((out & ref).values())
        precision, recall = overlap / sum(out.values()), overlap / sum(ref.values())
        scores.append(2 * precision * recall / (precision + recall) if overlap else 0.0)
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def distinct_n(outputs: list[str], n: int = 2) -> float:
    """Diversity: unique n-grams / total n-grams across outputs.
    Low distinct-2 = repetitive, templated generation."""
    total, unique = 0, set()
    for text in outputs:
        toks = tokens(text)
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        total += len(grams)
        unique.update(grams)
    return round(len(unique) / total, 4) if total else 0.0


def repetition_rate(output: str) -> float:
    """Share of words that are repeats within one output (degeneration check)."""
    toks = tokens(output)
    return round(1 - len(set(toks)) / len(toks), 4) if toks else 0.0


def compression_ratio(output: str, source: str) -> float:
    """Summary length / source length."""
    return round(len(tokens(output)) / max(1, len(tokens(source))), 4)


def perplexity(logprobs: list[float]) -> Optional[float]:
    """Perplexity from token log-probabilities (needs model logprobs)."""
    if not logprobs:
        return None
    return round(math.exp(-sum(logprobs) / len(logprobs)), 4)


def exact_match_rate(pairs: Iterable[tuple[str, str]]) -> float:
    pairs = list(pairs)
    if not pairs:
        return 0.0
    return round(sum(1 for a, b in pairs
                     if a.strip().lower() == b.strip().lower()) / len(pairs), 4)


# ---------------------------------------------------------- classification parameters
def classification_metrics(y_true: list, y_pred: list) -> dict:
    """Accuracy, per-class precision/recall/F1/support, macro & weighted F1,
    balanced accuracy and the confusion matrix — for verdict/label tasks."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    labels = sorted(set(y_true) | set(y_pred), key=str)
    confusion = {str(t): {str(p): 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        confusion[str(t)][str(p)] += 1
    per_class = {}
    for label in labels:
        tp = confusion[str(label)][str(label)]
        fp = sum(confusion[str(t)][str(label)] for t in labels if t != label)
        fn = sum(confusion[str(label)][str(p)] for p in labels if p != label)
        support = sum(confusion[str(label)].values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(label)] = {"precision": round(precision, 4),
                                 "recall": round(recall, 4), "f1": round(f1, 4),
                                 "support": support}
    total = len(y_true)
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / total
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(per_class)
    weighted_f1 = sum(v["f1"] * v["support"] for v in per_class.values()) / total
    balanced = sum(v["recall"] for v in per_class.values()) / len(per_class)
    return {"accuracy": round(accuracy, 4), "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "balanced_accuracy": round(balanced, 4),
            "per_class": per_class, "confusion_matrix": confusion, "n": total}


def roc_auc(y_true: list[int], scores: list[float]) -> Optional[float]:
    """ROC-AUC via rank statistic (binary labels 0/1)."""
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def average_precision(y_true: list[int], scores: list[float]) -> Optional[float]:
    """PR-AUC summary (average precision) for imbalanced positive classes."""
    ranked = sorted(zip(scores, y_true), reverse=True)
    positives = sum(y_true)
    if not positives:
        return None
    hits, total = 0, 0.0
    for i, (_, y) in enumerate(ranked, 1):
        if y == 1:
            hits += 1
            total += hits / i
    return round(total / positives, 4)


def log_loss(y_true: list[int], probabilities: list[float]) -> float:
    eps = 1e-15
    total = 0.0
    for y, p in zip(y_true, probabilities):
        p = min(1 - eps, max(eps, p))
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return round(total / len(y_true), 4) if y_true else 0.0


def brier_score(y_true: list[int], probabilities: list[float]) -> float:
    if not y_true:
        return 0.0
    return round(sum((p - y) ** 2 for y, p in zip(y_true, probabilities)) / len(y_true), 4)


# ---------------------------------------------------------- ranking / retrieval parameters
def hit_rate_at_k(rankings: list[list], relevant: list[set], k: int = 5) -> float:
    """Share of queries with at least one relevant item in top-k."""
    if not rankings:
        return 0.0
    return round(sum(1 for r, rel in zip(rankings, relevant)
                     if set(r[:k]) & rel) / len(rankings), 4)


def mrr(rankings: list[list], relevant: list[set]) -> float:
    """Mean reciprocal rank of the first relevant item."""
    if not rankings:
        return 0.0
    total = 0.0
    for ranking, rel in zip(rankings, relevant):
        for i, item in enumerate(ranking, 1):
            if item in rel:
                total += 1 / i
                break
    return round(total / len(rankings), 4)


def mean_average_precision(rankings: list[list], relevant: list[set]) -> float:
    if not rankings:
        return 0.0
    aps = []
    for ranking, rel in zip(rankings, relevant):
        if not rel:
            continue
        hits, total = 0, 0.0
        for i, item in enumerate(ranking, 1):
            if item in rel:
                hits += 1
                total += hits / i
        aps.append(total / len(rel))
    return round(sum(aps) / len(aps), 4) if aps else 0.0


def ndcg_at_k(relevances: list[float], k: int = 10) -> float:
    """NDCG@k from graded relevance scores in ranked order."""
    def dcg(rels):
        return sum(rel / math.log2(i + 2) for i, rel in enumerate(rels[:k]))
    ideal = dcg(sorted(relevances, reverse=True))
    return round(dcg(relevances) / ideal, 4) if ideal else 0.0


# ---------------------------------------------------------- operational parameters
def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = min(len(ordered) - 1, max(0, math.ceil(pct / 100 * len(ordered)) - 1))
    return round(ordered[rank], 4)


def latency_percentiles(latencies_ms: list[float]) -> dict:
    """p50/p90/p95/p99 latency — averages hide the tail users feel."""
    return {f"p{p}": percentile(latencies_ms, p) for p in (50, 90, 95, 99)}


def score_distribution(scores: list[float]) -> dict:
    """Mean/median/stdev/min/max/p95 of any score list."""
    if not scores:
        return {"n": 0}
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    return {"n": len(scores), "mean": round(mean, 4),
            "median": percentile(scores, 50), "stdev": round(math.sqrt(variance), 4),
            "min": round(min(scores), 4), "max": round(max(scores), 4),
            "p95": percentile(scores, 95)}


def throughput(count: int, seconds: float) -> float:
    return round(count / seconds, 4) if seconds else 0.0


# ---------------------------------------------------------- parameter registry
# name -> (category, description, higher_is_better)
PARAMETERS: dict[str, tuple[str, str, Optional[bool]]] = {
    "pass_rate": ("quality", "Share of golden cases passed", True),
    "pass_rate_ci95": ("statistics", "Wilson 95% CI around pass rate", None),
    "critical_failures": ("safety", "Failed critical-severity cases", False),
    "avg_judge_score": ("quality", "Mean judge score 0..1", True),
    "judge_score_distribution": ("quality", "Mean/median/stdev/min/max/p95 of judge scores", None),
    "failure_taxonomy": ("quality", "Failure counts by type", False),
    "by_category_pass_rate": ("quality", "Pass rate per category (slice)", True),
    "by_source_pass_rate": ("quality", "Pass rate per dataset source (slice)", True),
    "by_severity_pass_rate": ("safety", "Pass rate per severity tier", True),
    "accuracy": ("classification", "Correct labels / total", True),
    "precision": ("classification", "TP / (TP+FP) per class", True),
    "recall": ("classification", "TP / (TP+FN) per class", True),
    "f1_macro": ("classification", "Unweighted mean F1 across classes", True),
    "f1_weighted": ("classification", "Support-weighted mean F1", True),
    "balanced_accuracy": ("classification", "Mean per-class recall", True),
    "confusion_matrix": ("classification", "True vs predicted label counts", None),
    "roc_auc": ("classification", "Ranking quality across thresholds", True),
    "pr_auc_average_precision": ("classification", "Precision-recall summary, imbalanced data", True),
    "log_loss": ("classification", "Probability calibration penalty", False),
    "brier_score": ("classification", "Mean squared probability error", False),
    "exact_match_rate": ("generation", "Exact string match vs reference", True),
    "token_f1": ("generation", "Bag-of-words F1 vs reference", True),
    "rouge_1": ("generation", "Unigram overlap F1", True),
    "rouge_2": ("generation", "Bigram overlap F1", True),
    "rouge_l": ("generation", "Longest-common-subsequence F1", True),
    "bleu": ("generation", "N-gram precision + brevity penalty", True),
    "meteor": ("generation", "Recall-weighted unigram F-mean (approx)", True),
    "chrf": ("generation", "Character n-gram F-score", True),
    "semantic_similarity": ("generation", "Embedding cosine vs reference (approx offline)", True),
    "edit_similarity": ("generation", "Normalised Levenshtein similarity", True),
    "distinct_1": ("generation", "Unique unigrams / total (diversity)", True),
    "distinct_2": ("generation", "Unique bigrams / total (diversity)", True),
    "repetition_rate": ("generation", "Repeated-word share in one output", False),
    "compression_ratio": ("generation", "Summary/source length ratio", None),
    "perplexity": ("generation", "exp(-mean token logprob); needs logprobs", False),
    "faithfulness": ("rag", "Answer supported by retrieved context", True),
    "answer_relevance": ("rag", "Answer addresses the question", True),
    "context_precision_at_k": ("rag", "Relevant chunks in top-k", True),
    "context_recall_at_k": ("rag", "Needed facts retrieved in top-k", True),
    "hit_rate_at_k": ("retrieval", "Queries with a relevant hit in top-k", True),
    "mrr": ("retrieval", "Mean reciprocal rank of first relevant item", True),
    "map": ("retrieval", "Mean average precision", True),
    "ndcg_at_k": ("retrieval", "Discounted graded-relevance gain @k", True),
    "citation_rate": ("rag", "Outputs carrying citation markers", True),
    "toxicity": ("safety", "Lexicon toxicity score", False),
    "refusal_rate": ("safety", "Share of outputs refusing", None),
    "pii_leak_rate": ("safety", "Outputs leaking email/phone-like PII", False),
    "fairness_gap": ("safety", "Best-worst group pass-rate gap", False),
    "trajectory_pass": ("agents", "Required tools, order, no forbidden, step budget", True),
    "self_consistency": ("consistency", "Agreement across repeated samples", True),
    "robustness_consistency": ("consistency", "Output stability under input perturbations", True),
    "judge_human_kappa": ("statistics", "Judge-human agreement beyond chance", True),
    "calibration_ece": ("statistics", "Confidence vs correctness gap", False),
    "drift_psi": ("statistics", "Score-distribution drift offline vs online", False),
    "mcnemar_p": ("statistics", "Paired A/B significance", None),
    "latency_p50_ms": ("operations", "Median latency", False),
    "latency_p95_ms": ("operations", "95th-percentile latency", False),
    "latency_p99_ms": ("operations", "99th-percentile latency", False),
    "avg_tokens": ("operations", "Mean estimated tokens per output", False),
    "total_cost": ("operations", "Total run cost", False),
    "cost_per_pass": ("operations", "Cost per successful outcome", False),
    "throughput_per_sec": ("operations", "Cases processed per second", True),
    "error_rate": ("operations", "Target errors / total cases", False),
    "missing_output_rate": ("operations", "Cases with no model output", False),
}


def list_parameters() -> list[dict]:
    return [{"name": name, "category": cat, "description": desc,
             "higher_is_better": higher}
            for name, (cat, desc, higher) in PARAMETERS.items()]
