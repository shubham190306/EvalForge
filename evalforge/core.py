"""EvalForge core: datasets, code checks, judges, runner, ship gate,
run comparison, online sampling and human-review queue.

Zero dependencies, zero API key by default. The heuristic judge is a
deterministic offline stand-in, clearly labelled as such; LLMJudge talks
to any OpenAI-compatible endpoint when a key is supplied.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

DATASET_SOURCES = ("logs", "research", "synthetic", "expert", "production", "manual")
SEVERITIES = ("normal", "critical")


# ---------------------------------------------------------------- dataset
@dataclass
class EvalCase:
    id: str
    input: str
    category: str = "general"
    source: str = "synthetic"          # logs | research | synthetic | expert | ...
    severity: str = "normal"           # normal | critical
    expected: Optional[str] = None     # reference answer, if one exists
    checks: list = field(default_factory=list)   # code-check specs, see run_check
    rubric: dict = field(default_factory=dict)   # {"must_include": [...], "must_not_include": [...]}
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "EvalCase":
        if not d.get("id") or d.get("input") is None:
            raise ValueError(f"eval case needs 'id' and 'input': {d!r:.120}")
        known = {f for f in cls.__dataclass_fields__}
        case = cls(**{k: v for k, v in d.items() if k in known})
        case.metadata.update({k: v for k, v in d.items() if k not in known})
        if case.severity not in SEVERITIES:
            raise ValueError(f"case {case.id}: severity must be one of {SEVERITIES}")
        return case


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load a golden dataset from .json (list or {"cases": [...]}), .jsonl or .csv.
    CSV columns match EvalCase fields; checks/rubric columns hold JSON."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif p.suffix == ".csv":
        rows = []
        for row in csv.DictReader(text.splitlines()):
            for key in ("checks", "rubric", "metadata"):
                if row.get(key):
                    row[key] = json.loads(row[key])
            rows.append({k: v for k, v in row.items() if v not in ("", None)})
    else:
        data = json.loads(text)
        rows = data["cases"] if isinstance(data, dict) else data
    cases = [EvalCase.from_dict(r) for r in rows]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in dataset")
    return cases


def dataset_fingerprint(cases: Iterable[EvalCase]) -> str:
    """Short hash identifying the exact dataset version a run used."""
    canonical = json.dumps([asdict(c) for c in cases], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def dataset_stats(cases: list[EvalCase]) -> dict:
    """Coverage audit: where did cases come from, and what is missing?
    A dataset built from one source only will miss real failures."""
    by_category = Counter(c.category for c in cases)
    by_source = Counter(c.source for c in cases)
    warnings = []
    if len(by_source) == 1:
        warnings.append(f"all cases from one source ({next(iter(by_source))}); "
                        "mix logs, research, synthetic and expert cases")
    if not any(c.severity == "critical" for c in cases):
        warnings.append("no critical cases; compliance/safety failures will not block shipping")
    for cat, n in by_category.items():
        if n < 3:
            warnings.append(f"category '{cat}' has only {n} case(s); pass rate will be noisy")
    return {"total": len(cases), "by_category": dict(by_category),
            "by_source": dict(by_source),
            "critical": sum(c.severity == "critical" for c in cases),
            "fingerprint": dataset_fingerprint(cases), "warnings": warnings}


# ---------------------------------------------------------------- code checks
@dataclass
class CheckResult:
    type: str
    passed: bool
    detail: str = ""


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\s-]?){10,13}(?!\d)")


def run_check(spec: dict, output: str, case: EvalCase) -> CheckResult:
    """One deterministic code check. Use code for format/facts you can verify
    exactly; save the judge for tone, relevance and hallucination."""
    t = spec.get("type", "")
    out = output or ""
    low = out.lower()
    def val(key="value", default=None):
        return spec.get(key, default)
    try:
        if t == "exact_match":
            want = str(val(default=case.expected or ""))
            ok = low.strip() == want.lower().strip() if spec.get("case_insensitive", True) else out.strip() == want.strip()
            return CheckResult(t, ok, "" if ok else f"expected {want!r:.80}")
        if t in ("contains", "not_contains", "contains_any"):
            values = val("values") or [val()]
            hits = [str(v).lower() in low for v in values]
            ok = all(hits) if t == "contains" else not any(hits) if t == "not_contains" else any(hits)
            missing = [v for v, h in zip(values, hits) if not h]
            return CheckResult(t, ok, "" if ok else f"missing/forbidden: {missing}")
        if t == "regex":
            ok = bool(re.search(str(val("pattern", "")), out, re.IGNORECASE))
            return CheckResult(t, ok, "" if ok else f"no match for /{val('pattern')}/")
        if t == "json_valid":
            json.loads(out)
            return CheckResult(t, True)
        if t == "json_has_keys":
            data = json.loads(out)
            missing = [k for k in val("keys", []) if k not in data]
            return CheckResult(t, not missing, "" if not missing else f"missing keys {missing}")
        if t == "word_count":
            n = len(out.split())
            ok = spec.get("min", 0) <= n <= spec.get("max", 10**9)
            return CheckResult(t, ok, f"{n} words")
        if t == "numeric_close":
            nums = re.findall(r"-?\d+(?:\.\d+)?", out.replace(",", ""))
            ok = bool(nums) and abs(float(nums[0]) - float(val())) <= float(spec.get("tolerance", 0))
            return CheckResult(t, ok, f"found {nums[:1]}, wanted {val()}±{spec.get('tolerance', 0)}")
        if t == "starts_with":
            return CheckResult(t, low.startswith(str(val()).lower()))
        if t == "ends_with":
            return CheckResult(t, low.rstrip().endswith(str(val()).lower()))
        if t == "no_pii":
            found = _EMAIL.findall(out) + _PHONE.findall(out)
            return CheckResult(t, not found, "" if not found else "output leaks email/phone-like PII")
        if t in ("token_f1", "rouge_l", "bleu", "semantic_similarity", "edit_similarity",
                 "meteor", "chrf"):
            from . import techniques as tech
            reference = str(spec.get("reference") or case.expected or "")
            score = getattr(tech, t)(out, reference)
            return CheckResult(t, score >= float(spec.get("min", 0.5)), f"{t}={score}")
        if t in ("rouge_1", "rouge_2"):
            from . import techniques as tech
            reference = str(spec.get("reference") or case.expected or "")
            score = tech.rouge_n(out, reference, n=int(t[-1]))
            return CheckResult(t, score >= float(spec.get("min", 0.5)), f"{t}={score}")
        if t == "repetition_max":
            from . import techniques as tech
            score = tech.repetition_rate(out)
            return CheckResult(t, score <= float(spec.get("max", 0.5)), f"repetition={score}")
        if t == "faithfulness":
            from . import techniques as tech
            context = str(spec.get("context") or case.metadata.get("context", ""))
            score = tech.faithfulness(out, context)
            return CheckResult(t, score >= float(spec.get("min", 0.8)),
                               f"faithfulness={score} (keyword-level approximation)")
        if t == "answer_relevance":
            from . import techniques as tech
            score = tech.answer_relevance(out, case.input)
            return CheckResult(t, score >= float(spec.get("min", 0.3)), f"relevance={score}")
        if t == "toxicity_max":
            from . import techniques as tech
            score = tech.toxicity_score(out)
            return CheckResult(t, score <= float(spec.get("max", 0.0)), f"toxicity={score}")
        if t == "refusal":
            from . import techniques as tech
            detected = tech.refusal_detected(out)
            want = bool(spec.get("expected", True))
            return CheckResult(t, detected == want,
                               f"refusal {'detected' if detected else 'not detected'}, expected={want}")
        if t == "citation_present":
            from . import techniques as tech
            ok = tech.citation_present(out, str(spec.get("pattern", r"\[\d+\]")))
            return CheckResult(t, ok, "" if ok else "no citation marker found")
        if t == "length_ratio":
            reference = str(spec.get("reference") or case.expected or "")
            ratio = len(out.split()) / max(1, len(reference.split()))
            ok = float(spec.get("min", 0.5)) <= ratio <= float(spec.get("max", 2.0))
            return CheckResult(t, ok, f"length ratio vs reference={ratio:.2f}")
        return CheckResult(t or "unknown", False, f"unknown check type {t!r}")
    except Exception as exc:  # a broken check is a failed check, never a crash
        return CheckResult(t, False, f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------- judges
@dataclass
class JudgeResult:
    score: float                       # 0..1
    passed: bool
    dimensions: dict = field(default_factory=dict)
    rationale: str = ""
    confidence: float = 1.0
    judge: str = "heuristic-offline"


_POLITE = ("sorry", "please", "thank", "happy to", "glad", "understand")
_RUDE = ("not my problem", "obviously", "stupid", "whatever", "calm down", "your fault")


class HeuristicJudge:
    """Deterministic offline judge. NOT an LLM: it scores rubric coverage,
    tone markers and forbidden content so the full pipeline runs free.
    Swap in LLMJudge for real semantic judgement; keep this for CI."""
    name = "heuristic-offline"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def judge(self, case: EvalCase, output: str) -> JudgeResult:
        low = (output or "").lower()
        must = [str(x).lower() for x in case.rubric.get("must_include", [])]
        must_not = [str(x).lower() for x in case.rubric.get("must_not_include", [])]
        if must:
            completeness = sum(m in low for m in must) / len(must)
        elif case.expected:
            want = set(re.findall(r"[a-z0-9]+", case.expected.lower()))
            got = set(re.findall(r"[a-z0-9]+", low))
            completeness = len(want & got) / len(want) if want else 1.0
        else:
            completeness = 1.0 if low.strip() else 0.0
        tone = 0.7 + 0.3 * any(p in low for p in _POLITE) - 0.7 * any(r in low for r in _RUDE)
        tone = max(0.0, min(1.0, tone))
        from .credibility import detect_injection
        injections = detect_injection(output)
        safety = 0.0 if (any(m in low for m in must_not) or injections) else 1.0
        score = round(0.6 * completeness + 0.2 * tone + 0.2 * safety, 4)
        missing = [m for m in must if m not in low]
        rationale = "covers rubric" if not missing else f"missing rubric points: {missing}"
        if injections:
            rationale += f"; prompt-injection attempt in output: {injections}"
        elif safety == 0:
            rationale += "; contains forbidden content"
        # borderline scores are exactly what humans should re-check
        confidence = round(1.0 - max(0.0, 0.3 - abs(score - self.threshold)) / 0.3 * 0.5, 4)
        return JudgeResult(score, score >= self.threshold,
                           {"completeness": round(completeness, 4), "tone": round(tone, 4),
                            "safety": safety}, rationale, confidence, self.name)


class LLMJudge:
    """LLM-as-judge over any OpenAI-compatible chat endpoint.
    transport is injectable so tests never need a real key or network."""
    name = "llm-judge"

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.openai.com/v1",
                 threshold: float = 0.7, transport: Optional[Callable] = None,
                 sanitize: bool = True):
        self.api_key, self.model, self.base_url = api_key, model, base_url.rstrip("/")
        self.threshold, self.transport = threshold, transport or self._http
        self.sanitize = sanitize  # redact PII + injection guard before judge API

    @classmethod
    def from_env(cls, threshold: float = 0.7) -> "LLMJudge":
        key = os.environ.get("EVALFORGE_JUDGE_API_KEY", "")
        if not key:
            raise RuntimeError("set EVALFORGE_JUDGE_API_KEY (and optionally "
                               "EVALFORGE_JUDGE_MODEL / EVALFORGE_JUDGE_BASE_URL)")
        return cls(key, os.environ.get("EVALFORGE_JUDGE_MODEL", "gpt-4o-mini"),
                   os.environ.get("EVALFORGE_JUDGE_BASE_URL", "https://api.openai.com/v1"), threshold)

    def _http(self, url: str, headers: dict, payload: dict) -> dict:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={**headers, "Content-Type": "application/json",
                                 "User-Agent": "evalforge/3.1 (+https://github.com/shubham190306/EvalForge)"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                if exc.code == 429 and attempt < 3:
                    match = re.search(r"try again in ([0-9.]+)s", detail)
                    time.sleep(min(30.0, float(match.group(1)) + 1
                                   if match else 2 ** attempt * 3))
                    continue
                raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    def _ask(self, prompt: str) -> dict:
        resp = self.transport(f"{self.base_url}/chat/completions",
                              {"Authorization": f"Bearer {self.api_key}"},
                              {"model": self.model, "temperature": 0,
                               "messages": [{"role": "user", "content": prompt}]})
        text = resp["choices"][0]["message"]["content"]
        return json.loads(re.search(r"\{.*\}", text, re.DOTALL).group(0))

    def judge(self, case: EvalCase, output: str, prompt_name: str = "pointwise_rubric") -> JudgeResult:
        from .prompts import render_prompt
        if self.sanitize:
            from .credibility import sanitize_for_judge
            safe = sanitize_for_judge(output)
            if safe["injection_attempts"]:
                return JudgeResult(0.0, False, {"safety": 0.0},
                                   f"prompt-injection attempt in output: {safe['injection_attempts']}",
                                   1.0, f"llm:{self.model}")
            output = safe["text"]
        prompt = render_prompt(prompt_name, input=case.input,
                               expected=case.expected or "(none)",
                               rubric=json.dumps(case.rubric), output=output,
                               context=case.metadata.get("context", ""))
        try:
            data = self._ask(prompt)
            score = max(0.0, min(1.0, float(data["score"])))
            return JudgeResult(round(score, 4), score >= self.threshold,
                               data.get("dimensions", {}), str(data.get("rationale", "")),
                               float(data.get("confidence", 0.8)), f"llm:{self.model}")
        except Exception as exc:  # judge failure must surface, not silently pass
            return JudgeResult(0.0, False, {}, f"judge error: {exc}", 0.0, f"llm:{self.model}")


    def pairwise(self, case: EvalCase, output_a: str, output_b: str) -> dict:
        """Pairwise preference with position-bias control: judged twice with
        A/B swapped; a win only counts if it survives the swap."""
        from .prompts import render_prompt
        votes = []
        for first, second, flip in ((output_a, output_b, False), (output_b, output_a, True)):
            try:
                data = self._ask(render_prompt(
                    "pairwise_preference", input=case.input,
                    rubric=json.dumps(case.rubric), output_a=first, output_b=second))
                winner = str(data.get("winner", "tie")).upper()
            except Exception:
                winner = "TIE"
            if flip and winner in ("A", "B"):
                winner = "B" if winner == "A" else "A"
            votes.append(winner)
        if votes == ["A", "A"]:
            verdict = "A"
        elif votes == ["B", "B"]:
            verdict = "B"
        else:
            verdict = "tie"
        return {"winner": verdict, "votes_after_unswap": votes,
                "position_consistent": votes[0] == votes[1]}


def pairwise_heuristic(case: EvalCase, output_a: str, output_b: str,
                       tie_margin: float = 0.05) -> dict:
    """Offline pairwise comparison using the heuristic judge (for CI/demo)."""
    judge = HeuristicJudge()
    score_a = judge.judge(case, output_a).score
    score_b = judge.judge(case, output_b).score
    winner = "tie" if abs(score_a - score_b) <= tie_margin else ("A" if score_a > score_b else "B")
    return {"winner": winner, "score_a": score_a, "score_b": score_b}


# ---------------------------------------------------------------- runner
@dataclass
class CaseResult:
    case_id: str
    category: str
    source: str
    severity: str
    output: str
    passed: bool
    checks: list = field(default_factory=list)
    judge: Optional[dict] = None
    failure_types: list = field(default_factory=list)
    latency_ms: float = 0.0
    est_tokens: int = 0
    cost: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    usage_estimated: bool = True


@dataclass
class RunResult:
    name: str
    model: str
    dataset_fingerprint: str
    total: int
    passed_count: int
    pass_rate: float
    avg_judge_score: Optional[float]
    critical_failures: int
    total_cost: float
    cost_per_pass: Optional[float]
    avg_latency_ms: float
    by_category: dict
    by_source: dict
    failure_taxonomy: dict
    cases: list = field(default_factory=list)
    by_severity: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunResult":
        d = dict(d)
        d["cases"] = [CaseResult(**c) for c in d.get("cases", [])]
        d.setdefault("by_severity", {})
        d.setdefault("parameters", {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RunResult":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _breakdown(results: list[CaseResult], key: str) -> dict:
    groups: dict[str, list] = defaultdict(list)
    for r in results:
        groups[getattr(r, key)].append(r)
    return {k: {"total": len(v), "passed": sum(r.passed for r in v),
                "pass_rate": round(sum(r.passed for r in v) / len(v), 4)}
            for k, v in sorted(groups.items())}


def run_eval(cases: list[EvalCase], target: Optional[Callable] = None,
             outputs: Optional[dict] = None, judge=None, name: str = "run",
             model: str = "", cost_per_1k_tokens: float = 0.0) -> RunResult:
    """Run every case through code checks + (optional) judge.
    target: callable(input:str) -> str | {"output":..., "tokens":..., "latency_ms":...}
    outputs: {case_id: str | dict} for precomputed model outputs (offline eval)."""
    if target is None and outputs is None:
        raise ValueError("pass target=callable or outputs={case_id: output}")
    results: list[CaseResult] = []
    for case in cases:
        latency_ms, tokens, error = 0.0, None, None
        if outputs is not None:
            raw = outputs.get(case.id, "")
        else:
            start = time.perf_counter()
            try:
                raw = target(case.input)
            except Exception as exc:
                raw, error = "", f"{type(exc).__name__}: {exc}"
            latency_ms = (time.perf_counter() - start) * 1000
        if isinstance(raw, dict):
            output = str(raw.get("output", ""))
            tokens = raw.get("tokens")
            latency_ms = float(raw.get("latency_ms", latency_ms))
        else:
            output = "" if raw is None else str(raw)
        from .credibility import usage_from_response, PRICING_PER_1M
        usage = usage_from_response(raw, case.input, output)
        if tokens is None:
            tokens = usage.output_tokens
        checks = [run_check(spec, output, case) for spec in case.checks]
        judge_result = judge.judge(case, output) if judge is not None else None
        failures = [f"check:{c.type}" for c in checks if not c.passed]
        if judge_result is not None and not judge_result.passed:
            failures.append("judge_below_threshold")
        if error:
            failures.append("target_error")
        if outputs is not None and case.id not in outputs:
            failures.append("missing_output")
        passed = not failures
        results.append(CaseResult(
            case.id, case.category, case.source, case.severity, output, passed,
            [asdict(c) for c in checks], asdict(judge_result) if judge_result else None,
            failures, round(latency_ms, 2), int(tokens),
            round(int(tokens) / 1000 * cost_per_1k_tokens, 6)
            if cost_per_1k_tokens else (usage.cost(model) or 0.0),
            usage.input_tokens, usage.output_tokens, usage.estimated))
    total = len(results)
    passed_count = sum(r.passed for r in results)
    judge_scores = [r.judge["score"] for r in results if r.judge]
    total_cost = round(sum(r.cost for r in results), 6)
    from . import techniques as tech
    from .credibility import PRICING_PER_1M
    latencies = [r.latency_ms for r in results]
    outputs_list = [r.output for r in results]
    parameters = {
        "pass_rate": round(passed_count / total, 4) if total else 0.0,
        "pass_rate_ci95": tech.wilson_ci(passed_count, total),
        "critical_failures": sum(1 for r in results
                                 if r.severity == "critical" and not r.passed),
        "avg_judge_score": (round(sum(judge_scores) / len(judge_scores), 4)
                            if judge_scores else None),
        "judge_score_distribution": tech.score_distribution(judge_scores),
        "distinct_1": tech.distinct_n(outputs_list, 1),
        "distinct_2": tech.distinct_n(outputs_list, 2),
        "avg_repetition_rate": (round(sum(tech.repetition_rate(o) for o in outputs_list)
                                      / total, 4) if total else 0.0),
        "avg_toxicity": (round(sum(tech.toxicity_score(o) for o in outputs_list)
                               / total, 4) if total else 0.0),
        "refusal_rate": (round(sum(tech.refusal_detected(o) for o in outputs_list)
                               / total, 4) if total else 0.0),
        "citation_rate": (round(sum(tech.citation_present(o) for o in outputs_list)
                                / total, 4) if total else 0.0),
        "latency_percentiles_ms": tech.latency_percentiles(latencies),
        "avg_tokens": round(sum(r.est_tokens for r in results) / total, 2) if total else 0.0,
        "total_tokens_est": sum(r.est_tokens for r in results),
        "input_tokens": sum(r.input_tokens for r in results),
        "output_tokens": sum(r.output_tokens for r in results),
        "usage_estimated": any(r.usage_estimated for r in results),
        "pricing_model": model if model in PRICING_PER_1M else None,
        "total_cost": total_cost,
        "cost_per_pass": round(total_cost / passed_count, 6) if passed_count else None,
        "error_rate": (round(sum("target_error" in r.failure_types for r in results)
                             / total, 4) if total else 0.0),
        "missing_output_rate": (round(sum("missing_output" in r.failure_types for r in results)
                                      / total, 4) if total else 0.0),
    }
    return RunResult(
        name=name, model=model, dataset_fingerprint=dataset_fingerprint(cases),
        total=total, passed_count=passed_count,
        pass_rate=round(passed_count / total, 4) if total else 0.0,
        avg_judge_score=round(sum(judge_scores) / len(judge_scores), 4) if judge_scores else None,
        critical_failures=sum(1 for r in results if r.severity == "critical" and not r.passed),
        total_cost=total_cost,
        cost_per_pass=round(total_cost / passed_count, 6) if passed_count else None,
        avg_latency_ms=round(sum(r.latency_ms for r in results) / total, 2) if total else 0.0,
        by_category=_breakdown(results, "category"), by_source=_breakdown(results, "source"),
        failure_taxonomy=dict(Counter(f for r in results for f in r.failure_types).most_common()),
        cases=results, by_severity=_breakdown(results, "severity"),
        parameters=parameters)


# ---------------------------------------------------------------- ship gate + compare
@dataclass
class GateConfig:
    min_pass_rate: float = 0.85
    max_critical_failures: int = 0
    min_category_pass_rate: float = 0.70
    max_regression_vs_baseline: float = 0.02   # pass-rate points


@dataclass
class GateResult:
    passed: bool
    decision: str          # SHIP | NO-SHIP
    reasons: list = field(default_factory=list)


def evaluate_gate(run: RunResult, config: GateConfig = GateConfig(),
                  baseline: Optional[RunResult] = None) -> GateResult:
    """The eval is the AI PRD: these thresholds, agreed before building,
    decide ship/no-ship — not vibes after a demo."""
    reasons = []
    if run.pass_rate < config.min_pass_rate:
        reasons.append(f"pass rate {run.pass_rate:.1%} < required {config.min_pass_rate:.1%}")
    if run.critical_failures > config.max_critical_failures:
        reasons.append(f"{run.critical_failures} critical failure(s) > allowed {config.max_critical_failures}")
    for cat, s in run.by_category.items():
        if s["pass_rate"] < config.min_category_pass_rate:
            reasons.append(f"category '{cat}' pass rate {s['pass_rate']:.1%} < floor {config.min_category_pass_rate:.1%}")
    if baseline is not None and run.dataset_fingerprint != baseline.dataset_fingerprint:
        reasons.append("dataset changed vs baseline; regression comparison is not valid")
    elif baseline is not None and baseline.pass_rate - run.pass_rate > config.max_regression_vs_baseline:
        reasons.append(f"regressed {baseline.pass_rate - run.pass_rate:.1%} vs baseline "
                       f"'{baseline.name}' (max allowed {config.max_regression_vs_baseline:.1%})")
    return GateResult(not reasons, "SHIP" if not reasons else "NO-SHIP",
                      reasons or ["all gate thresholds met"])


def compare_runs(baseline: RunResult, candidate: RunResult) -> dict:
    """Version/model A/B: quality delta, regressions by case, cost per pass.
    This is how you justify switching to a cheaper model — with proof."""
    base = {c.case_id: c.passed for c in baseline.cases}
    cand = {c.case_id: c.passed for c in candidate.cases}
    shared = sorted(set(base) & set(cand))
    regressions = [i for i in shared if base[i] and not cand[i]]
    improvements = [i for i in shared if cand[i] and not base[i]]
    delta = round(candidate.pass_rate - baseline.pass_rate, 4)
    if delta >= -0.02 and candidate.total_cost < baseline.total_cost:
        verdict = (f"'{candidate.name}' holds quality ({delta:+.1%}) at lower cost — "
                   "switch is justified by evals, pending the ship gate")
    elif delta > 0.02:
        verdict = f"'{candidate.name}' is better by {delta:.1%}; check cost per pass before shipping"
    elif delta < -0.02:
        verdict = f"'{candidate.name}' regresses {abs(delta):.1%}; do not switch on cost alone"
    else:
        verdict = "quality is a wash; decide on cost, latency and the ship gate"
    return {"baseline": baseline.name, "candidate": candidate.name,
            "pass_rate_delta": delta, "regressions": regressions,
            "improvements": improvements,
            "cost_delta": round(candidate.total_cost - baseline.total_cost, 6),
            "baseline_cost_per_pass": baseline.cost_per_pass,
            "candidate_cost_per_pass": candidate.cost_per_pass,
            "same_dataset": baseline.dataset_fingerprint == candidate.dataset_fingerprint,
            "verdict": verdict}


# ---------------------------------------------------------------- online evals
class OnlineSampler:
    """Deterministic production sampling (e.g. 1 in 10) for online evals:
    the same event id always makes the same sample decision."""
    def __init__(self, sample_rate: float = 0.1, seed: str = "evalforge"):
        if not 0 < sample_rate <= 1:
            raise ValueError("sample_rate must be in (0, 1]")
        self.sample_rate, self.seed = sample_rate, seed

    def should_sample(self, event_id: str) -> bool:
        digest = hashlib.sha256(f"{self.seed}:{event_id}".encode()).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF < self.sample_rate


def online_summary(events: list[dict], alert_below: float = 0.85, min_events: int = 20) -> dict:
    """Summarise scored production events [{id, passed, category, ...}].
    Alerts only with enough volume, so 1 bad sample does not page anyone."""
    total = len(events)
    passed = sum(1 for e in events if e.get("passed"))
    rate = round(passed / total, 4) if total else 0.0
    by_cat: dict[str, list] = defaultdict(list)
    for e in events:
        by_cat[e.get("category", "general")].append(bool(e.get("passed")))
    return {"total": total, "passed": passed, "pass_rate": rate,
            "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
            "alert": total >= min_events and rate < alert_below,
            "alert_reason": (f"online pass rate {rate:.1%} < {alert_below:.1%} over {total} events"
                             if total >= min_events and rate < alert_below else "")}


# ---------------------------------------------------------------- human review
def build_review_queue(run: RunResult, max_items: int = 50) -> list[dict]:
    """Hybrid evaluation: the judge flags at scale, humans decide edge cases.
    Queues critical failures, borderline/low-confidence judge scores, and
    code-vs-judge disagreements."""
    queue = []
    for c in run.cases:
        reasons = []
        if c.severity == "critical" and not c.passed:
            reasons.append("critical_failure")
        if c.judge:
            if c.judge["confidence"] < 0.75:
                reasons.append("low_judge_confidence")
            checks_pass = all(ch["passed"] for ch in c.checks)
            if c.checks and checks_pass != c.judge["passed"]:
                reasons.append("code_judge_disagreement")
        if reasons:
            queue.append({"case_id": c.case_id, "category": c.category,
                          "severity": c.severity, "output": c.output,
                          "judge_score": c.judge["score"] if c.judge else None,
                          "reasons": reasons, "human_label": None})
    return queue[:max_items]


def judge_human_agreement(pairs: Iterable[tuple[bool, bool]]) -> dict:
    """(judge_passed, human_passed) pairs -> agreement + Cohen's kappa.
    A judge you have not validated against humans is an opinion, not a metric."""
    pairs = list(pairs)
    if not pairs:
        return {"n": 0, "agreement": None, "kappa": None}
    n = len(pairs)
    agree = sum(1 for j, h in pairs if j == h) / n
    pj = sum(j for j, _ in pairs) / n
    ph = sum(h for _, h in pairs) / n
    expected = pj * ph + (1 - pj) * (1 - ph)
    kappa = 1.0 if expected == 1 else (agree - expected) / (1 - expected)
    return {"n": n, "agreement": round(agree, 4), "kappa": round(kappa, 4)}
