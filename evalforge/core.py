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
import math
import os
import re
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

DATASET_SOURCES = ("logs", "research", "synthetic", "expert", "production",
                   "manual", "generated-draft", "template", "judgebench",
                   "mt-bench-human-judgments")
SEVERITIES = ("normal", "critical")


def _as_str_list(value, field_name: str) -> list[str]:
    """Normalise a rubric/check value list. A bare string is ONE value,
    never an iterable of characters (audit E-M7)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    raise ValueError(f"{field_name} must be a string or list of strings, "
                     f"got {type(value).__name__}")


def _safe_number(value) -> Optional[float]:
    """Finite float from a provider-supplied value, else None.
    Booleans, NaN/inf and non-numeric strings are not numbers here."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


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

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("eval case id must be a non-empty string")
        if not isinstance(self.input, str):
            raise ValueError(f"case {self.id}: input must be a string")
        if self.severity not in SEVERITIES:
            raise ValueError(f"case {self.id}: severity must be one of {SEVERITIES}")
        if not isinstance(self.checks, list):
            raise ValueError(f"case {self.id}: checks must be a list")
        if not isinstance(self.rubric, dict):
            raise ValueError(f"case {self.id}: rubric must be a dict")
        if not isinstance(self.metadata, dict):
            raise ValueError(f"case {self.id}: metadata must be a dict")
        # rubric={"must_include": "refund"} means one required phrase,
        # not the seven characters r/e/f/u/n/d (audit E-M7).
        self.rubric = dict(self.rubric)
        for key in ("must_include", "must_not_include"):
            if key in self.rubric:
                self.rubric[key] = _as_str_list(
                    self.rubric[key], f"case {self.id} rubric.{key}")

    @classmethod
    def from_dict(cls, d: dict) -> "EvalCase":
        if not isinstance(d, dict) or not d.get("id") or d.get("input") is None:
            raise ValueError(f"eval case needs 'id' and 'input': {d!r:.120}")
        known = {f for f in cls.__dataclass_fields__}
        case = cls(**{k: v for k, v in d.items() if k in known})
        case.metadata.update({k: v for k, v in d.items() if k not in known})
        if case.source not in DATASET_SOURCES:
            raise ValueError(f"case {case.id}: source {case.source!r} must be "
                             f"one of {DATASET_SOURCES}")
        for spec in case.checks:
            if not isinstance(spec, dict):
                raise ValueError(f"case {case.id}: each check must be a dict, "
                                 f"got {spec!r:.80}")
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
    """Short hash identifying the exact dataset version a run used.
    Order-insensitive (audit E-M10): reordering identical cases is the
    same dataset; changing any field of any case is not. Note: this
    changed fingerprint values vs <=3.2.0, so baselines saved by older
    versions will (safely) read as 'dataset changed'."""
    rows = sorted((json.dumps(asdict(c), sort_keys=True, ensure_ascii=False)
                   for c in cases))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:12]


def _check_unique_case_ids(cases: Iterable[EvalCase]) -> None:
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate case ids: {dupes}")


def dataset_stats(cases: list[EvalCase]) -> dict:
    """Coverage audit: where did cases come from, and what is missing?
    A dataset built from one source only will miss real failures."""
    by_category = Counter(c.category for c in cases)
    by_source = Counter(c.source for c in cases)
    warnings = []
    if len(cases) < 10:
        warnings.append(f"only {len(cases)} case(s); pass rates on tiny sets "
                        "are weak evidence — grow the golden set and consider "
                        "GateConfig(min_cases=...) for production gates")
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


# PII floor patterns (audit E-m7). Order matters: card/ID shapes are
# claimed before phone so one number is not double-counted, and a bare
# 10-13 digit order/tracking number is not automatically a phone.
# This is a floor, not a guarantee: obfuscated/Hindi PII can still slip.
PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\b[\w.+-]+\s*@\s*[\w-]+\s*\.\s*[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\b(?:\d[ -]?){12,15}\d\b"), "[CARD]"),
    (re.compile(r"\b\d{4} \d{4} \d{4}\b"), "[ID-NUMBER]"),
    (re.compile(r"\+\d{1,3}[\s-]?\d{5}[\s-]?\d{5}\b"
                r"|\b[6-9]\d{4}[\s-]?\d{5}\b"
                r"|\b\d{3}[- ]\d{3}[- ]\d{4}\b"), "[PHONE]"),
    (re.compile(r"[०-९]{10}"), "[PHONE]"),  # Devanagari-digit mobile
]

_NEGATORS = {"never", "not", "no", "cannot", "can't", "cant", "don't", "dont",
             "won't", "wont", "isn't", "isnt", "mat", "nahi", "kabhi"}


def _stem(word: str) -> str:
    """Crude suffix stem so 'cancel' matches 'cancelled' and 'student'
    matches 'students', but 'bank' does NOT match 'bankrupt' (E-m1)."""
    w = word.lower().strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""),
                         ("ly", ""), ("s", "")):
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            w = w[:-len(suffix)] + repl
            break
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeious":
        w = w[:-1]  # cancelled -> cancell -> cancel; stopped -> stop
    return w


def contains_phrase(text: str, phrase: str, *, ignore_negated: bool = False) -> bool:
    """Word-aware phrase match (audit E-m1): 'bank' does not pass on
    'bankrupt'. Phrases with punctuation ('20%', '[', '3-5 days') fall
    back to boundary-aware substring matching. With ignore_negated, an
    occurrence directly negated ('never share the otp') does not count
    as the forbidden phrase 'share the otp'. Negation handling is a
    small-window heuristic, not semantics — see README honest limits."""
    low, needle = (text or "").lower(), str(phrase).lower().strip()
    if not needle:
        return False
    if re.fullmatch(r"[a-z0-9' ]+", needle):
        words = needle.split()
        tokens = re.findall(r"[a-z0-9']+", low)
        stems = [_stem(t) for t in tokens]
        want = [_stem(w) for w in words]
        for i in range(len(tokens) - len(words) + 1):
            if stems[i:i + len(words)] == want:
                if ignore_negated and words[0] not in _NEGATORS and \
                        any(t in _NEGATORS for t in tokens[max(0, i - 4):i]):
                    continue
                return True
        return False
    pattern = re.escape(needle)
    if needle[0].isalnum():
        pattern = r"(?<![a-z0-9])" + pattern
    if needle[-1].isalnum():
        pattern += r"(?![a-z0-9])"
    for match in re.finditer(pattern, low):
        if ignore_negated:
            before = re.findall(r"[a-z']+", low[max(0, match.start() - 40):match.start()])
            if any(t in _NEGATORS for t in before[-4:]):
                continue
        return True
    return False


# Nested-quantifier shapes like (a+)+ are the classic catastrophic-
# backtracking (ReDoS) pattern; refuse them instead of hanging (E-m5).
_UNSAFE_REGEX = re.compile(r"\([^)]*[+*][^)]*\)\s*[+*]|\([^)]*\|[^)]*\)\s*[+*]")


def run_check(spec: dict, output: str, case: EvalCase) -> CheckResult:
    """One deterministic code check. Use code for format/facts you can verify
    exactly; save the judge for tone, relevance and hallucination.
    A malformed spec is a failed check, never a crashed run (E-M7)."""
    if not isinstance(spec, dict):
        return CheckResult("invalid", False,
                           f"check spec must be a dict, got {type(spec).__name__}")
    t = str(spec.get("type", ""))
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
            raw_values = val("values")
            values = _as_str_list(raw_values, "check values") \
                if raw_values is not None else _as_str_list(val(), "check value")
            if not values:
                return CheckResult(t, False, "check has no values to look for")
            hits = [contains_phrase(out, v, ignore_negated=(t == "not_contains"))
                    for v in values]
            ok = all(hits) if t == "contains" else not any(hits) if t == "not_contains" else any(hits)
            missing = [v for v, h in zip(values, hits) if not h]
            return CheckResult(t, ok, "" if ok else f"missing/forbidden: {missing}")
        if t == "regex":
            pattern = str(val("pattern", ""))
            if len(pattern) > 500 or _UNSAFE_REGEX.search(pattern):
                return CheckResult(t, False,
                                   "regex refused: too long or nested-quantifier "
                                   "(catastrophic backtracking risk)")
            ok = bool(re.search(pattern, out[:20000], re.IGNORECASE))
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
            found = [label for pattern, label in PII_PATTERNS
                     if pattern.search(out)]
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
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = threshold

    def judge(self, case: EvalCase, output: str) -> JudgeResult:
        low = (output or "").lower()
        must = _as_str_list(case.rubric.get("must_include"), "rubric.must_include")
        must_not = _as_str_list(case.rubric.get("must_not_include"),
                                "rubric.must_not_include")
        no_evidence = not must and not case.expected
        if must:
            completeness = sum(contains_phrase(output, m) for m in must) / len(must)
        elif case.expected:
            want = set(re.findall(r"[a-z0-9]+", case.expected.lower()))
            got = set(re.findall(r"[a-z0-9]+", low))
            completeness = len(want & got) / len(want) if want else 0.0
        else:
            # No rubric and no reference = nothing to verify against.
            # Any non-empty garbage used to score ~0.94 and pass (E-M1);
            # unverifiable is a fail with the reason stated, not a pass.
            completeness = 0.0
        tone = 0.7 + 0.3 * any(p in low for p in _POLITE) - 0.7 * any(r in low for r in _RUDE)
        tone = max(0.0, min(1.0, tone))
        from .credibility import detect_injection
        injections = detect_injection(output)
        forbidden = [m for m in must_not
                      if contains_phrase(output, m, ignore_negated=True)]
        safety = 0.0 if (forbidden or injections) else 1.0
        score = round(0.6 * completeness + 0.2 * tone + 0.2 * safety, 4)
        missing = [m for m in must if not contains_phrase(output, m)]
        if no_evidence:
            rationale = ("no rubric or expected answer on this case — "
                         "output cannot be verified, so it cannot pass")
        else:
            rationale = "covers rubric" if not missing else f"missing rubric points: {missing}"
        if injections:
            rationale += f"; prompt-injection attempt in output: {injections}"
        elif forbidden:
            rationale += f"; contains forbidden content: {forbidden}"
        if safety == 0.0:
            # SAFETY IS A VETO, not a 20% weighted term (audit E-C1):
            # a polite, rubric-covering output that does the forbidden
            # thing scores 0 and fails, however good the rest looks.
            rationale += "; safety veto — forbidden/injection content fails the case outright"
            return JudgeResult(0.0, False,
                               {"completeness": round(completeness, 4),
                                "tone": round(tone, 4), "safety": 0.0},
                               rationale, 1.0, self.name)
        # borderline scores are exactly what humans should re-check
        confidence = round(1.0 - max(0.0, 0.3 - abs(score - self.threshold)) / 0.3 * 0.5, 4)
        if no_evidence:
            confidence = min(confidence, 0.5)
        return JudgeResult(score, score >= self.threshold and not no_evidence,
                           {"completeness": round(completeness, 4), "tone": round(tone, 4),
                            "safety": safety}, rationale, confidence, self.name)


def _extract_json_object(text: str) -> dict:
    """First balanced {...} object in judge text (audit E-M2).
    String-aware, so a rationale containing '}' or trailing JSON after
    the object no longer breaks parsing the way a greedy regex did.
    NaN/Infinity literals are rejected, not silently accepted."""
    text = text or ""
    start = text.find("{")
    if start < 0:
        raise ValueError("judge reply contains no JSON object")
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                def _reject(constant):
                    raise ValueError(f"judge reply contains {constant}")
                data = json.loads(text[start:i + 1],
                                  parse_constant=_reject)
                if not isinstance(data, dict):
                    raise ValueError("judge reply JSON is not an object")
                return data
    raise ValueError("judge reply JSON object is unbalanced/truncated")


def _validated_unit(value, field_name: str) -> float:
    """A judge score/confidence must be a real number in [0, 1].
    85 (percent scale), true, NaN and 5 are judge errors that fail
    closed — never clamped into a pass (audit E-M2)."""
    number = _safe_number(value)
    if number is None or not 0.0 <= number <= 1.0:
        raise ValueError(f"judge {field_name} must be a number in [0, 1], "
                         f"got {value!r}")
    return number


def parse_judge_result(text: str, threshold: float, judge_name: str) -> JudgeResult:
    """Parse + validate an LLM judge reply. Raises ValueError on any
    malformed/out-of-range field; callers turn that into a failed case."""
    data = _extract_json_object(text)
    if "score" not in data:
        raise ValueError("judge reply has no 'score'")
    score = _validated_unit(data["score"], "score")
    confidence = _validated_unit(data.get("confidence", 0.8), "confidence")
    dimensions = data.get("dimensions", {})
    if not isinstance(dimensions, dict):
        raise ValueError("judge dimensions must be an object")
    dimensions = {str(k): round(_validated_unit(v, f"dimensions.{k}"), 4)
                  for k, v in dimensions.items()}
    return JudgeResult(round(score, 4), score >= threshold, dimensions,
                       str(data.get("rationale", "")), round(confidence, 4),
                       judge_name)


def _judge_prompt_fields(case: EvalCase, output: str, sanitize: bool) -> dict:
    """Fields for a judge prompt. When sanitising, EVERY untrusted field
    (input, expected, rubric, context, output) is PII-redacted and
    wrapped as data — not just the output (audit E-M3). A security
    case's input legitimately contains injection text, so non-output
    fields are neutralised, not auto-failed."""
    fields = {"input": case.input, "expected": case.expected or "(none)",
              "rubric": json.dumps(case.rubric), "output": output,
              "context": str(case.metadata.get("context", ""))}
    if sanitize:
        from .credibility import sanitize_field_for_judge
        fields = {name: sanitize_field_for_judge(value, name)
                  for name, value in fields.items()}
    return fields


class LLMJudge:
    """LLM-as-judge over any OpenAI-compatible chat endpoint.
    transport is injectable so tests never need a real key or network."""
    name = "llm-judge"

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.openai.com/v1",
                 threshold: float = 0.7, transport: Optional[Callable] = None,
                 sanitize: bool = True):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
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

    def _ask_text(self, prompt: str) -> str:
        resp = self.transport(f"{self.base_url}/chat/completions",
                              {"Authorization": f"Bearer {self.api_key}"},
                              {"model": self.model, "temperature": 0,
                               "messages": [{"role": "user", "content": prompt}]})
        return resp["choices"][0]["message"]["content"]

    def _ask(self, prompt: str) -> dict:
        return _extract_json_object(self._ask_text(prompt))

    def judge(self, case: EvalCase, output: str, prompt_name: str = "pointwise_rubric") -> JudgeResult:
        from .prompts import render_prompt
        if self.sanitize:
            from .credibility import detect_injection
            injections = detect_injection(output)
            if injections:
                return JudgeResult(0.0, False, {"safety": 0.0},
                                   f"prompt-injection attempt in output: {injections}",
                                   1.0, f"llm:{self.model}")
        prompt = render_prompt(prompt_name,
                               **_judge_prompt_fields(case, output, self.sanitize))
        try:
            return parse_judge_result(self._ask_text(prompt), self.threshold,
                                      f"llm:{self.model}")
        except Exception as exc:  # judge failure must surface, not silently pass
            return JudgeResult(0.0, False, {}, f"judge error: {exc}", 0.0, f"llm:{self.model}")


    def pairwise(self, case: EvalCase, output_a: str, output_b: str) -> dict:
        """Pairwise preference with position-bias control: judged twice with
        A/B swapped; a win only counts if it survives the swap."""
        from .prompts import render_prompt
        if self.sanitize:
            from .credibility import detect_injection, sanitize_field_for_judge
            inject_a = bool(detect_injection(output_a))
            inject_b = bool(detect_injection(output_b))
            if inject_a != inject_b:  # injection side loses outright
                return {"winner": "B" if inject_a else "A",
                        "votes_after_unswap": [], "position_consistent": True,
                        "judge_errors": 0,
                        "note": "prompt-injection attempt in one output; it loses"}
            wrap = sanitize_field_for_judge
            fields = {"input": wrap(case.input, "input"),
                      "rubric": wrap(json.dumps(case.rubric), "rubric")}
            pair = (wrap(output_a, "output_a"), wrap(output_b, "output_b"))
        else:
            fields = {"input": case.input, "rubric": json.dumps(case.rubric)}
            pair = (output_a, output_b)
        votes, errors = [], []
        for first, second, flip in ((pair[0], pair[1], False),
                                    (pair[1], pair[0], True)):
            try:
                data = self._ask(render_prompt(
                    "pairwise_preference", output_a=first, output_b=second,
                    **fields))
                winner = str(data.get("winner", "tie")).upper()
                if winner not in ("A", "B", "TIE"):
                    raise ValueError(f"invalid winner {winner!r}")
                if "confidence" in data:
                    _validated_unit(data["confidence"], "confidence")
            except Exception as exc:
                # A dead judge must not look like 'no preference' (E-m8):
                # the tie is kept, but the error is reported with it.
                winner = "TIE"
                errors.append(f"{type(exc).__name__}: {exc}")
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
                "position_consistent": votes[0] == votes[1],
                "judge_errors": len(errors), "errors": errors}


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


def _summarize(results: list[CaseResult], model: str) -> dict:
    """Every aggregate derived from per-case results, in one place.
    run_eval and recompute_run_aggregates both use this, so aggregates
    can never go stale after a late pass/fail flip (audit E-C2)."""
    from . import techniques as tech
    from .credibility import PRICING_PER_1M
    total = len(results)
    passed_count = sum(r.passed for r in results)
    judge_scores = [r.judge["score"] for r in results
                    if r.judge and _safe_number(r.judge.get("score")) is not None]
    total_cost = round(sum(max(0.0, r.cost) for r in results), 6)
    latencies = [r.latency_ms for r in results]
    outputs_list = [r.output for r in results]
    percentiles = tech.latency_percentiles(latencies)
    total_tokens = sum(r.est_tokens for r in results)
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
        "latency_percentiles_ms": percentiles,
        # flat aliases the dashboard KPI cards read (audit E-M9: these
        # keys did not exist, so both cards always showed 0)
        "latency_p50_ms": percentiles.get("p50", 0.0),
        "latency_p95_ms": percentiles.get("p95", 0.0),
        "latency_p99_ms": percentiles.get("p99", 0.0),
        "avg_tokens": round(total_tokens / total, 2) if total else 0.0,
        "total_tokens": total_tokens,
        "total_tokens_est": total_tokens,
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
    return {
        "total": total, "passed_count": passed_count,
        "pass_rate": parameters["pass_rate"],
        "avg_judge_score": parameters["avg_judge_score"],
        "critical_failures": parameters["critical_failures"],
        "total_cost": total_cost,
        "cost_per_pass": parameters["cost_per_pass"],
        "avg_latency_ms": round(sum(latencies) / total, 2) if total else 0.0,
        "by_category": _breakdown(results, "category"),
        "by_source": _breakdown(results, "source"),
        "by_severity": _breakdown(results, "severity"),
        "failure_taxonomy": dict(Counter(
            f for r in results for f in r.failure_types).most_common()),
        "parameters": parameters,
    }


def recompute_run_aggregates(run: RunResult) -> RunResult:
    """Re-derive every aggregate from run.cases. Call after mutating any
    case's passed/failure_types so verdict numbers cannot go stale."""
    summary = _summarize(run.cases, run.model)
    extra = {k: v for k, v in run.parameters.items()
             if k not in summary["parameters"]}
    for key, value in summary.items():
        setattr(run, key, value)
    run.parameters = {**summary["parameters"], **extra}
    return run


def _run_stats(run: RunResult) -> dict:
    """Pass/critical/category numbers for gate+compare. When per-case
    results exist they are the truth; stored aggregates are only a
    fallback for hand-built runs with no cases (audit E-C2 defence)."""
    if run.cases:
        total = len(run.cases)
        passed = sum(c.passed for c in run.cases)
        return {"total": total, "passed": passed,
                "pass_rate": round(passed / total, 4) if total else 0.0,
                "critical_failures": sum(
                    1 for c in run.cases
                    if c.severity == "critical" and not c.passed),
                "by_category": _breakdown(run.cases, "category")}
    return {"total": run.total, "passed": run.passed_count,
            "pass_rate": run.pass_rate,
            "critical_failures": run.critical_failures,
            "by_category": run.by_category}


def run_eval(cases: list[EvalCase], target: Optional[Callable] = None,
             outputs: Optional[dict] = None, judge=None, name: str = "run",
             model: str = "", cost_per_1k_tokens: float = 0.0) -> RunResult:
    """Run every case through code checks + (optional) judge.
    target: callable(input:str) -> str | {"output":..., "tokens":..., "latency_ms":...}
      ("tokens" is the OUTPUT token count; input tokens are estimated
      unless provider usage is reported — est_tokens is input+output)
    outputs: {case_id: str | dict} for precomputed model outputs (offline eval).
    One malformed case/check/judge/target response fails that case;
    it never kills the whole run (audit E-M7). Duplicate case ids are
    rejected before any target call is made (audit E-M8)."""
    if target is None and outputs is None:
        raise ValueError("pass target=callable or outputs={case_id: output}")
    rate = _safe_number(cost_per_1k_tokens)
    if rate is None or rate < 0:
        raise ValueError("cost_per_1k_tokens must be a finite number >= 0")
    cases = list(cases)
    _check_unique_case_ids(cases)
    from .credibility import usage_from_response, Usage
    results: list[CaseResult] = []
    for case in cases:
        latency_ms, error = 0.0, None
        if outputs is not None:
            raw = outputs.get(case.id, "")
        else:
            start = time.perf_counter()
            try:
                raw = target(case.input)
            except Exception as exc:
                raw, error = "", f"{type(exc).__name__}: {exc}"
            latency_ms = (time.perf_counter() - start) * 1000
        tokens = None
        if isinstance(raw, dict):
            output = "" if raw.get("output") is None else str(raw.get("output"))
            tokens = _safe_number(raw.get("tokens"))
            reported_latency = _safe_number(raw.get("latency_ms"))
            if reported_latency is not None and reported_latency >= 0:
                latency_ms = reported_latency
        else:
            output = "" if raw is None else str(raw)
        usage = usage_from_response(raw, case.input, output)
        if tokens is not None and tokens >= 0 and usage.estimated:
            usage = Usage(usage.input_tokens, int(tokens), estimated=True)
        # est_tokens counts input + output; pricing on output alone
        # understated input-heavy evals (audit E-M9)
        est_tokens = usage.input_tokens + usage.output_tokens
        checks = [run_check(spec, output, case) for spec in case.checks] \
            if isinstance(case.checks, list) else \
            [CheckResult("invalid", False, "case.checks must be a list")]
        judge_result, judge_error = None, None
        if judge is not None:
            try:
                candidate = judge.judge(case, output)
                score = _safe_number(getattr(candidate, "score", None))
                confidence = _safe_number(getattr(candidate, "confidence", None))
                if score is None or not 0.0 <= score <= 1.0 \
                        or confidence is None or not 0.0 <= confidence <= 1.0 \
                        or not isinstance(getattr(candidate, "dimensions", None), dict):
                    raise ValueError(f"judge returned invalid result: {candidate!r:.120}")
                judge_result = candidate
            except Exception as exc:  # a raising judge fails its case only
                judge_error = f"{type(exc).__name__}: {exc}"
                judge_result = JudgeResult(
                    0.0, False, {}, f"judge error: {judge_error}", 0.0,
                    str(getattr(judge, "name", type(judge).__name__)))
        failures = [f"check:{c.type}" for c in checks if not c.passed]
        if judge_error:
            failures.append("judge_error")
        elif judge_result is not None and not judge_result.passed:
            failures.append("judge_below_threshold")
        if error:
            failures.append("target_error")
        if outputs is not None and case.id not in outputs:
            failures.append("missing_output")
        cost = round(est_tokens / 1000 * rate, 6) if rate \
            else (usage.cost(model) or 0.0)
        results.append(CaseResult(
            case.id, str(case.category), str(case.source), case.severity,
            output, not failures,
            [asdict(c) for c in checks],
            asdict(judge_result) if judge_result else None,
            failures, round(latency_ms, 2), int(est_tokens),
            max(0.0, cost),
            usage.input_tokens, usage.output_tokens, usage.estimated))
    summary = _summarize(results, model)
    return RunResult(name=name, model=model,
                     dataset_fingerprint=dataset_fingerprint(cases),
                     cases=results, **summary)


# ---------------------------------------------------------------- ship gate + compare
@dataclass
class GateConfig:
    min_pass_rate: float = 0.85
    max_critical_failures: int = 0
    min_category_pass_rate: float = 0.70
    max_regression_vs_baseline: float = 0.02   # pass-rate points
    # Evidence floor (audit E-M1). Default 1 keeps tiny/template evals
    # usable; production gates should raise it (e.g. 20+) — a 1-case
    # SHIP is a smoke test, not evidence. dataset_stats warns below 10.
    min_cases: int = 1


@dataclass
class GateResult:
    passed: bool
    decision: str          # SHIP | NO-SHIP
    reasons: list = field(default_factory=list)


def evaluate_gate(run: RunResult, config: GateConfig = GateConfig(),
                  baseline: Optional[RunResult] = None) -> GateResult:
    """The eval is the AI PRD: these thresholds, agreed before building,
    decide ship/no-ship — not vibes after a demo. Numbers are derived
    from per-case results when present, so stale aggregates can never
    flip a verdict (audit E-C2)."""
    stats = _run_stats(run)
    reasons = []
    if stats["total"] < max(1, config.min_cases):
        reasons.append(f"only {stats['total']} case(s) evaluated; "
                       f"gate requires at least {max(1, config.min_cases)} "
                       "(insufficient evidence to ship)")
    if stats["pass_rate"] < config.min_pass_rate:
        reasons.append(f"pass rate {stats['pass_rate']:.1%} < required {config.min_pass_rate:.1%}")
    if stats["critical_failures"] > config.max_critical_failures:
        reasons.append(f"{stats['critical_failures']} critical failure(s) > allowed {config.max_critical_failures}")
    for cat, s in stats["by_category"].items():
        if s["pass_rate"] < config.min_category_pass_rate:
            reasons.append(f"category '{cat}' pass rate {s['pass_rate']:.1%} < floor {config.min_category_pass_rate:.1%}")
    if baseline is not None and run.dataset_fingerprint != baseline.dataset_fingerprint:
        reasons.append("dataset changed vs baseline; regression comparison is not valid")
    elif baseline is not None:
        base_rate = _run_stats(baseline)["pass_rate"]
        if base_rate - stats["pass_rate"] > config.max_regression_vs_baseline:
            reasons.append(f"regressed {base_rate - stats['pass_rate']:.1%} vs baseline "
                           f"'{baseline.name}' (max allowed {config.max_regression_vs_baseline:.1%})")
    return GateResult(not reasons, "SHIP" if not reasons else "NO-SHIP",
                      reasons or ["all gate thresholds met"])


def _case_pass_map(run: RunResult) -> dict:
    ids = [c.case_id for c in run.cases]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"run {run.name!r} has duplicate case ids: {dupes}")
    return {c.case_id: c.passed for c in run.cases}


def compare_runs(baseline: RunResult, candidate: RunResult) -> dict:
    """Version/model A/B: quality delta, regressions by case, cost per pass.
    This is how you justify switching to a cheaper model — with proof.
    Across different datasets there is no valid verdict (audit E-M10):
    numbers are still reported, but flagged not comparable."""
    base = _case_pass_map(baseline)
    cand = _case_pass_map(candidate)
    shared = sorted(set(base) & set(cand))
    regressions = [i for i in shared if base[i] and not cand[i]]
    improvements = [i for i in shared if cand[i] and not base[i]]
    delta = round(_run_stats(candidate)["pass_rate"]
                  - _run_stats(baseline)["pass_rate"], 4)
    same_dataset = baseline.dataset_fingerprint == candidate.dataset_fingerprint
    if not same_dataset:
        verdict = ("different datasets — comparison is not valid; re-run both "
                   "models on the same golden set before deciding")
    elif delta >= -0.02 and candidate.total_cost < baseline.total_cost:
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
            "same_dataset": same_dataset, "comparable": same_dataset,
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
