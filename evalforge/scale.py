"""Tier-2 scale pack: parallel runner (concurrency, retries, rate limit,
caching), SQLite experiment tracking with regression alerts, dataset
versioning/diff, tracing import/export, and provider plugins
(Anthropic / Gemini / Ollama judges and targets).

All provider transports are injectable for tests; no network or key is
needed to import or test this module.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .core import (EvalCase, JudgeResult, RunResult, run_eval,
                   parse_judge_result, recompute_run_aggregates,
                   _check_unique_case_ids, _case_pass_map,
                   _judge_prompt_fields)


# ---------------------------------------------------------- parallel runner
class RateLimiter:
    """Thread-safe token-bucket rate limiter (requests per second)."""
    def __init__(self, rate_per_sec: float):
        if not rate_per_sec or rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be > 0")
        self.rate = rate_per_sec
        self._tokens = rate_per_sec
        self._updated = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.rate,
                                   self._tokens + (now - self._updated) * self.rate)
                self._updated = now
                if self._tokens >= 1:
                    self._tokens -= 1
                    return
                wait = (1 - self._tokens) / self.rate
            time.sleep(wait)


class ResultCache:
    """Cache target outputs by (namespace, model, input) hash.

    The namespace identifies WHAT produced the output — target identity,
    provider, base URL, system prompt (audit E-M4). run_eval_parallel
    derives one from the target callable when the caller does not pass
    cache_namespace=...; that derived namespace is process-local, so a
    file-persisted cache safely misses across processes instead of
    replaying stale answers. For CI reuse across runs, pass a stable
    cache_namespace describing provider+model+prompt version.

    File writes are atomic (temp file + os.replace) and merge with
    whatever is on disk, so concurrent writers cannot corrupt the file.
    A corrupt cache file is disposable: it is treated as empty."""
    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path) if path else None
        self._data: dict = {}
        self._lock = threading.Lock()
        # Strong refs to targets whose identity feeds a cache namespace,
        # so a freed target's id() cannot be reused by a different
        # target while this cache lives (that would alias namespaces).
        self._keepalive: list = []
        if self.path and self.path.exists():
            self._data = self._load_file()
        self.hits = self.misses = 0

    def _load_file(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def key(model: str, text: str, namespace: str = "") -> str:
        return hashlib.sha256(
            f"{namespace}\n{model}\n{text}".encode()).hexdigest()

    def get(self, model: str, text: str, namespace: str = ""):
        with self._lock:
            value = self._data.get(self.key(model, text, namespace))
            if value is None or not isinstance(value, (dict, str)):
                self.misses += 1
                return None
            self.hits += 1
            return copy.deepcopy(value)

    def put(self, model: str, text: str, value, namespace: str = "") -> None:
        with self._lock:
            self._data[self.key(model, text, namespace)] = copy.deepcopy(value)
            if self.path:
                merged = {**self._load_file(), **self._data}
                self._data = merged
                fd, tmp = tempfile.mkstemp(
                    dir=str(self.path.parent), suffix=".tmp")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(json.dumps(merged))
                    os.replace(tmp, self.path)
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise


def run_eval_parallel(cases: list[EvalCase], target: Callable, judge=None,
                      name: str = "run", model: str = "",
                      max_workers: int = 8, retries: int = 2,
                      backoff_seconds: float = 0.5,
                      rate_per_sec: Optional[float] = None,
                      cache: Optional[ResultCache] = None,
                      cache_namespace: Optional[str] = None,
                      **run_kwargs) -> RunResult:
    """Parallel target execution with retries/backoff, optional rate limit
    and caching. Case order and scoring are identical to run_eval; only
    target calls are parallelised. Failed-after-retries cases surface as
    target_error failures, never silently dropped, and every aggregate
    is recomputed afterwards (audit E-C2).

    cache_namespace identifies the target configuration (provider, base
    URL, system prompt...) for cache keys; when omitted it is derived
    from the target callable's identity, so two different targets with
    the same model label can never share entries (audit E-M4)."""
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    if retries < 0:
        raise ValueError("retries must be >= 0")
    if backoff_seconds < 0:
        raise ValueError("backoff_seconds must be >= 0")
    cases = list(cases)
    _check_unique_case_ids(cases)
    limiter = RateLimiter(rate_per_sec) if rate_per_sec else None
    if cache_namespace is not None:
        namespace = cache_namespace
    else:
        # Target identity. The cache keeps a strong reference so this
        # id() cannot be recycled by a different target while entries
        # live. If one target object's behaviour changes between runs
        # (new system prompt on the same callable), pass an explicit
        # cache_namespace version instead.
        namespace = (f"{getattr(target, '__module__', '?')}."
                     f"{getattr(target, '__qualname__', type(target).__name__)}"
                     f"#{id(target)}")
        if cache is not None:
            cache._keepalive.append(target)

    def call(case: EvalCase):
        if cache is not None:
            cached = cache.get(model, case.input, namespace)
            if cached is not None:
                return case.id, cached
        last_error = None
        for attempt in range(retries + 1):
            if limiter:
                limiter.acquire()
            start = time.perf_counter()
            try:
                raw = target(case.input)
                latency_ms = (time.perf_counter() - start) * 1000
                if isinstance(raw, dict):
                    raw = {**raw, "latency_ms": raw.get("latency_ms", latency_ms)}
                else:
                    raw = {"output": "" if raw is None else str(raw),
                           "latency_ms": latency_ms}
                if cache is not None:
                    cache.put(model, case.input, raw, namespace)
                return case.id, raw
            except Exception as exc:  # retry transient target failures
                last_error = exc
                if attempt < retries:
                    time.sleep(backoff_seconds * (2 ** attempt))
        return case.id, {"output": "", "latency_ms": 0.0,
                         "_error": f"{type(last_error).__name__}: {last_error}"}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        outputs = dict(pool.map(call, cases))
    errors = {cid: raw.pop("_error") for cid, raw in outputs.items()
              if isinstance(raw, dict) and "_error" in raw}
    run = run_eval(cases, outputs=outputs, judge=judge, name=name,
                   model=model, **run_kwargs)
    if errors:  # re-mark exhausted-retry cases as target errors, then
        # recompute EVERY aggregate from the flipped cases (E-C2)
        for result in run.cases:
            if result.case_id in errors and "target_error" not in result.failure_types:
                result.failure_types = [
                    f for f in result.failure_types if f != "missing_output"]
                result.failure_types.append("target_error")
                result.passed = False
        recompute_run_aggregates(run)
    if cache is not None:
        run.parameters["cache_hits"] = cache.hits
        run.parameters["cache_misses"] = cache.misses
    return run


# ---------------------------------------------------------- experiment tracking
class RunStore:
    """SQLite run history: every run with dataset/model/prompt identity,
    trend queries and regression alerts between consecutive runs.
    Payloads store full model outputs (which may contain PII) in a
    local, unencrypted SQLite file — treat the .db like the data in it."""
    def __init__(self, path: str | Path = "evalforge_runs.db"):
        self.path = str(path)
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT, name TEXT, model TEXT,
                dataset_fingerprint TEXT, pass_rate REAL,
                critical_failures INTEGER, total_cost REAL,
                tags TEXT, payload TEXT)""")

    def _connect(self):
        # WAL + busy timeout so concurrent writers queue instead of
        # dying with 'database is locked' (audit E-m4)
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def save_run(self, run: RunResult, tags: Optional[dict] = None) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO runs (created_at,name,model,dataset_fingerprint,"
                "pass_rate,critical_failures,total_cost,tags,payload) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), run.name, run.model,
                 run.dataset_fingerprint, run.pass_rate, run.critical_failures,
                 run.total_cost, json.dumps(tags or {}),
                 json.dumps(run.to_dict())))
            return int(cursor.lastrowid)

    def list_runs(self, name: Optional[str] = None, limit: int = 50) -> list[dict]:
        if limit < 1:
            raise ValueError("limit must be >= 1 (SQLite LIMIT -1 means "
                             "'everything', which is never intended here)")
        query = ("SELECT id,created_at,name,model,dataset_fingerprint,pass_rate,"
                 "critical_failures,total_cost FROM runs")
        params: tuple = ()
        if name:
            query += " WHERE name=?"
            params = (name,)
        query += " ORDER BY id DESC LIMIT ?"
        with self._connect() as conn:
            rows = conn.execute(query, (*params, limit)).fetchall()
        keys = ("id", "created_at", "name", "model", "dataset_fingerprint",
                "pass_rate", "critical_failures", "total_cost")
        return [dict(zip(keys, row)) for row in rows]

    def get_run(self, run_id: int) -> RunResult:
        with self._connect() as conn:
            row = conn.execute("SELECT payload FROM runs WHERE id=?",
                               (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"no run with id {run_id}")
        return RunResult.from_dict(json.loads(row[0]))

    def trend(self, name: str, limit: int = 1000) -> list[dict]:
        """Pass-rate history for one eval name, oldest first.
        Returns at most the latest `limit` runs (raise it explicitly
        for longer histories instead of silently truncating, E-m4)."""
        runs = self.list_runs(name=name, limit=limit)
        return [{"id": r["id"], "created_at": r["created_at"],
                 "model": r["model"], "pass_rate": r["pass_rate"],
                 "dataset_fingerprint": r["dataset_fingerprint"]}
                for r in reversed(runs)]

    def regression_alert(self, name: str, threshold: float = 0.02) -> dict:
        """Compare the two latest runs of an eval; alert on pass-rate drop
        beyond threshold or new critical failures."""
        runs = self.list_runs(name=name, limit=2)
        if len(runs) < 2:
            return {"alert": False, "reason": "fewer than two runs recorded"}
        latest, previous = runs[0], runs[1]
        drop = round(previous["pass_rate"] - latest["pass_rate"], 4)
        new_critical = latest["critical_failures"] - previous["critical_failures"]
        same_dataset = latest["dataset_fingerprint"] == previous["dataset_fingerprint"]
        if not same_dataset:
            # No alert across a dataset change (audit E-M10): the drop
            # may be the new cases, not a regression.
            return {"alert": False, "drop": drop,
                    "new_critical_failures": new_critical,
                    "comparable": False,
                    "latest_run_id": latest["id"],
                    "previous_run_id": previous["id"],
                    "reasons": ["dataset changed between runs; regression "
                                "comparison is not valid — re-baseline first"]}
        alert = drop > threshold or new_critical > 0
        reasons = []
        if drop > threshold:
            reasons.append(f"pass rate dropped {drop:.1%} "
                           f"({previous['pass_rate']:.1%} -> {latest['pass_rate']:.1%})")
        if new_critical > 0:
            reasons.append(f"{new_critical} new critical failure(s)")
        return {"alert": alert, "drop": drop, "new_critical_failures": new_critical,
                "comparable": True,
                "latest_run_id": latest["id"], "previous_run_id": previous["id"],
                "reasons": reasons or ["no regression beyond threshold"]}


# ---------------------------------------------------------- dataset versioning
def dataset_diff(old: list[EvalCase], new: list[EvalCase]) -> dict:
    """What changed between two golden-dataset versions, field by field."""
    _check_unique_case_ids(old)
    _check_unique_case_ids(new)
    old_by_id = {c.id: c for c in old}
    new_by_id = {c.id: c for c in new}
    changed = {}
    for cid in sorted(set(old_by_id) & set(new_by_id)):
        before, after = asdict(old_by_id[cid]), asdict(new_by_id[cid])
        fields = {k: {"from": before[k], "to": after[k]}
                  for k in before if before[k] != after[k]}
        if fields:
            changed[cid] = fields
    return {"added": sorted(set(new_by_id) - set(old_by_id)),
            "removed": sorted(set(old_by_id) - set(new_by_id)),
            "changed": changed,
            "unchanged": len(set(old_by_id) & set(new_by_id)) - len(changed)}


def flipped_cases(old_run: RunResult, new_run: RunResult) -> dict:
    """Cases whose pass/fail flipped between two runs."""
    old = _case_pass_map(old_run)
    new = _case_pass_map(new_run)
    shared = sorted(set(old) & set(new))
    same_dataset = old_run.dataset_fingerprint == new_run.dataset_fingerprint
    return {"regressions": [i for i in shared if old[i] and not new[i]],
            "improvements": [i for i in shared if new[i] and not old[i]],
            "stable_pass": sum(1 for i in shared if old[i] and new[i]),
            "stable_fail": sum(1 for i in shared if not old[i] and not new[i]),
            "same_dataset": same_dataset, "comparable": same_dataset}


# ---------------------------------------------------------- tracing import/export
def _normalise_trace(row: dict, index: int) -> Optional[dict]:
    """Accept generic JSONL, LangSmith, Phoenix/OpenInference and
    OpenTelemetry GenAI span shapes; return {id,input,output,metadata}."""
    attrs = row.get("attributes") or {}
    def pick(*candidates):
        for value in candidates:
            if value not in (None, ""):
                return value
        return None
    input_text = pick(row.get("input"), row.get("prompt"),
                      (row.get("inputs") or {}).get("input"),
                      (row.get("inputs") or {}).get("question"),
                      attrs.get("input.value"), attrs.get("gen_ai.prompt"),
                      attrs.get("llm.input_messages.0.message.content"))
    output_text = pick(row.get("output"), row.get("completion"),
                       (row.get("outputs") or {}).get("output"),
                       (row.get("outputs") or {}).get("answer"),
                       attrs.get("output.value"), attrs.get("gen_ai.completion"),
                       attrs.get("llm.output_messages.0.message.content"))
    if input_text is None and output_text is None:
        return None
    if not isinstance(input_text, str):
        input_text = json.dumps(input_text)
    if not isinstance(output_text, str):
        output_text = json.dumps(output_text)
    return {"id": str(pick(row.get("id"), row.get("trace_id"), row.get("span_id"),
                           f"trace-{index}")),
            "input": input_text or "", "output": output_text or "",
            "metadata": {"source_format": "trace-import",
                         "model": pick(row.get("model"), attrs.get("gen_ai.request.model"),
                                       attrs.get("llm.model_name"))}}


def import_traces(path: str | Path) -> list[dict]:
    """Import production traces (JSONL or JSON list) as eval-ready events.
    Feed outputs into run_eval(outputs=...) or build golden cases from them."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        rows = data if isinstance(data, list) else data.get("traces", [data])
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    events = [_normalise_trace(row, i) for i, row in enumerate(rows)]
    return [e for e in events if e is not None]


def traces_to_cases(events: list[dict], category: str = "production") -> list[EvalCase]:
    cases = [EvalCase(id=e["id"], input=e["input"], category=category,
                      source="logs", metadata=e.get("metadata", {}))
             for e in events]
    _check_unique_case_ids(cases)
    return cases


def export_run_jsonl(run: RunResult, path: str | Path) -> None:
    """Export per-case results as JSONL for external dashboards/tracing tools."""
    lines = [json.dumps({"run": run.name, "model": run.model,
                         "dataset_fingerprint": run.dataset_fingerprint,
                         "case_id": c.case_id, "category": c.category,
                         "severity": c.severity, "passed": c.passed,
                         "output": c.output, "failure_types": c.failure_types,
                         "judge_score": c.judge["score"] if c.judge else None,
                         "latency_ms": c.latency_ms, "cost": c.cost})
             for c in run.cases]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------- provider plugins
def _http_json(url: str, headers: dict, payload: dict) -> dict:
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


def _parse_judge_text(text: str, threshold: float, judge_name: str) -> JudgeResult:
    # Same validated parser as LLMJudge (audit E-M2): malformed or
    # out-of-range scores fail closed, never clamp into a pass.
    try:
        return parse_judge_result(text, threshold, judge_name)
    except Exception as exc:
        return JudgeResult(0.0, False, {}, f"judge parse error: {exc}", 0.0, judge_name)


class _ProviderJudge:
    """Shared judge logic: sanitise, render prompt, call provider, parse."""
    name = "provider-judge"

    def __init__(self, threshold: float = 0.7, sanitize: bool = True):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold, self.sanitize = threshold, sanitize

    def _complete(self, prompt: str) -> str:
        raise NotImplementedError

    def judge(self, case: EvalCase, output: str,
              prompt_name: str = "pointwise_rubric") -> JudgeResult:
        from .prompts import render_prompt
        if self.sanitize:
            from .credibility import detect_injection
            injections = detect_injection(output)
            if injections:
                return JudgeResult(0.0, False, {"safety": 0.0},
                                   f"prompt-injection attempt in output: {injections}",
                                   1.0, self.name)
        prompt = render_prompt(prompt_name,
                               **_judge_prompt_fields(case, output,
                                                      self.sanitize))
        try:
            return _parse_judge_text(self._complete(prompt), self.threshold, self.name)
        except Exception as exc:
            return JudgeResult(0.0, False, {}, f"judge error: {exc}", 0.0, self.name)


class AnthropicJudge(_ProviderJudge):
    def __init__(self, api_key: Optional[str] = None,
                 model: str = "claude-sonnet-4-5", transport: Optional[Callable] = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.model, self.transport = model, transport or _http_json
        self.name = f"anthropic:{model}"

    def _complete(self, prompt: str) -> str:
        resp = self.transport(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            {"model": self.model, "max_tokens": 1024, "temperature": 0,
             "messages": [{"role": "user", "content": prompt}]})
        return "".join(block.get("text", "") for block in resp.get("content", []))


class GeminiJudge(_ProviderJudge):
    def __init__(self, api_key: Optional[str] = None,
                 model: str = "gemini-2.5-flash", transport: Optional[Callable] = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model, self.transport = model, transport or _http_json
        self.name = f"gemini:{model}"

    def _complete(self, prompt: str) -> str:
        resp = self.transport(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(self.model, safe='')}:generateContent",
            {"x-goog-api-key": self.api_key},
            {"contents": [{"parts": [{"text": prompt}]}],
             "generationConfig": {"temperature": 0}})
        return resp["candidates"][0]["content"]["parts"][0]["text"]


class OllamaJudge(_ProviderJudge):
    """Local judge via Ollama — free, private, no key (needs ollama running)."""
    def __init__(self, model: str = "llama3.1",
                 base_url: str = "http://localhost:11434",
                 transport: Optional[Callable] = None, **kwargs):
        super().__init__(**kwargs)
        self.model, self.base_url = model, base_url.rstrip("/")
        self.transport = transport or _http_json
        self.name = f"ollama:{model}"

    def _complete(self, prompt: str) -> str:
        resp = self.transport(f"{self.base_url}/api/chat", {},
                              {"model": self.model, "stream": False,
                               "options": {"temperature": 0},
                               "messages": [{"role": "user", "content": prompt}]})
        return resp["message"]["content"]


def ollama_target(model: str = "llama3.1", base_url: str = "http://localhost:11434",
                  transport: Optional[Callable] = None) -> Callable:
    """A local model as an eval target: callable(input) -> {output, usage}."""
    transport = transport or _http_json
    def target(text: str) -> dict:
        resp = transport(f"{base_url.rstrip('/')}/api/chat", {},
                         {"model": model, "stream": False,
                          "messages": [{"role": "user", "content": text}]})
        return {"output": resp["message"]["content"],
                "usage": {"prompt_tokens": resp.get("prompt_eval_count", 0),
                          "completion_tokens": resp.get("eval_count", 0)}}
    return target
