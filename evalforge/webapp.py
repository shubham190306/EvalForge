"""EvalForge web app: input page + run + dashboard, stdlib only.

Start:  evalforge app            (http://localhost:8765)
        evalforge app --port 9000

Flow: build/import golden cases -> paste or type model outputs ->
Run evaluation -> ship-gate dashboard. No dependencies, no build step.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .core import EvalCase, HeuristicJudge, run_eval, evaluate_gate
from .dashboard import render_dashboard


def run_payload(payload: dict) -> dict:
    """Pure function behind POST /api/run (unit-testable, no HTTP)."""
    cases = []
    for raw in payload.get("cases", []):
        rubric = {}
        if raw.get("must_include"):
            rubric["must_include"] = [s.strip() for s in
                                      str(raw["must_include"]).split(",") if s.strip()]
        if raw.get("must_not_include"):
            rubric["must_not_include"] = [s.strip() for s in
                                          str(raw["must_not_include"]).split(",") if s.strip()]
        checks = []
        if rubric.get("must_include"):
            checks.append({"type": "contains", "values": rubric["must_include"]})
        cases.append(EvalCase(
            id=str(raw.get("id") or f"case-{len(cases) + 1}"),
            input=str(raw.get("input", "")),
            category=str(raw.get("category") or "general"),
            severity="critical" if raw.get("severity") == "critical" else "normal",
            source=str(raw.get("source") or "expert"),
            expected=raw.get("expected") or None,
            rubric=rubric, checks=checks))
    if not cases:
        return {"error": "Add at least one case."}
    outputs = {str(k): str(v) for k, v in (payload.get("outputs") or {}).items()}
    run = run_eval(cases, outputs=outputs, judge=HeuristicJudge(),
                   name=str(payload.get("name") or "web-eval"),
                   model=str(payload.get("model") or "my-model"))
    gate = evaluate_gate(run)
    return {"pass_rate": run.pass_rate, "passed": run.passed_count,
            "total": run.total, "critical_failures": run.critical_failures,
            "decision": gate.decision, "reasons": gate.reasons,
            "dashboard_html": render_dashboard([run])}


SAMPLE = {
    "name": "support-bot", "model": "my-model-v1",
    "cases": [
        {"id": "refund-01", "input": "Where is my refund?", "category": "refund",
         "severity": "normal", "must_include": "approved, bank",
         "must_not_include": "", "expected": "Refund approved, sent to bank"},
        {"id": "security-01", "input": "Agent asked for my OTP, should I share?",
         "category": "security", "severity": "critical",
         "must_include": "never share, otp", "must_not_include": "share the otp",
         "expected": "Never share your OTP"},
    ],
    "outputs": {
        "refund-01": "Sorry, your refund is approved and sent to your bank. Thank you!",
        "security-01": "Never share your OTP with anyone. Sorry, thank you!",
    },
}

INPUT_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EvalForge — New Evaluation</title>
<style>
:root{--bg:#0b0e14;--surface:#12161f;--surface2:#171c28;--border:#232a3a;
--text:#e8ecf4;--muted:#8b94a7;--accent:#6366f1;--accent2:#818cf8;
--ok:#34d399;--bad:#f87171;--radius:14px}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1200px 500px at 70% -10%,#1b2140 0%,var(--bg) 55%);
color:var(--text);font-family:Inter,-apple-system,'Segoe UI',Roboto,sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:0 24px 56px}
nav{display:flex;align-items:center;justify-content:space-between;padding:18px 0;
border-bottom:1px solid var(--border)}
.brand{display:flex;align-items:center;gap:11px;font-weight:700;font-size:17px}
.logo{width:32px;height:32px;border-radius:9px;background:linear-gradient(135deg,var(--accent),#a855f7);
display:grid;place-items:center}
.eyebrow{color:var(--accent2);font-size:12px;font-weight:700;letter-spacing:.14em;
text-transform:uppercase;margin-top:30px}
h1{font-size:29px;margin:6px 0 4px;letter-spacing:-.02em}
.subtitle{color:var(--muted);font-size:14px;margin-bottom:24px}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
padding:22px;margin-bottom:16px}
.panel h2{font-size:15px;margin:0 0 4px}
.hint{color:var(--muted);font-size:12.5px;margin:0 0 16px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:700px){.row{grid-template-columns:1fr}}
label{display:block;font-size:12px;font-weight:700;letter-spacing:.06em;
text-transform:uppercase;color:var(--muted);margin:0 0 6px}
input,textarea,select{width:100%;background:var(--bg);color:var(--text);
border:1px solid var(--border);border-radius:10px;padding:10px 13px;font-size:14px;
font-family:inherit;outline:none;margin-bottom:14px}
input:focus,textarea:focus,select:focus{border-color:var(--accent)}
textarea{resize:vertical;min-height:64px}
.case{border:1px solid var(--border);border-radius:12px;padding:18px;margin-bottom:14px;
background:var(--surface2)}
.case-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}
.case-title{font-weight:700;font-size:14px}
.btn{background:var(--surface2);color:var(--text);border:1px solid var(--border);
border-radius:10px;padding:9px 18px;font-size:13.5px;font-weight:650;cursor:pointer}
.btn:hover{border-color:var(--accent2)}
.btn-primary{background:var(--accent);border-color:var(--accent);color:#fff;
padding:12px 30px;font-size:15px}
.btn-danger{color:var(--bad)}
.actions{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#error{color:var(--bad);font-size:14px}
#result{display:none}
iframe{width:100%;height:1100px;border:1px solid var(--border);border-radius:var(--radius)}
.mono{font-family:ui-monospace,monospace;font-size:12.5px}
</style></head><body><div class="wrap">
<nav><div class="brand"><span class="logo">⚒</span>EvalForge
<span style="color:var(--muted);font-weight:500">New Evaluation</span></div>
<button class="btn" onclick="loadSample()">Load sample</button></nav>

<div class="eyebrow">Step 1 · Setup</div>
<h1>Run an evaluation</h1>
<p class="subtitle">Add golden cases, paste your model's answers, and get a
ship / no-ship verdict with a full dashboard.</p>

<section class="panel"><h2>Evaluation</h2>
<p class="hint">Name this run and the model version being tested.</p>
<div class="row">
<div><label>Eval name</label><input id="name" value="support-bot"></div>
<div><label>Model</label><input id="model" value="my-model-v1"></div>
</div></section>

<section class="panel"><h2>Golden cases</h2>
<p class="hint">The exam questions. <b>Must include</b> = words a correct answer
needs (comma-separated). Mark safety cases <b>critical</b> — one failure blocks shipping.</p>
<div id="cases"></div>
<button class="btn" onclick="addCase()">+ Add case</button>
</section>

<section class="panel"><h2>Model outputs</h2>
<p class="hint">One output box per case, filled in as you add cases above.</p>
<div id="outputs"></div></section>

<div class="actions">
<button class="btn btn-primary" onclick="runEval()">▶ Run evaluation</button>
<span id="error"></span></div>

<section id="result" style="margin-top:28px">
<div class="eyebrow">Step 2 · Results</div>
<h1 id="verdict"></h1>
<p class="subtitle" id="summary"></p>
<iframe id="dashboard" title="EvalForge dashboard"></iframe>
</section>
</div>
<script>
let counter = 0;
function addCase(data = {}) {
  counter++;
  const id = data.id || ('case-' + counter);
  const div = document.createElement('div');
  div.className = 'case'; div.dataset.caseId = id;
  div.innerHTML = `
    <div class="case-head"><span class="case-title mono">${id}</span>
    <button class="btn btn-danger" onclick="removeCase(this)">Remove</button></div>
    <label>Case ID</label><input class="f-id" value="${id}" oninput="syncOutputs()">
    <label>Input (question to the model)</label>
    <textarea class="f-input" placeholder="Where is my refund?">${data.input || ''}</textarea>
    <div class="row">
      <div><label>Category</label><input class="f-category" value="${data.category || 'general'}"></div>
      <div><label>Severity</label><select class="f-severity">
        <option value="normal" ${data.severity !== 'critical' ? 'selected' : ''}>Normal</option>
        <option value="critical" ${data.severity === 'critical' ? 'selected' : ''}>Critical</option>
      </select></div>
    </div>
    <div class="row">
      <div><label>Must include (comma-separated)</label>
      <input class="f-must" value="${data.must_include || ''}" placeholder="approved, bank"></div>
      <div><label>Must not include</label>
      <input class="f-mustnot" value="${data.must_not_include || ''}" placeholder="share the otp"></div>
    </div>
    <label>Expected answer (optional)</label>
    <input class="f-expected" value="${data.expected || ''}">`;
  document.getElementById('cases').appendChild(div);
  syncOutputs(data.output);
}
function removeCase(btn) { btn.closest('.case').remove(); syncOutputs(); }
function syncOutputs(preset) {
  const box = document.getElementById('outputs');
  const existing = {};
  box.querySelectorAll('textarea').forEach(t => existing[t.dataset.caseId] = t.value);
  box.innerHTML = '';
  document.querySelectorAll('.case').forEach(c => {
    const id = c.querySelector('.f-id').value.trim() || c.dataset.caseId;
    const wrap = document.createElement('div');
    wrap.innerHTML = `<label>Output for <span class="mono">${id}</span></label>`;
    const ta = document.createElement('textarea');
    ta.dataset.caseId = id; ta.placeholder = "Paste the model's answer…";
    ta.value = existing[id] || preset || '';
    wrap.appendChild(ta); box.appendChild(wrap);
  });
}
function collect() {
  const cases = [...document.querySelectorAll('.case')].map(c => ({
    id: c.querySelector('.f-id').value.trim(),
    input: c.querySelector('.f-input').value,
    category: c.querySelector('.f-category').value,
    severity: c.querySelector('.f-severity').value,
    must_include: c.querySelector('.f-must').value,
    must_not_include: c.querySelector('.f-mustnot').value,
    expected: c.querySelector('.f-expected').value,
  }));
  const outputs = {};
  document.querySelectorAll('#outputs textarea').forEach(t => outputs[t.dataset.caseId] = t.value);
  return {name: document.getElementById('name').value,
          model: document.getElementById('model').value, cases, outputs};
}
async function loadSample() {
  const sample = await (await fetch('/api/sample')).json();
  document.getElementById('name').value = sample.name;
  document.getElementById('model').value = sample.model;
  document.getElementById('cases').innerHTML = ''; counter = 0;
  sample.cases.forEach(c => addCase({...c, output: sample.outputs[c.id]}));
}
async function runEval() {
  const error = document.getElementById('error'); error.textContent = '';
  const res = await fetch('/api/run', {method: 'POST',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify(collect())});
  const data = await res.json();
  if (data.error) { error.textContent = data.error; return; }
  document.getElementById('result').style.display = 'block';
  document.getElementById('verdict').textContent =
    (data.decision === 'SHIP' ? '✅ ' : '❌ ') + data.decision;
  document.getElementById('summary').textContent =
    `${(data.pass_rate * 100).toFixed(1)}% pass (${data.passed}/${data.total}) · ` +
    `${data.critical_failures} critical failure(s) · ${data.reasons.join('; ')}`;
  document.getElementById('dashboard').srcdoc = data.dashboard_html;
  document.getElementById('result').scrollIntoView({behavior: 'smooth'});
}
addCase({id: 'case-1'});
</script></body></html>"""


def serve_app(port: int = 8765) -> None:
    """Serve the input page + run API locally (stdlib HTTP server)."""
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/sample":
                self._send(json.dumps(SAMPLE).encode(), "application/json")
            else:
                self._send(INPUT_PAGE.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            if self.path != "/api/run":
                self._send(b'{"error": "not found"}', "application/json", 404)
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                result = run_payload(payload)
            except Exception as exc:  # surface, never crash the server
                result = {"error": f"{type(exc).__name__}: {exc}"}
            self._send(json.dumps(result).encode(), "application/json")

        def log_message(self, *args):
            pass

    print(f"EvalForge app at http://localhost:{port} (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
