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


def run_payload(payload: dict, store=None) -> dict:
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
    history = [run]
    saved_id = None
    if store is not None and payload.get("save", True):
        saved_id = store.save_run(run)
        history = [store.get_run(r["id"]) for r in
                   reversed(store.list_runs(name=run.name, limit=100))]
    return {"pass_rate": run.pass_rate, "passed": run.passed_count,
            "total": run.total, "critical_failures": run.critical_failures,
            "decision": gate.decision, "reasons": gate.reasons,
            "saved_run_id": saved_id, "history_runs": len(history),
            "dashboard_html": render_dashboard(history)}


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
:root{--bg:#f7f2e7;--surface:#fffef9;--surface2:#fbf7ec;--border:#ddd3bf;
--ink:#211d18;--muted:#77705f;--accent:#6d1220;--brass:#a8834a;
--ok:#2e6b46;--warn:#96690f;--bad:#a4262c}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);
background:var(--bg) repeating-linear-gradient(0deg,transparent,transparent 27px,rgba(168,131,74,.05) 28px);
font-family:'Helvetica Neue',Helvetica,Arial,sans-serif;-webkit-font-smoothing:antialiased}
.wrap{max-width:1120px;margin:0 auto;padding:0 26px 56px}
nav{display:flex;align-items:baseline;justify-content:space-between;padding:22px 0 14px;
border-bottom:3px double var(--accent)}
.brand{font-family:Georgia,'Times New Roman',serif;font-size:24px;font-weight:700;letter-spacing:-.01em}
.brand .thin{font-weight:400;font-style:italic;color:var(--muted);font-size:16px;margin-left:8px}
.logo{display:none}
.nav-meta{color:var(--muted);font-size:12px;font-family:ui-monospace,Menlo,monospace}
.eyebrow{color:var(--accent);font-size:11px;font-weight:700;letter-spacing:.22em;
text-transform:uppercase;margin-top:34px}
.eyebrow::after{content:"";display:block;width:44px;border-top:2px solid var(--brass);margin-top:8px}
h1{font-family:Georgia,'Times New Roman',serif;font-size:36px;font-weight:700;
margin:10px 0 6px;letter-spacing:-.015em}
.subtitle{color:var(--muted);font-size:14.5px;line-height:1.55}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.muted{color:var(--muted)}

.panel{background:var(--surface);border:1px solid var(--border);border-top:3px solid var(--accent);
padding:24px;margin-bottom:16px}
.panel h2{font-family:Georgia,serif;font-size:20px;margin:0 0 4px}
.hint{color:var(--muted);font-size:12.5px;margin:0 0 18px;font-style:italic;line-height:1.55}
.row{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:700px){.row{grid-template-columns:1fr}}
label{display:block;font-size:10.5px;font-weight:700;letter-spacing:.13em;
text-transform:uppercase;color:var(--muted);margin:0 0 7px}
input,textarea,select{width:100%;background:var(--bg);color:var(--ink);
border:1px solid var(--border);padding:11px 13px;font-size:14px;
font-family:inherit;outline:none;margin-bottom:16px}
input:focus,textarea:focus,select:focus{border-color:var(--accent);background:#fff}
textarea{resize:vertical;min-height:66px;line-height:1.5}
.case{border:1px solid var(--border);border-left:4px solid var(--brass);
padding:20px;margin-bottom:16px;background:var(--surface2)}
.case-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.case-title{font-weight:700;font-size:14px}
.btn{background:var(--surface);color:var(--ink);border:1.5px solid var(--ink);
padding:9px 18px;font-size:13px;font-weight:700;cursor:pointer}
.btn:hover{background:var(--ink);color:var(--surface)}
.btn-primary{background:var(--accent);border-color:var(--accent);color:#fff;
padding:13px 34px;font-size:15px;letter-spacing:.03em}
.btn-primary:hover{background:#520d18;color:#fff}
.btn-danger{color:var(--bad);border-color:var(--bad)}
.btn-danger:hover{background:var(--bad);color:#fff}
.actions{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:6px}
.check{display:flex;align-items:center;gap:8px;font-size:13.5px;color:var(--muted)}
.check input{width:auto;margin:0;accent-color:var(--accent)}
#import-file{display:none}
#import-status{font-size:13px;color:var(--ok);font-weight:600}
#error{color:var(--bad);font-size:14px;font-weight:600}
#result{display:none}
iframe{width:100%;height:1150px;border:1px solid var(--border);background:var(--surface)}
</style></head><body><div class="wrap">
<nav><div class="brand">EvalForge
<span class="thin">new evaluation</span></div>
<div style="display:flex;gap:10px">
<button class="btn" onclick="document.getElementById('import-file').click()">Import JSON / CSV</button>
<button class="btn" onclick="loadSample()">Load sample</button></div>
<input type="file" id="import-file" accept=".json,.csv" onchange="importFile(this)"></nav>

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
<button class="btn btn-primary" onclick="runEval()">Run evaluation</button>
<label class="check"><input type="checkbox" id="save" checked>
Save run to history (trend across runs)</label>
<span id="import-status"></span><span id="error"></span></div>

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
  return {save: document.getElementById('save').checked,
          name: document.getElementById('name').value,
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
    data.decision;
  document.getElementById('summary').textContent =
    `${(data.pass_rate * 100).toFixed(1)}% pass (${data.passed}/${data.total}) · ` +
    `${data.critical_failures} critical failure(s) · ${data.reasons.join('; ')}` +
    (data.saved_run_id ? ` · saved as run #${data.saved_run_id} (${data.history_runs} in history)` : '');
  document.getElementById('dashboard').srcdoc = data.dashboard_html;
  document.getElementById('result').scrollIntoView({behavior: 'smooth'});
}
function parseCsv(text) {
  const rows = []; let row = [], cell = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { row.push(cell); cell = ''; }
    else if (ch === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; }
    else if (ch !== '\r') cell += ch;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  const headers = rows[0].map(h => h.trim());
  return rows.slice(1).filter(r => r.some(c => c.trim())).map(r =>
    Object.fromEntries(headers.map((h, i) => [h, (r[i] || '').trim()])));
}
async function importFile(input) {
  const file = input.files[0]; if (!file) return;
  const text = await file.text();
  let cases = [], outputs = {};
  try {
    if (file.name.endsWith('.csv')) {
      cases = parseCsv(text);
      cases.forEach(c => { if (c.output) outputs[c.id] = c.output; });
    } else {
      const data = JSON.parse(text);
      cases = Array.isArray(data) ? data : (data.cases || []);
      outputs = data.outputs || {};
      if (data.name) document.getElementById('name').value = data.name;
      if (data.model) document.getElementById('model').value = data.model;
    }
  } catch (e) {
    document.getElementById('error').textContent = 'Import failed: ' + e.message;
    return;
  }
  document.getElementById('cases').innerHTML = ''; counter = 0;
  cases.forEach(c => addCase({
    id: c.id, input: c.input, category: c.category, severity: c.severity,
    must_include: Array.isArray(c.rubric?.must_include)
      ? c.rubric.must_include.join(', ') : (c.must_include || ''),
    must_not_include: Array.isArray(c.rubric?.must_not_include)
      ? c.rubric.must_not_include.join(', ') : (c.must_not_include || ''),
    expected: c.expected || '', output: outputs[c.id] || c.output || '',
  }));
  document.getElementById('import-status').textContent =
    `Imported ${cases.length} case(s) from ${file.name}`;
}
addCase({id: 'case-1'});
</script></body></html>"""


def serve_app(port: int = 8765, db_path: str = 'evalforge_runs.db') -> None:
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
                result = run_payload(payload, store=getattr(self, 'store', None))
            except Exception as exc:  # surface, never crash the server
                result = {"error": f"{type(exc).__name__}: {exc}"}
            self._send(json.dumps(result).encode(), "application/json")

        def log_message(self, *args):
            pass

    from .scale import RunStore
    store = RunStore(db_path)
    Handler.store = store
    print(f"EvalForge app at http://localhost:{port} (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
