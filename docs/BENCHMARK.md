# EvalForge vs incumbents — honest comparison

Feature comparison from public docs (Dec 2026). This is **not** a head-to-head
quality benchmark: no shared dataset has been run through all four tools yet,
and EvalForge's demo/calibration data is synthetic. Treat quality claims
accordingly.

| | EvalForge | RAGAS | DeepEval | Promptfoo |
|---|---|---|---|---|
| Focus | Ship gate + evals for any AI feature | RAG metrics | LLM unit tests (pytest-style) | Prompt/model comparison, red-teaming |
| Dependencies | **Zero** (stdlib only) | LangChain ecosystem | Several | Node.js |
| Offline/no-key mode | Yes (heuristic judge, labelled) | Limited | Limited | Partial |
| Judge calibration vs humans | Built-in (kappa/ECE) | Not core | Partial | Not core |
| Ship/no-ship gate + CI exit code | Built-in + GitHub Action | DIY | CI support | CI support |
| Experiment tracking | SQLite store, trends, alerts | Integrations | Confident AI platform | Local viewer |
| Dashboard | HTML report only | Via integrations | Hosted platform | Built-in viewer |
| Community/users | New — none yet | Large | Large | Large |
| Live-validated judge | Yes — kappa 0.875, n=16 synthetic labels | Yes | Yes | Yes |

**Where EvalForge wins today:** zero-dependency install, offline gate,
calibration-first judging, one tool for datasets→gate→tracking→CI.
**Where it loses:** no users, no hosted dashboard, no proven judge quality,
smaller metric validation. The roadmap (docs/ROADMAP.md) closes these in order.
