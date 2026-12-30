# Contributing

Thanks for helping make evals trustworthy.

## Setup
```bash
git clone https://github.com/shubham190306/EvalForge
cd EvalForge
python -m unittest discover -s tests   # zero dependencies, no API key
python -m examples.demo
```

## Rules that keep this project honest
- No new runtime dependencies in the core. Optional integrations must lazy-import
  and fail with a clear message, never silently downgrade.
- Approximations are labelled approximations (heuristic judge, hash embeddings,
  METEOR approximation). Synthetic data/metrics are labelled synthetic.
- Judge errors surface as failed cases, never silent passes.
- Every feature ships with tests that run offline with fake transports.

## Pull requests
- One change per PR, tests included, CHANGELOG updated.
- New metrics go in `evalforge/techniques.py` and the parameter registry.
- New judge prompts go in `evalforge/prompts.py` with a version bump.
