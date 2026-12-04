# fde-04-1: Agent Trajectory Evals & Regression Gates

Reference implementation for **FDE Module 04.1 (Agent Trajectory Evals & Regression Gates)**.

## What This Covers

- **Multi-step trajectory evaluation:** Scores ordered and unordered expected tool sequences, enforces zero-tolerance forbidden-tool checks, and checks tool-call budgets.
- **Judge calibration verification:** Measures agreement between automated judge verdicts and human-labeled calibration samples before trusting suite scores.
- **CI regression gates:** Blocks releases on safety violations, uncalibrated judges, threshold misses, or baseline regressions with a non-zero CLI exit code.

## Setup & Running Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
python -m pytest -v
