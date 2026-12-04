# fde-04-1: Agent Trajectory Evals & Regression Gates

Reference implementation for **FDE Module 04.1 (Agent Trajectory Evals & Regression Gates)**.

## What This Covers

- **Strict trajectory & budget evaluation:** Checks exact ordered sequences or unordered required-tool counts across successful (`succeeded=True`) calls, enforces `max_tool_calls` limits, fails cases with failed tool calls, and treats any forbidden tool call as a safety violation.
- **Judge calibration & suite validation:** Measures agreement against human-labeled calibration samples and validates gate thresholds, baselines, and suite/run ID consistency.
- **CI regression gates & CLI:** Blocks releases on safety violations, uncalibrated judges, threshold misses, or baseline regressions, returning exit code `1` from the CLI when blocked.

## Setup & Running Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
python -m pytest -v
