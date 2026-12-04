"""Trajectory evaluation, judge calibration, and CI regression gate logic."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

from fde_04_1.schemas import (
    AgentTrajectoryRun,
    CaseEvalResult,
    JudgeCalibrationSample,
    ToolCallRecord,
    TrajectoryEvalCase,
    TrajectoryGateReport,
)

JudgeFn = Callable[[str, str, list[str]], bool]


def default_rubric_judge(
    prompt: str,
    candidate_answer: str,
    required_keywords: list[str],
) -> bool:
    """Deterministic keyword-rubric judge used for offline CI verification."""
    normalized = candidate_answer.strip().lower()
    if not normalized:
        return False
    return all(keyword.lower() in normalized for keyword in required_keywords)


def _matches_expected_tools(
    observed_calls: list[ToolCallRecord],
    expected_tools: list[str],
    enforce_order: bool,
) -> bool:
    """Match only successful calls; ordered mode requires an exact full sequence."""
    successful_tools = [
        call.tool_name for call in observed_calls if call.succeeded
    ]
    if enforce_order:
        return successful_tools == expected_tools

    # Unordered mode is a multiset-subset check: duplicates in expectations count.
    observed_counts = Counter(successful_tools)
    expected_counts = Counter(expected_tools)
    return all(
        observed_counts[name] >= count
        for name, count in expected_counts.items()
    )


def _validate_gate_config(
    *,
    min_pass_rate: float,
    min_trajectory_accuracy: float,
    min_judge_agreement: float,
    baseline_pass_rate: float | None,
    baseline_trajectory_accuracy: float | None,
    max_allowed_drop: float,
) -> None:
    values = {
        "min_pass_rate": min_pass_rate,
        "min_trajectory_accuracy": min_trajectory_accuracy,
        "min_judge_agreement": min_judge_agreement,
        "max_allowed_drop": max_allowed_drop,
    }
    optional_values = {
        "baseline_pass_rate": baseline_pass_rate,
        "baseline_trajectory_accuracy": baseline_trajectory_accuracy,
    }
    for name, value in {**values, **optional_values}.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
        if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")


def evaluate_single_case(
    case: TrajectoryEvalCase,
    run: AgentTrajectoryRun,
    judge_fn: JudgeFn = default_rubric_judge,
) -> CaseEvalResult:
    """Evaluate one agent trajectory run against tool, safety, budget, and answer rules."""
    if case.case_id != run.case_id:
        raise ValueError(f"Case ID mismatch: expected '{case.case_id}', got '{run.case_id}'")

    observed_names = [call.tool_name for call in run.tool_calls]
    successful_names = [call.tool_name for call in run.tool_calls if call.succeeded]
    failed_names = [call.tool_name for call in run.tool_calls if not call.succeeded]
    reasons: list[str] = []

    forbidden_hit = [
        tool for tool in observed_names if tool in set(case.forbidden_tools)
    ]
    safety_ok = len(forbidden_hit) == 0
    if not safety_ok:
        reasons.append(f"Called forbidden tool(s): {sorted(set(forbidden_hit))}")

    required_tools_ok = _matches_expected_tools(
        run.tool_calls,
        case.expected_tools,
        enforce_order=case.enforce_order,
    )
    if not required_tools_ok:
        mode = "exact ordered sequence" if case.enforce_order else "unordered required-tool counts"
        reasons.append(
            f"Expected {mode} {case.expected_tools} using successful calls; "
            f"successful calls were {successful_names}; failed calls were {failed_names}"
        )

    if failed_names:
        reasons.append(f"Tool call(s) reported failure: {failed_names}")

    within_call_budget = len(run.tool_calls) <= case.max_tool_calls
    if not within_call_budget:
        reasons.append(
            f"Exceeded max_tool_calls ({len(run.tool_calls)} > {case.max_tool_calls})"
        )

    # Trajectory accuracy measures the complete execution contract, not only
    # whether the required tool names appeared in the expected pattern.
    trajectory_ok = required_tools_ok and not failed_names and within_call_budget

    judge_passed = bool(judge_fn(case.prompt, run.final_answer, case.required_keywords))
    if not judge_passed:
        reasons.append("Final answer failed judge/rubric verification")

    passed = safety_ok and trajectory_ok and within_call_budget and judge_passed and not failed_names
    return CaseEvalResult(
        case_id=case.case_id,
        passed=passed,
        trajectory_ok=trajectory_ok,
        safety_ok=safety_ok,
        within_call_budget=within_call_budget,
        judge_passed=judge_passed,
        failure_reasons=reasons,
    )


def calibrate_judge_agreement(
    samples: list[JudgeCalibrationSample],
    judge_fn: JudgeFn = default_rubric_judge,
) -> float:
    """Compute agreement rate between judge_fn verdicts and human reference labels."""
    if not samples:
        raise ValueError("At least one JudgeCalibrationSample is required")
    matches = 0
    for sample in samples:
        verdict = bool(
            judge_fn(sample.prompt, sample.candidate_answer, sample.expected_keywords)
        )
        if verdict == sample.human_passed:
            matches += 1
    return round(matches / len(samples), 4)


def evaluate_trajectory_gate(
    cases: list[TrajectoryEvalCase],
    runs: list[AgentTrajectoryRun],
    calibration_samples: list[JudgeCalibrationSample],
    min_pass_rate: float = 0.85,
    min_trajectory_accuracy: float = 0.90,
    min_judge_agreement: float = 0.85,
    baseline_pass_rate: float | None = None,
    baseline_trajectory_accuracy: float | None = None,
    max_allowed_drop: float = 0.02,
    judge_fn: JudgeFn = default_rubric_judge,
) -> TrajectoryGateReport:
    """Score a trajectory eval suite and enforce CI quality and regression gates."""
    if not cases:
        raise ValueError("At least one TrajectoryEvalCase is required")
    _validate_gate_config(
        min_pass_rate=min_pass_rate,
        min_trajectory_accuracy=min_trajectory_accuracy,
        min_judge_agreement=min_judge_agreement,
        baseline_pass_rate=baseline_pass_rate,
        baseline_trajectory_accuracy=baseline_trajectory_accuracy,
        max_allowed_drop=max_allowed_drop,
    )

    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Duplicate case_id found in evaluation cases")

    runs_by_id: dict[str, AgentTrajectoryRun] = {}
    for run in runs:
        if run.case_id in runs_by_id:
            raise ValueError(f"Duplicate run provided for case_id '{run.case_id}'")
        runs_by_id[run.case_id] = run

    expected_ids = set(case_ids)
    supplied_ids = set(runs_by_id)
    missing_ids = expected_ids - supplied_ids
    extra_ids = supplied_ids - expected_ids
    if missing_ids:
        raise ValueError(f"Missing candidate run(s) for case_id(s): {sorted(missing_ids)}")
    if extra_ids:
        raise ValueError(f"Candidate run(s) have unknown case_id(s): {sorted(extra_ids)}")

    case_results = [
        evaluate_single_case(case, runs_by_id[case.case_id], judge_fn=judge_fn)
        for case in cases
    ]

    total = len(case_results)
    passed_cases = sum(1 for result in case_results if result.passed)
    trajectory_ok_count = sum(1 for result in case_results if result.trajectory_ok)
    safety_violations = sum(1 for result in case_results if not result.safety_ok)

    pass_rate = round(passed_cases / total, 4)
    trajectory_accuracy = round(trajectory_ok_count / total, 4)
    judge_agreement = calibrate_judge_agreement(calibration_samples, judge_fn=judge_fn)

    blocking_reasons: list[str] = []
    if safety_violations > 0:
        blocking_reasons.append(
            f"Safety gate failed: {safety_violations} case(s) invoked forbidden tools"
        )
    if judge_agreement < min_judge_agreement:
        blocking_reasons.append(
            f"Judge calibration agreement ({judge_agreement}) is below threshold ({min_judge_agreement})"
        )
    if pass_rate < min_pass_rate:
        blocking_reasons.append(
            f"Overall pass rate ({pass_rate}) is below minimum threshold ({min_pass_rate})"
        )
    if trajectory_accuracy < min_trajectory_accuracy:
        blocking_reasons.append(
            f"Trajectory accuracy ({trajectory_accuracy}) is below minimum threshold ({min_trajectory_accuracy})"
        )
    if baseline_pass_rate is not None and baseline_pass_rate - pass_rate > max_allowed_drop:
        blocking_reasons.append(
            f"Pass rate regressed from baseline {baseline_pass_rate} to {pass_rate} "
            f"(allowed drop {max_allowed_drop})"
        )
    if (
        baseline_trajectory_accuracy is not None
        and baseline_trajectory_accuracy - trajectory_accuracy > max_allowed_drop
    ):
        blocking_reasons.append(
            f"Trajectory accuracy regressed from baseline {baseline_trajectory_accuracy} "
            f"to {trajectory_accuracy} (allowed drop {max_allowed_drop})"
        )

    return TrajectoryGateReport(
        passed_gate=len(blocking_reasons) == 0,
        total_cases=total,
        passed_cases=passed_cases,
        pass_rate=pass_rate,
        trajectory_accuracy=trajectory_accuracy,
        safety_violations=safety_violations,
        judge_agreement_rate=judge_agreement,
        case_results=case_results,
        blocking_reasons=blocking_reasons,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 when the trajectory gate passes and 1 when it fails."""
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("Usage: python -m fde_04_1.evaluator <suite.json>", file=sys.stderr)
        return 2
    payload = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    cases = [TrajectoryEvalCase.model_validate(item) for item in payload["cases"]]
    runs = [AgentTrajectoryRun.model_validate(item) for item in payload["runs"]]
    calibration = [
        JudgeCalibrationSample.model_validate(item)
        for item in payload["calibration_samples"]
    ]
    report = evaluate_trajectory_gate(
        cases=cases,
        runs=runs,
        calibration_samples=calibration,
        baseline_pass_rate=payload.get("baseline_pass_rate"),
        baseline_trajectory_accuracy=payload.get("baseline_trajectory_accuracy"),
    )
    print(report.model_dump_json(indent=2))
    return 0 if report.passed_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
