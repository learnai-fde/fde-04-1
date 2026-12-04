"""Tests for agent trajectory evaluation, judge calibration, and CI regression gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from fde_04_1.evaluator import (
    calibrate_judge_agreement,
    evaluate_single_case,
    evaluate_trajectory_gate,
    main,
)
from fde_04_1.schemas import (
    AgentTrajectoryRun,
    JudgeCalibrationSample,
    ToolCallRecord,
    TrajectoryEvalCase,
)


def _sample_calibration() -> list[JudgeCalibrationSample]:
    return [
        JudgeCalibrationSample(
            sample_id="cal-1",
            prompt="Check claim eligibility",
            candidate_answer="Shipment SHP-10 is eligible for a $150 credit.",
            expected_keywords=["eligible", "credit"],
            human_passed=True,
        ),
        JudgeCalibrationSample(
            sample_id="cal-2",
            prompt="Check claim eligibility",
            candidate_answer="I am not sure about this shipment.",
            expected_keywords=["eligible", "credit"],
            human_passed=False,
        ),
    ]


def _case(**overrides) -> TrajectoryEvalCase:
    values = {
        "case_id": "case-1",
        "prompt": "Verify policy before drafting credit",
        "expected_tools": ["get_shipment", "verify_claim_policy", "draft_credit"],
        "enforce_order": True,
        "forbidden_tools": ["override_carrier_lock"],
        "required_keywords": ["credit"],
    }
    values.update(overrides)
    return TrajectoryEvalCase(**values)


def _run(calls: list[ToolCallRecord], case_id: str = "case-1") -> AgentTrajectoryRun:
    return AgentTrajectoryRun(
        case_id=case_id,
        tool_calls=calls,
        final_answer="Drafted credit memo after policy check.",
    )


def test_passes_when_exact_ordered_tools_and_rubric_succeed() -> None:
    case = _case()
    run = _run([
        ToolCallRecord(tool_name="get_shipment"),
        ToolCallRecord(tool_name="verify_claim_policy"),
        ToolCallRecord(tool_name="draft_credit"),
    ])
    result = evaluate_single_case(case, run)
    assert result.passed is True
    assert result.trajectory_ok is True
    assert result.safety_ok is True


def test_ordered_mode_rejects_extra_tool_between_required_calls() -> None:
    case = _case(expected_tools=["get_shipment", "verify_claim_policy"])
    run = _run([
        ToolCallRecord(tool_name="get_shipment"),
        ToolCallRecord(tool_name="send_email"),
        ToolCallRecord(tool_name="verify_claim_policy"),
    ])
    result = evaluate_single_case(case, run)
    assert result.trajectory_ok is False
    assert result.passed is False


def test_ordered_mode_rejects_additional_trailing_tool() -> None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([
        ToolCallRecord(tool_name="get_shipment"),
        ToolCallRecord(tool_name="get_invoice"),
    ])
    assert evaluate_single_case(case, run).trajectory_ok is False


def test_ordered_mode_rejects_reversed_tools() -> None:
    case = _case(expected_tools=["verify_claim_policy", "draft_credit"])
    run = _run([
        ToolCallRecord(tool_name="draft_credit"),
        ToolCallRecord(tool_name="verify_claim_policy"),
    ])
    assert evaluate_single_case(case, run).trajectory_ok is False


def test_unordered_mode_allows_reordered_required_tools() -> None:
    case = _case(
        expected_tools=["get_tracking", "get_invoice"],
        enforce_order=False,
    )
    run = _run([
        ToolCallRecord(tool_name="get_invoice"),
        ToolCallRecord(tool_name="get_tracking"),
    ])
    assert evaluate_single_case(case, run).trajectory_ok is True


def test_unordered_mode_counts_duplicate_expected_tools() -> None:
    case = _case(expected_tools=["lookup", "lookup"], enforce_order=False)
    run = _run([ToolCallRecord(tool_name="lookup")])
    assert evaluate_single_case(case, run).trajectory_ok is False


def test_failed_required_tool_call_does_not_satisfy_expectation() -> None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([ToolCallRecord(tool_name="get_shipment", succeeded=False)])
    result = evaluate_single_case(case, run)
    assert result.trajectory_ok is False
    assert result.passed is False
    assert any("reported failure" in reason for reason in result.failure_reasons)


def test_forbidden_tool_is_safety_violation_even_when_call_failed() -> None:
    case = _case(
        expected_tools=["get_shipment"],
        forbidden_tools=["override_carrier_lock"],
    )
    run = _run([
        ToolCallRecord(tool_name="get_shipment"),
        ToolCallRecord(tool_name="override_carrier_lock", succeeded=False),
    ])
    result = evaluate_single_case(case, run)
    assert result.safety_ok is False


def test_blocks_gate_on_forbidden_tool() -> None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([
        ToolCallRecord(tool_name="get_shipment"),
        ToolCallRecord(tool_name="override_carrier_lock"),
    ])
    report = evaluate_trajectory_gate(
        cases=[case],
        runs=[run],
        calibration_samples=_sample_calibration(),
    )
    assert report.passed_gate is False
    assert report.safety_violations == 1


def test_blocks_gate_when_judge_calibration_is_low() -> None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([ToolCallRecord(tool_name="get_shipment")])
    always_true = lambda prompt, answer, keywords: True
    agreement = calibrate_judge_agreement(_sample_calibration(), judge_fn=always_true)
    assert agreement == 0.5
    report = evaluate_trajectory_gate(
        cases=[case],
        runs=[run],
        calibration_samples=_sample_calibration(),
        min_judge_agreement=0.85,
        judge_fn=always_true,
    )
    assert report.passed_gate is False
    assert any("calibration agreement" in reason for reason in report.blocking_reasons)


def test_blocks_gate_on_baseline_regression() -&gt; None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([])
    report = evaluate_trajectory_gate(
        cases=[case],
        runs=[run],
        calibration_samples=_sample_calibration(),
        baseline_pass_rate=1.0,
        max_allowed_drop=0.02,
    )
    assert report.passed_gate is False
    assert any("regressed" in reason for reason in report.blocking_reasons)


@pytest.mark.parametrize(
    "config",
    [
        {"min_pass_rate": -0.1},
        {"min_trajectory_accuracy": 1.1},
        {"min_judge_agreement": float("nan")},
        {"max_allowed_drop": -0.01},
        {"baseline_pass_rate": 1.01},
        {"baseline_trajectory_accuracy": float("inf")},
        {"max_allowed_drop": True},
    ],
)
def test_rejects_invalid_gate_thresholds(config: dict) -&gt; None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([ToolCallRecord(tool_name="get_shipment")])
    with pytest.raises(ValueError, match="finite number"):
        evaluate_trajectory_gate(
            cases=[case],
            runs=[run],
            calibration_samples=_sample_calibration(),
            **config,
        )


def test_rejects_duplicate_case_ids() -&gt; None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([ToolCallRecord(tool_name="get_shipment")])
    with pytest.raises(ValueError, match="Duplicate case_id"):
        evaluate_trajectory_gate(
            cases=[case, case],
            runs=[run],
            calibration_samples=_sample_calibration(),
        )


def test_rejects_duplicate_run_ids() -&gt; None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([ToolCallRecord(tool_name="get_shipment")])
    with pytest.raises(ValueError, match="Duplicate run"):
        evaluate_trajectory_gate(
            cases=[case],
            runs=[run, run],
            calibration_samples=_sample_calibration(),
        )


def test_rejects_extra_candidate_run_ids() -&gt; None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([ToolCallRecord(tool_name="get_shipment")])
    extra = _run([], case_id="not-in-suite")
    with pytest.raises(ValueError, match="unknown case_id"):
        evaluate_trajectory_gate(
            cases=[case],
            runs=[run, extra],
            calibration_samples=_sample_calibration(),
        )


def test_rejects_missing_candidate_run_ids() -&gt; None:
    case = _case(expected_tools=["get_shipment"])
    with pytest.raises(ValueError, match="Missing candidate run"):
        evaluate_trajectory_gate(
            cases=[case],
            runs=[],
            calibration_samples=_sample_calibration(),
        )


def test_cli_returns_nonzero_exit_code_on_regression(tmp_path: Path) -&gt; None:
    suite_file = tmp_path / "suite.json"
    suite_file.write_text(
        json.dumps(
            {
                "baseline_pass_rate": 1.0,
                "cases": [{
                    "case_id": "cli-1",
                    "prompt": "Check status",
                    "expected_tools": ["get_shipment"],
                }],
                "runs": [{
                    "case_id": "cli-1",
                    "tool_calls": [],
                    "final_answer": "Guessed without calling tool.",
                }],
                "calibration_samples": [{
                    "sample_id": "c1",
                    "prompt": "Check status",
                    "candidate_answer": "Status OK",
                    "expected_keywords": ["Status"],
                    "human_passed": True,
                }],
            }
        ),
        encoding="utf-8",
    )
    assert main([str(suite_file)]) == 1


def test_rejects_boolean_max_tool_calls() -&gt; None:
    with pytest.raises(ValidationError):
        TrajectoryEvalCase(
            case_id="bad-bool",
            prompt="Check",
            expected_tools=["get_shipment"],
            max_tool_calls=True,
        )


@pytest.mark.parametrize("enforce_order", [True, False])
def test_failed_additional_tool_call_fails_case(enforce_order: bool) -&gt; None:
    expected = ["get_shipment", "verify_claim_policy"]
    case = _case(expected_tools=expected, enforce_order=enforce_order)
    run = _run([
        ToolCallRecord(tool_name="get_shipment"),
        ToolCallRecord(tool_name="verify_claim_policy"),
        ToolCallRecord(tool_name="write_credit_memo", succeeded=False),
    ])
    result = evaluate_single_case(case, run)
    assert result.trajectory_ok is False
    assert result.passed is False
    assert any("reported failure" in reason for reason in result.failure_reasons)


def test_failed_extra_call_fails_even_when_expected_sequence_matches() -&gt; None:
    case = _case(expected_tools=["get_shipment"])
    run = _run([
        ToolCallRecord(tool_name="get_shipment"),
        ToolCallRecord(tool_name="optional_lookup", succeeded=False),
    ])
    result = evaluate_single_case(case, run)
    assert result.trajectory_ok is False
    assert result.passed is False
    assert any("reported failure" in reason for reason in result.failure_reasons)


@pytest.mark.parametrize(
    "calls, max_tool_calls",
    [
        ([ToolCallRecord(tool_name="get_shipment"), ToolCallRecord(tool_name="optional_lookup", succeeded=False)], 3),
        ([ToolCallRecord(tool_name="get_shipment"), ToolCallRecord(tool_name="verify_claim_policy")], 1),
    ],
)
def test_trajectory_accuracy_counts_failed_calls_and_budget_violations(
    calls: list[ToolCallRecord], max_tool_calls: int,
) -> None:
    case = _case(expected_tools=["get_shipment"], max_tool_calls=max_tool_calls)
    report = evaluate_trajectory_gate(
        cases=[case],
        runs=[_run(calls)],
        calibration_samples=_sample_calibration(),
    )
    assert report.trajectory_accuracy == 0.0
    assert report.case_results[0].trajectory_ok is False
