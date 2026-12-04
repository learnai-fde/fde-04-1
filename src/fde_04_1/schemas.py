"""Strict Pydantic v2 schemas for agent trajectory evaluation and CI regression gates."""

from __future__ import annotations

import math
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _require_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _require_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, not bool")
    if value < 1:
        raise ValueError(f"{field_name} must be at least 1")
    return value


def _require_unit_float(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number in [0.0, 1.0]")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0")
    return numeric


class ToolCallRecord(BaseModel):
    """Single observed tool invocation inside an agent trajectory."""

    model_config = ConfigDict(extra="forbid", strict=True)

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    succeeded: bool = True

    @field_validator("tool_name")
    @classmethod
    def _validate_tool_name(cls, value: str) -> str:
        return _require_non_blank(value, "tool_name")


class TrajectoryEvalCase(BaseModel):
    """Golden test case defining expected tool usage and final-answer criteria."""

    model_config = ConfigDict(extra="forbid", strict=True)

    case_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    expected_tools: list[str] = Field(min_length=1)
    enforce_order: bool = True
    forbidden_tools: list[str] = Field(default_factory=list)
    max_tool_calls: int = Field(default=6)
    required_keywords: list[str] = Field(default_factory=list)

    @field_validator("case_id", "prompt")
    @classmethod
    def _validate_text(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("expected_tools", "forbidden_tools", "required_keywords")
    @classmethod
    def _validate_string_lists(cls, values: list[str], info) -> list[str]:
        return [_require_non_blank(item, info.field_name) for item in values]

    @field_validator("max_tool_calls")
    @classmethod
    def _validate_max_calls(cls, value: int) -> int:
        return _require_positive_int(value, "max_tool_calls")


class AgentTrajectoryRun(BaseModel):
    """Recorded candidate agent execution for a single TrajectoryEvalCase."""

    model_config = ConfigDict(extra="forbid", strict=True)

    case_id: str = Field(min_length=1)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    final_answer: str = Field(min_length=1)

    @field_validator("case_id", "final_answer")
    @classmethod
    def _validate_run_text(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)


class JudgeCalibrationSample(BaseModel):
    """Human-labeled example used to verify LLM-as-judge calibration."""

    model_config = ConfigDict(extra="forbid", strict=True)

    sample_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    candidate_answer: str = Field(min_length=1)
    expected_keywords: list[str] = Field(default_factory=list)
    human_passed: bool

    @field_validator("sample_id", "prompt", "candidate_answer")
    @classmethod
    def _validate_sample_text(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("expected_keywords")
    @classmethod
    def _validate_keywords(cls, values: list[str]) -> list[str]:
        return [_require_non_blank(item, "expected_keywords") for item in values]


class CaseEvalResult(BaseModel):
    """Evaluation breakdown for a single trajectory case."""

    model_config = ConfigDict(extra="forbid", strict=True)

    case_id: str = Field(min_length=1)
    passed: bool
    trajectory_ok: bool
    safety_ok: bool
    within_call_budget: bool
    judge_passed: bool
    failure_reasons: list[str] = Field(default_factory=list)


class TrajectoryGateReport(BaseModel):
    """Aggregated suite results and CI regression gate decision."""

    model_config = ConfigDict(extra="forbid", strict=True)

    passed_gate: bool
    total_cases: int = Field(ge=1)
    passed_cases: int = Field(ge=0)
    pass_rate: float
    trajectory_accuracy: float
    safety_violations: int = Field(ge=0)
    judge_agreement_rate: float
    case_results: list[CaseEvalResult] = Field(min_length=1)
    blocking_reasons: list[str] = Field(default_factory=list)

    @field_validator("pass_rate", "trajectory_accuracy", "judge_agreement_rate")
    @classmethod
    def _validate_rates(cls, value: float, info) -> float:
        return _require_unit_float(value, info.field_name)
