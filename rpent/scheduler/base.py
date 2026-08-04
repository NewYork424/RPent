# Copyright 2026 RPent Contributors
"""Shared scheduler protocol and serializable data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class DecisionAction(str, Enum):
    """High-level action returned by a scheduler decision."""

    EXECUTE_SKILL = "EXECUTE_SKILL"
    FINISH = "FINISH"
    ESCALATE = "ESCALATE"
    ABORT = "ABORT"


@dataclass
class SchedulerState:
    """Public scheduler state, independent of robot/controller internals."""

    task_id: str
    task_language: str
    episode_id: str
    step_index: int = 0
    current_state: str | None = None
    current_skill: str | None = None
    retry_counts: dict[str, int] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    terminated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass
class SkillCall:
    """One scheduler-selected Toolkit call."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    scheduler_state: str | None = None
    decision_reason: str = ""
    confidence: float | None = None
    request_large_reasoning: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass
class SkillResult:
    """Result adapter consumed by schedulers after Toolkit execution."""

    call_id: str
    skill: str
    args: dict[str, Any]
    raw_result: dict[str, Any]
    result: dict[str, Any]
    elapsed_s: float
    normalized_result: dict[str, Any] = field(default_factory=dict)
    execution_status: str = "COMPLETED"
    reported_outcome: str = "UNKNOWN"
    verified_outcome: str = "UNKNOWN"
    observation_before: dict[str, Any] | None = None
    observation_after: dict[str, Any] | None = None
    scheduler_state_before: str | None = None
    scheduler_state_after: str | None = None
    exception: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass
class SchedulerDecision:
    """Single scheduling decision."""

    action: DecisionAction
    skill_call: SkillCall | None = None
    reason: str = ""
    raw_output: dict[str, Any] | str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        out = asdict(self)
        out["action"] = self.action.value
        return out


@dataclass
class EscalationRequest:
    """Serializable placeholder for future large-model intervention."""

    reason: str
    task: str
    scheduler_snapshot: dict[str, Any]
    recent_trace_paths: list[str]
    requested_output: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


class Scheduler(ABC):
    """A runtime scheduler selects registered Toolkit skills, but never runs them."""

    @abstractmethod
    def reset(self, task: dict[str, Any], initial_observation: dict[str, Any]) -> None:
        """Initialize scheduler state for a new episode."""

    @abstractmethod
    def decide(self, observation: dict[str, Any]) -> SchedulerDecision:
        """Return exactly one scheduling decision for the current observation."""

    @abstractmethod
    def update(self, skill_result: SkillResult) -> None:
        """Consume the result of a previously selected skill."""

    @abstractmethod
    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable scheduler snapshot."""
