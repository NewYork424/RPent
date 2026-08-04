# Copyright 2026 RPent Contributors
"""Finite-state-machine runtime scheduler."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rpent.scheduler.base import (
    DecisionAction,
    Scheduler,
    SchedulerDecision,
    SchedulerState,
    SkillCall,
    SkillResult,
)


class FSMConfigError(ValueError):
    """Raised when an FSM artifact is malformed."""


def load_fsm_config(path: str | Path) -> dict[str, Any]:
    """Load an FSM artifact from JSON or YAML."""
    p = Path(path)
    text = p.read_text()
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    elif p.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise FSMConfigError(
                "YAML FSM files require PyYAML; use .json or install PyYAML"
            ) from exc
        data = yaml.safe_load(text)
    else:
        raise FSMConfigError(f"unsupported FSM suffix: {p.suffix!r}")
    if not isinstance(data, dict):
        raise FSMConfigError("FSM root must be an object")
    return data


class FSMScheduler(Scheduler):
    """Deterministic scheduler driven by a JSON/YAML state machine."""

    scheduler_type = "fsm"

    def __init__(
        self,
        config: dict[str, Any],
        *,
        available_tools: set[str] | None = None,
    ) -> None:
        self.config = config
        self.available_tools = available_tools or set()
        self.version = str(config.get("version", "unknown"))
        self.name = str(config.get("name", "fsm"))
        self.global_config = config.get("global") or {}
        self.start_state = str(config.get("start_state") or "")
        self.max_retries_per_state = int(
            self.global_config.get("max_retries_per_state", 0)
        )
        self.states = self._parse_states(config.get("states"))
        self._validate()
        self.state: SchedulerState | None = None
        self.state_visit_counts: dict[str, int] = {}
        self.transition_counts: dict[str, int] = {}
        self._last_executed_state: str | None = None
        self._last_decision_reason = ""

    def set_available_tools(self, available_tools: set[str]) -> None:
        """Install the Toolkit whitelist and re-validate skill references."""
        self.available_tools = set(available_tools)
        self._validate()

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        available_tools: set[str] | None = None,
    ) -> "FSMScheduler":
        """Create a scheduler from a JSON/YAML FSM artifact."""
        return cls(load_fsm_config(path), available_tools=available_tools)

    def reset(self, task: dict[str, Any], initial_observation: dict[str, Any]) -> None:
        """Initialize FSM execution at ``start_state``."""
        task_language = (
            str(task.get("task_language") or initial_observation.get("task_language") or "")
        )
        self.state = SchedulerState(
            task_id=str(task.get("task_id") or task.get("recipe_tag") or self.name),
            task_language=task_language,
            episode_id=str(task.get("episode_id") or task.get("output_dir") or self.name),
            current_state=self.start_state,
            retry_counts={},
        )
        self.state_visit_counts = {}
        self.transition_counts = {}
        self._last_executed_state = None
        self._last_decision_reason = "start"

    def decide(self, observation: dict[str, Any]) -> SchedulerDecision:
        """Return the next FSM action."""
        state = self._require_state()
        for _ in range(len(self.states) + 1):
            node = self._state_node(state.current_state)
            self._visit(state.current_state)
            action = str(node.get("action", "EXECUTE_SKILL")).upper()
            if action == "RETRY":
                state.current_state = self._resolve_retry(state.current_state, node)
                continue
            if action in {"FINISH", "ESCALATE", "ABORT"}:
                state.terminated = action in {"FINISH", "ABORT"}
                return SchedulerDecision(
                    action=DecisionAction(action),
                    reason=f"FSM state {state.current_state}: {action}",
                    raw_output={"fsm_state": state.current_state, "node": node},
                )
            if action not in {"EXECUTE_SKILL", "SKILL"}:
                raise FSMConfigError(
                    f"state {state.current_state!r} has unsupported action {action!r}"
                )
            skill = node.get("skill")
            if not isinstance(skill, dict):
                raise FSMConfigError(f"state {state.current_state!r} missing skill object")
            name = str(skill.get("name") or "")
            args = dict(skill.get("args") or {})
            if self.available_tools and name not in self.available_tools:
                raise FSMConfigError(
                    f"state {state.current_state!r} references unknown skill {name!r}"
                )
            state.current_skill = name
            self._last_executed_state = state.current_state
            reason = str(node.get("reason") or f"FSM executes {name}")
            self._last_decision_reason = reason
            return SchedulerDecision(
                action=DecisionAction.EXECUTE_SKILL,
                skill_call=SkillCall(
                    name=name,
                    args=args,
                    scheduler_state=state.current_state,
                    decision_reason=reason,
                ),
                reason=reason,
                raw_output={"fsm_state": state.current_state},
            )
        raise FSMConfigError("FSM retry/action resolution appears cyclic")

    def update(self, skill_result: SkillResult) -> None:
        """Advance the FSM using the public result fields."""
        state = self._require_state()
        fsm_state = self._last_executed_state or state.current_state
        node = self._state_node(fsm_state)
        outcome = classify_skill_result(skill_result)
        transitions = node.get("transitions") or {}
        if not isinstance(transitions, dict):
            raise FSMConfigError(f"state {fsm_state!r} transitions must be an object")
        next_state = transitions.get(outcome) or transitions.get("failure")
        if next_state is None:
            raise FSMConfigError(
                f"state {fsm_state!r} has no transition for outcome {outcome!r}"
            )
        key = f"{fsm_state}:{outcome}->{next_state}"
        self.transition_counts[key] = self.transition_counts.get(key, 0) + 1
        state.current_state = str(next_state)
        state.current_skill = None
        state.step_index += 1
        state.terminated = bool(skill_result.result.get("libero_terminated"))
        state.history.append(
            {
                "call_id": skill_result.call_id,
                "skill": skill_result.skill,
                "outcome": outcome,
                "next_state": next_state,
                "exception": skill_result.exception,
            }
        )

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable FSM snapshot."""
        state = self.state.to_dict() if self.state is not None else None
        return {
            "scheduler_type": self.scheduler_type,
            "version": self.version,
            "name": self.name,
            "start_state": self.start_state,
            "state": state,
            "state_visit_counts": dict(self.state_visit_counts),
            "transition_counts": dict(self.transition_counts),
            "retry_counts": {} if self.state is None else dict(self.state.retry_counts),
        }

    def _parse_states(self, raw: Any) -> dict[str, dict[str, Any]]:
        if isinstance(raw, dict):
            states = raw
        elif isinstance(raw, list):
            states = {}
            for item in raw:
                if not isinstance(item, dict) or "name" not in item:
                    raise FSMConfigError("each FSM state list item must have name")
                states[str(item["name"])] = {k: v for k, v in item.items() if k != "name"}
        else:
            raise FSMConfigError("FSM states must be an object or list")
        return {str(k): dict(v) for k, v in states.items()}

    def _validate(self) -> None:
        if int(self.config.get("version", 0)) < 1:
            raise FSMConfigError("FSM version must be >= 1")
        if not self.start_state:
            raise FSMConfigError("FSM missing start_state")
        if self.start_state not in self.states:
            raise FSMConfigError(f"start_state {self.start_state!r} not in states")
        for name, node in self.states.items():
            action = str(node.get("action", "EXECUTE_SKILL")).upper()
            if action in {"FINISH", "ESCALATE", "ABORT"}:
                continue
            if action == "RETRY":
                target = node.get("target_state")
                exhausted = node.get("exhausted")
                if target not in self.states:
                    raise FSMConfigError(f"retry state {name!r} has bad target_state")
                if exhausted not in self.states:
                    raise FSMConfigError(f"retry state {name!r} has bad exhausted state")
                continue
            skill = node.get("skill")
            if not isinstance(skill, dict) or not skill.get("name"):
                raise FSMConfigError(f"state {name!r} missing skill.name")
            skill_name = str(skill["name"])
            if self.available_tools and skill_name not in self.available_tools:
                raise FSMConfigError(f"state {name!r} references unknown skill {skill_name!r}")
            transitions = node.get("transitions")
            if not isinstance(transitions, dict) or not transitions:
                raise FSMConfigError(f"state {name!r} missing transitions")
            for outcome, target in transitions.items():
                if target not in self.states:
                    raise FSMConfigError(
                        f"state {name!r} transition {outcome!r} targets unknown {target!r}"
                    )

    def _require_state(self) -> SchedulerState:
        if self.state is None:
            raise RuntimeError("scheduler.reset must be called before decide/update")
        return self.state

    def _state_node(self, name: str | None) -> dict[str, Any]:
        if name not in self.states:
            raise FSMConfigError(f"unknown current state {name!r}")
        return self.states[name]

    def _visit(self, name: str | None) -> None:
        if name is None:
            return
        self.state_visit_counts[name] = self.state_visit_counts.get(name, 0) + 1

    def _resolve_retry(self, state_name: str | None, node: dict[str, Any]) -> str:
        state = self._require_state()
        target = str(node["target_state"])
        exhausted = str(node["exhausted"])
        max_retries = int(node.get("max_retries", self.max_retries_per_state))
        current = state.retry_counts.get(target, 0)
        if current >= max_retries:
            return exhausted
        state.retry_counts[target] = current + 1
        return target


def classify_skill_result(skill_result: SkillResult) -> str:
    """Classify a Toolkit result using only public result fields."""
    if skill_result.normalized_result:
        outcome = skill_result.normalized_result.get("outcome")
        if isinstance(outcome, str) and outcome:
            return outcome
    if skill_result.exception:
        return "error"
    result = skill_result.result or {}
    if result.get("error"):
        return "error"
    if result.get("timeout"):
        return "timeout"
    if result.get("libero_terminated"):
        return "episode_done"
    if "success" in result:
        return "success" if bool(result.get("success")) else "failure"
    return "unknown"
