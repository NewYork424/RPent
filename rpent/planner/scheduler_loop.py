# Copyright 2026 RPent Contributors
"""Planner backend that delegates runtime decisions to a Scheduler."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from rpent.planner.base import PlannerResult
from rpent.scheduler.base import (
    DecisionAction,
    EscalationRequest,
    Scheduler,
    SchedulerDecision,
    SkillCall,
    SkillResult,
)
from rpent.scheduler.trace import SchedulerTraceWriter, observation_refs
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("scheduler_loop")


class SchedulerPlanner:
    """Run a task by executing scheduler-selected Toolkit skills."""

    def __init__(
        self,
        *,
        scheduler: Scheduler,
        output_dir: str | Path,
        trace_path: str | Path | None = None,
        max_scheduler_steps: int = 50,
        escalation_policy: str = "abort",
    ) -> None:
        self.scheduler = scheduler
        self.output_dir = Path(output_dir)
        self.trace_path = Path(trace_path) if trace_path else self.output_dir / "scheduler_trace.jsonl"
        self.max_scheduler_steps = int(max_scheduler_steps)
        self.escalation_policy = escalation_policy

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue=None,
    ) -> PlannerResult:
        """Run the scheduler loop until finish, abort, escalation, or step cap."""
        del system_prompt, input_queue
        episode_id = self.output_dir.name
        trace = SchedulerTraceWriter(
            self.trace_path,
            scheduler_type=str(self.scheduler.snapshot().get("scheduler_type", "scheduler")),
            scheduler_version=str(self.scheduler.snapshot().get("version", "unknown")),
            episode_id=episode_id,
        )
        available_tools = {str(spec["name"]) for spec in toolkit.get_tools_spec()}
        if hasattr(self.scheduler, "set_available_tools"):
            self.scheduler.set_available_tools(available_tools)

        stats = {
            "backend": "scheduler",
            "scheduler_steps": 0,
            "tool_calls": 0,
            "scheduler_decision_latency_s": [],
            "skill_execution_latency_s": [],
            "escalation_requests": 0,
            "invalid_decisions": 0,
        }
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
        latest_observation = self._view_state(toolkit)
        task = {
            "task_id": episode_id,
            "episode_id": episode_id,
            "output_dir": str(self.output_dir),
            "task_language": latest_observation.get("task_language", user_message),
        }
        self.scheduler.reset(task, latest_observation)
        finish_result: dict[str, Any] | None = None
        error: str | None = None

        for scheduler_step in range(self.max_scheduler_steps):
            stats["scheduler_steps"] = scheduler_step + 1
            state_before = self.scheduler.snapshot()
            t_decide = time.time()
            try:
                decision = self.scheduler.decide(latest_observation)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                stats["invalid_decisions"] += 1
                trace.write(
                    {
                        "scheduler_step": scheduler_step,
                        "state_before": state_before,
                        "decision": {"action": "ABORT", "reason": error},
                        "exception": error,
                        "libero_terminated": latest_observation.get("libero_terminated"),
                    }
                )
                finish_result = {"_finish": True, "status": "failure", "summary": error}
                break
            scheduler_s = round(time.time() - t_decide, 4)
            stats["scheduler_decision_latency_s"].append(scheduler_s)

            if decision.action == DecisionAction.EXECUTE_SKILL:
                if decision.skill_call is None:
                    error = "EXECUTE_SKILL decision missing skill_call"
                    stats["invalid_decisions"] += 1
                    finish_result = {"_finish": True, "status": "failure", "summary": error}
                    break
                skill_result, latest_observation, skill_s = self._execute_skill(
                    toolkit,
                    decision.skill_call,
                    latest_observation,
                    state_before,
                )
                stats["tool_calls"] += 1
                stats["skill_execution_latency_s"].append(skill_s)
                try:
                    self.scheduler.update(skill_result)
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
                    stats["invalid_decisions"] += 1
                    skill_result.exception = skill_result.exception or error
                    latest_observation = self._view_state(toolkit)
                    state_after = self.scheduler.snapshot()
                    skill_result.scheduler_state_after = (state_after.get("state") or {}).get("current_state")
                    trace.write(
                        self._trace_event(
                            scheduler_step=scheduler_step,
                            state_before=state_before,
                            decision=decision,
                            skill_result=skill_result,
                            state_after=state_after,
                            scheduler_s=scheduler_s,
                            skill_s=skill_s,
                            observation_after=latest_observation,
                            exception=error,
                        )
                    )
                    finish_result = {"_finish": True, "status": "failure", "summary": error}
                    break
                state_after = self.scheduler.snapshot()
                skill_result.scheduler_state_after = (state_after.get("state") or {}).get("current_state")
                trace.write(
                    self._trace_event(
                        scheduler_step=scheduler_step,
                        state_before=state_before,
                        decision=decision,
                        skill_result=skill_result,
                        state_after=state_after,
                        scheduler_s=scheduler_s,
                        skill_s=skill_s,
                        observation_after=latest_observation,
                    )
                )
                if latest_observation.get("libero_terminated"):
                    logger.info("libero_terminated observed after scheduler step %d", scheduler_step)
                continue

            if decision.action == DecisionAction.FINISH:
                latest_observation = self._view_state(toolkit)
                status = "success" if latest_observation.get("libero_terminated") else "failure"
                finish_result = {
                    "_finish": True,
                    "status": status,
                    "summary": decision.reason or "scheduler finished",
                    "libero_terminated": latest_observation.get("libero_terminated"),
                }
                trace.write(
                    {
                        "scheduler_step": scheduler_step,
                        "observation_refs": {"after": observation_refs(latest_observation)},
                        "state_before": state_before,
                        "decision": decision.to_dict(),
                        "state_after": self.scheduler.snapshot(),
                        "latency": {"scheduler_s": scheduler_s, "skill_s": 0.0},
                        "libero_terminated": latest_observation.get("libero_terminated"),
                    }
                )
                break

            if decision.action == DecisionAction.ESCALATE:
                stats["escalation_requests"] += 1
                request_path = self._write_escalation_request(decision, latest_observation)
                trace.write(
                    {
                        "scheduler_step": scheduler_step,
                        "observation_refs": {"after": observation_refs(latest_observation)},
                        "state_before": state_before,
                        "decision": decision.to_dict(),
                        "state_after": self.scheduler.snapshot(),
                        "latency": {"scheduler_s": scheduler_s, "skill_s": 0.0},
                        "libero_terminated": latest_observation.get("libero_terminated"),
                        "escalation": True,
                        "escalation_request_path": str(request_path),
                    }
                )
                finish_result = {
                    "_finish": True,
                    "status": "stuck",
                    "summary": decision.reason or "scheduler requested escalation",
                    "escalation_request_path": str(request_path),
                }
                if self.escalation_policy != "abort":
                    error = "scheduler fallback policy is not implemented in phase 1"
                break

            if decision.action == DecisionAction.ABORT:
                finish_result = {
                    "_finish": True,
                    "status": "failure",
                    "summary": decision.reason or "scheduler aborted",
                }
                trace.write(
                    {
                        "scheduler_step": scheduler_step,
                        "state_before": state_before,
                        "decision": decision.to_dict(),
                        "state_after": self.scheduler.snapshot(),
                        "latency": {"scheduler_s": scheduler_s, "skill_s": 0.0},
                        "libero_terminated": latest_observation.get("libero_terminated"),
                    }
                )
                break
        else:
            error = f"scheduler reached max_scheduler_steps={self.max_scheduler_steps}"
            finish_result = {"_finish": True, "status": "failure", "summary": error}

        stats["scheduler_decision_latency_p50_s"] = _median(
            stats["scheduler_decision_latency_s"]
        )
        stats["skill_execution_latency_p50_s"] = _median(
            stats["skill_execution_latency_s"]
        )
        stats["scheduler_trace_path"] = str(self.trace_path)
        messages.append({"role": "scheduler", "content": self.scheduler.snapshot()})
        return PlannerResult(
            finish_result=finish_result,
            messages=messages,
            stats=stats,
            error=error,
        )

    def _execute_skill(
        self,
        toolkit: Toolkit,
        call: SkillCall,
        observation_before: dict[str, Any],
        state_before: dict[str, Any],
    ) -> tuple[SkillResult, dict[str, Any], float]:
        call_id = uuid.uuid4().hex
        t0 = time.time()
        exception = None
        try:
            tool_result = toolkit.execute_tool(call.name, call.args)
            result = tool_result.result if isinstance(tool_result.result, dict) else {"value": tool_result.result}
        except Exception as exc:  # noqa: BLE001
            exception = f"{type(exc).__name__}: {exc}"
            result = {"error": exception}
        skill_s = round(time.time() - t0, 4)
        observation_after = result if call.name == "view_driver_state" else self._view_state(toolkit)
        normalized_result = normalize_skill_result(
            skill=call.name,
            raw_result=result,
            exception=exception,
        )
        skill_result = SkillResult(
            call_id=call_id,
            skill=call.name,
            args=call.args,
            raw_result=result,
            result=result,
            elapsed_s=skill_s,
            normalized_result=normalized_result,
            execution_status=str(normalized_result.get("execution_status", "COMPLETED")),
            reported_outcome=str(normalized_result.get("reported_outcome", "UNKNOWN")),
            verified_outcome=str(normalized_result.get("verified_outcome", "UNKNOWN")),
            observation_before=observation_before,
            observation_after=observation_after,
            scheduler_state_before=(state_before.get("state") or {}).get("current_state"),
            exception=exception,
        )
        return skill_result, observation_after, skill_s

    def _view_state(self, toolkit: Toolkit) -> dict[str, Any]:
        result = toolkit.execute_tool("view_driver_state", {})
        if isinstance(result.result, dict):
            return result.result
        return {"value": result.result}

    def _write_escalation_request(
        self,
        decision: SchedulerDecision,
        observation: dict[str, Any],
    ) -> Path:
        request = EscalationRequest(
            reason=decision.reason,
            task=str(observation.get("task_language") or ""),
            scheduler_snapshot=self.scheduler.snapshot(),
            recent_trace_paths=[str(self.trace_path)],
            requested_output="RUNTIME_DECISION",
        )
        path = self.output_dir / "escalation_request.json"
        path.write_text(json.dumps(request.to_dict(), indent=2, ensure_ascii=False))
        return path

    def _trace_event(
        self,
        *,
        scheduler_step: int,
        state_before: dict[str, Any],
        decision: SchedulerDecision,
        skill_result: SkillResult,
        state_after: dict[str, Any],
        scheduler_s: float,
        skill_s: float,
        observation_after: dict[str, Any],
        exception: str | None = None,
    ) -> dict[str, Any]:
        return {
            "scheduler_step": scheduler_step,
            "observation_refs": {
                "before": observation_refs(skill_result.observation_before),
                "after": observation_refs(observation_after),
            },
            "state_before": state_before,
            "decision": decision.to_dict(),
            "skill_call": None
            if decision.skill_call is None
            else decision.skill_call.to_dict(),
            "skill_result": skill_result.to_dict(),
            "state_after": state_after,
            "latency": {"scheduler_s": scheduler_s, "skill_s": skill_s},
            "libero_terminated": observation_after.get("libero_terminated"),
            "escalation": decision.action == DecisionAction.ESCALATE,
            "exception": exception,
        }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 4)



def normalize_skill_result(
    *,
    skill: str,
    raw_result: dict[str, Any],
    exception: str | None,
) -> dict[str, Any]:
    """Normalize public Toolkit result fields without inventing success."""
    top_level = raw_result or {}
    public_result = top_level
    public_result_source = "raw_result"
    log = top_level.get("log")
    if isinstance(log, dict) and isinstance(log.get("result"), dict):
        public_result = log["result"]
        public_result_source = "raw_result.log.result"

    field_types = {key: type(value).__name__ for key, value in public_result.items()}
    top_level_field_types = {key: type(value).__name__ for key, value in top_level.items()}
    reported_success = public_result.get("success") if "success" in public_result else None
    libero_terminated = (
        public_result.get("libero_terminated")
        if "libero_terminated" in public_result
        else top_level.get("libero_terminated")
        if "libero_terminated" in top_level
        else None
    )
    timeout = public_result.get("timeout") if "timeout" in public_result else None
    error = (
        public_result.get("error")
        if "error" in public_result
        else top_level.get("error")
        if "error" in top_level
        else None
    )
    missing_fields = [
        name
        for name in ("success", "libero_terminated", "timeout", "error")
        if name not in public_result
    ]

    if exception is not None or error:
        execution_status = "ERROR"
    elif timeout is True:
        execution_status = "TIMEOUT"
    else:
        execution_status = "COMPLETED"

    if reported_success is True:
        reported_outcome = "SUCCESS"
    elif reported_success is False:
        reported_outcome = "FAILURE"
    else:
        reported_outcome = "UNKNOWN"

    if libero_terminated is True:
        verified_outcome = "SUCCESS"
    elif execution_status in {"ERROR", "TIMEOUT"}:
        verified_outcome = "FAILURE"
    else:
        verified_outcome = "UNKNOWN"

    if execution_status == "ERROR":
        outcome = "error"
    elif execution_status == "TIMEOUT":
        outcome = "timeout"
    elif verified_outcome == "SUCCESS":
        outcome = "episode_done"
    elif reported_outcome == "SUCCESS":
        outcome = "success"
    elif reported_outcome == "FAILURE":
        outcome = "failure"
    else:
        outcome = "unknown"

    return {
        "skill": skill,
        "outcome": outcome,
        "execution_status": execution_status,
        "reported_outcome": reported_outcome,
        "verified_outcome": verified_outcome,
        "success": reported_success,
        "libero_terminated": libero_terminated,
        "timeout": timeout,
        "error": error,
        "exception": exception,
        "missing_fields": missing_fields,
        "public_result_source": public_result_source,
        "field_types": field_types,
        "top_level_field_types": top_level_field_types,
    }
