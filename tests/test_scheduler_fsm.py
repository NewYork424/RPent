# Copyright 2026 RPent Contributors
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rpent.planner.scheduler_loop import SchedulerPlanner, normalize_skill_result
from rpent.scheduler.base import SkillResult
from rpent.scheduler.fsm import FSMConfigError, FSMScheduler, classify_skill_result
from rpent.tools.toolkit import ToolResult


class FakeToolkit:
    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = list(script)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.latest = {
            "step": 0,
            "task_language": "Pick up the salad dressing and place it in the basket.",
            "libero_terminated": False,
            "state": {"robot0_eef_pos": [0, 0, 0], "object_names": ["salad_dressing"]},
            "image_cam_hi_path": "/tmp/fake_main_00.png",
            "image_wrist_hi_path": "/tmp/fake_wrist_00.png",
        }

    def get_tools_spec(self) -> list[dict[str, Any]]:
        return [
            {"name": "view_driver_state", "input_schema": {"type": "object"}},
            {"name": "pi0_pick", "input_schema": {"type": "object"}},
            {"name": "release", "input_schema": {"type": "object"}},
        ]

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        self.calls.append((name, input_dict))
        if name == "view_driver_state":
            return ToolResult(name=name, result=dict(self.latest))
        if not self.script:
            return ToolResult(name=name, result={"error": "script exhausted"})
        result = dict(self.script.pop(0))
        self.latest["step"] = int(self.latest["step"]) + 1
        self.latest["libero_terminated"] = bool(result.get("libero_terminated"))
        self.latest["log"] = {
            "command": {"action": name, **input_dict},
            "result": result,
            "elapsed_s": 0.01,
        }
        return ToolResult(name=name, result=result)


def fsm_config() -> dict[str, Any]:
    return {
        "version": 1,
        "name": "fake_pick_place",
        "start_state": "pick",
        "global": {"max_retries_per_state": 1},
        "states": {
            "pick": {
                "skill": {"name": "pi0_pick", "args": {"prompt": "pick up salad"}},
                "transitions": {"success": "place", "failure": "retry_pick"},
            },
            "retry_pick": {
                "action": "RETRY",
                "target_state": "pick",
                "max_retries": 1,
                "exhausted": "escalate",
            },
            "place": {
                "skill": {"name": "release", "args": {}},
                "transitions": {"episode_done": "done", "success": "done", "failure": "escalate"},
            },
            "escalate": {"action": "ESCALATE"},
            "done": {"action": "FINISH"},
        },
    }


def test_fsm_rejects_unknown_skill() -> None:
    cfg = fsm_config()
    cfg["states"]["pick"]["skill"]["name"] = "teleport_object"
    with pytest.raises(FSMConfigError):
        FSMScheduler(cfg, available_tools={"view_driver_state", "pi0_pick"})


def test_fsm_missing_transition_raises() -> None:
    cfg = fsm_config()
    del cfg["states"]["pick"]["transitions"]["failure"]
    scheduler = FSMScheduler(cfg, available_tools={"view_driver_state", "pi0_pick", "release"})
    scheduler.reset({}, {"task_language": "task"})
    decision = scheduler.decide({})
    result = SkillResult(
        call_id="1",
        skill=decision.skill_call.name,
        args=decision.skill_call.args,
        raw_result={"success": False},
        result={"success": False},
        elapsed_s=0.0,
    )
    with pytest.raises(FSMConfigError):
        scheduler.update(result)


def test_classify_skill_result_public_fields() -> None:
    assert classify_skill_result(
        SkillResult("1", "x", {}, {"libero_terminated": True}, {"libero_terminated": True}, 0.0)
    ) == "episode_done"
    assert classify_skill_result(
        SkillResult("1", "x", {}, {"success": False}, {"success": False}, 0.0)
    ) == "failure"
    assert classify_skill_result(
        SkillResult("1", "x", {}, {"error": "bad"}, {"error": "bad"}, 0.0)
    ) == "error"
    assert classify_skill_result(
        SkillResult("1", "view_driver_state", {}, {"step": 0}, {"step": 0}, 0.0)
    ) == "unknown"


def test_normalize_skill_result_reads_nested_primitive_result() -> None:
    normalized = normalize_skill_result(
        skill="pi0_pick",
        raw_result={
            "step": 1,
            "libero_terminated": False,
            "log": {
                "result": {
                    "name": "pick",
                    "success": False,
                    "libero_terminated": False,
                }
            },
        },
        exception=None,
    )
    assert normalized["public_result_source"] == "raw_result.log.result"
    assert normalized["success"] is False
    assert normalized["libero_terminated"] is False
    assert normalized["outcome"] == "failure"
    assert normalized["execution_status"] == "COMPLETED"
    assert normalized["reported_outcome"] == "FAILURE"
    assert normalized["verified_outcome"] == "UNKNOWN"


def test_scheduler_planner_fake_toolkit_retry_and_finish(tmp_path: Path) -> None:
    scheduler = FSMScheduler(fsm_config())
    toolkit = FakeToolkit(
        [
            {"success": False, "libero_terminated": False},
            {"success": True, "libero_terminated": False},
            {"success": True, "libero_terminated": True},
        ]
    )
    planner = SchedulerPlanner(
        scheduler=scheduler,
        output_dir=tmp_path,
        trace_path=tmp_path / "scheduler_trace.jsonl",
        max_scheduler_steps=8,
    )
    result = planner.solve(
        system_prompt="",
        user_message="fake task",
        toolkit=toolkit,  # type: ignore[arg-type]
        max_turns=20,
    )
    assert result.finish_result is not None
    assert result.finish_result["status"] == "success"
    assert result.finish_result["libero_terminated"] is True
    primitive_calls = [name for name, _ in toolkit.calls if name != "view_driver_state"]
    assert primitive_calls == ["pi0_pick", "pi0_pick", "release"]
    lines = (tmp_path / "scheduler_trace.jsonl").read_text().splitlines()
    assert len(lines) >= 4
    records = [json.loads(line) for line in lines]
    first_skill_result = next(record["skill_result"] for record in records if record.get("skill_result"))
    assert first_skill_result["execution_status"] == "COMPLETED"
    assert first_skill_result["reported_outcome"] == "FAILURE"
    assert first_skill_result["verified_outcome"] == "UNKNOWN"
    assert records[-1]["decision"]["action"] == "FINISH"
