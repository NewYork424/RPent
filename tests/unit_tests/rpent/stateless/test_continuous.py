# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Concurrency contracts for the experimental continuous planner."""

import threading
from types import SimpleNamespace

import pytest

from rpent.stateless.continuous import (
    ContinuousPlan,
    parse,
    planner_view,
    queue_preface,
)

MOVE = "robo.move_delta([0, 0, 0.01])"
OTHER = "robo.move_delta([0, 0.01, 0])"
OPEN = "robo.open_gripper()"
CLOSE = "robo.close_gripper()"


class _Actions:
    finish_result = None
    last_cell_result = {"cell": 1}
    last_cell_calls = []

    def __init__(self):
        self.ready = threading.Event()
        self.resume = threading.Event()
        self.seen = []

    def execute_tool(self, name, args):
        self.seen.append(args["code"])
        self.ready.set()
        assert self.resume.wait(3)
        return SimpleNamespace(is_error=False, execution_uncertain=False)

    def cancel_active_and_wait(self):
        self.resume.set()


@pytest.fixture
def plan(tmp_path):
    p = ContinuousPlan(_Actions(), tmp_path, threading.Event(), 10, None)
    try:
        yield p
    finally:
        p.close()


def test_replace_only_suffix(plan):
    assert plan.submit(0, 1, MOVE + "\n" + OTHER) == "replace"
    assert plan.toolkit.ready.wait(2)
    view, history = plan.snapshot()
    assert not history and view["running"] == MOVE
    v = view["version"]
    assert plan.submit(0, 2, OTHER) == "stale"
    assert plan.submit(v, 3, "r = " + MOVE) == "keep"
    assert plan.submit(v, 4, OPEN) == "replace"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [MOVE, OPEN]
    assert [x["planner_turn"] for x in plan.history] == [1, 4]
    assert (plan.root / "plan.py").read_text().splitlines() == [MOVE, OPEN]


def test_clear_then_append(plan):
    plan.submit(0, 1, MOVE + "\n" + OTHER)
    assert plan.toolkit.ready.wait(2)
    before = plan.snapshot()
    for code in ("KEEP", "keep", "pass"):
        assert plan.submit(plan.version, 2, code) == "keep"
        assert plan.snapshot() == before
    assert plan.submit(plan.version, 3, "# CLEAR\npass") == "clear"
    assert plan.submit(plan.version, 4, "# APPEND\n" + CLOSE) == "append"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [MOVE, CLOSE]


def test_fault_freezes_tail(plan):
    plan.toolkit.last_cell_calls = [
        {"tool": "move_delta", "result": {"result": {"ok": False}}}
    ]
    plan.toolkit.execute_tool = lambda *_: SimpleNamespace(
        is_error=True, execution_uncertain=True
    )
    plan.submit(0, 1, MOVE + "\n" + OTHER)
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.error and len(plan.history) == 1
    assert plan.submit(plan.version, 2, OTHER) == "stale"


def test_replan_after_grounding_failure(plan):
    plan.toolkit.last_cell_calls = [
        {
            "tool": "move_pose",
            "result": {"error": "no valid depth", "motion_attempted": False},
        }
    ]
    plan.submit(0, 1, MOVE + "\n" + CLOSE)
    plan.toolkit.resume.set()
    assert plan.toolkit.ready.wait(2)
    with plan.cv:
        assert plan.cv.wait_for(lambda: bool(plan.history), timeout=2)
    assert not plan.error and not plan.pending
    plan.toolkit.last_cell_calls = []
    assert plan.submit(plan.version, 2, OTHER) == "replace"
    plan.complete_budget()
    assert plan.toolkit.seen == [MOVE, OTHER]


def test_gripper_and_compound_statement(plan):
    code = "r = " + CLOSE + "\nif r.get('result', {}).get('ok'):\n    " + MOVE
    assert plan.submit(0, 1, code) == "replace"
    assert plan.toolkit.ready.wait(2)
    assert plan.submit(plan.version, 2, code) == "keep"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == code.split("\n", 1)


def test_repeat_with_changed_suffix(plan):
    plan.submit(0, 1, MOVE + "\n" + OPEN)
    assert plan.toolkit.ready.wait(2)
    assert plan.submit(plan.version, 2, MOVE + "\n" + OTHER) == "replace"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [MOVE, OTHER]


def test_original_python_syntax():
    assert len(parse("receipt = r.get('result', {})\n" + (MOVE + "\n") * 9)[1]) == 10
    with pytest.raises(ValueError):
        parse("if x:")


def test_locating_approach_keeps_pending_grasp(plan):
    approach = (
        "r = robo.move_pose(target={'query': 'corn', 'offset_xyz': [0, 0, -0.018]})"
    )
    plan.submit(0, 1, approach + "\n" + CLOSE)
    assert plan.toolkit.ready.wait(2)
    snapshot, _ = plan.snapshot()
    history = [{"cell": n, "code": f"x = {n}"} for n in range(1, 5)]
    view = planner_view(snapshot, history, {"phase": "locating_target"})
    assert view["recent_read_only"] == history[-3:]
    assert "KEEP" in queue_preface(view)
    assert view["running"] == approach and view["pending"] == [CLOSE]
    assert view["editable"] == "pending" and "Endpoint unknown" in view["update"]
    assert plan.submit(view["version"], 2, "KEEP") == "keep"
    assert plan.snapshot()[0] == snapshot
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [approach, CLOSE]


def test_motion_view_uses_endpoint_and_does_not_edit_history():
    history = [{"cell": 1, "code": OPEN}]
    snapshot = {"running": MOVE, "pending": []}
    progress = {"phase": "motion_in_progress", "target_xyz_m": [0.5, 0, 0.294]}
    view = planner_view(snapshot, history, progress)
    assert not queue_preface(view)
    assert "target_xyz_m" in view["update"]
    view["recent_read_only"][0]["code"] = CLOSE
    assert history[0]["code"] == OPEN
    assert "progress" not in planner_view(
        {"running": None, "pending": []}, history, None
    )


def test_gripper_and_lift_evidence():
    view = planner_view(
        {"running": CLOSE, "pending": []}, [], {"phase": "gripper_feedback_pending"}
    )
    assert "historical" in view["update"]
    history = [
        {
            "cell": 1,
            "code": CLOSE,
            "calls": [
                {
                    "tool": "close_gripper",
                    "result": {"result": {"ok": True, "object_detected": True}},
                }
            ],
        }
    ]
    view = planner_view(
        {"running": MOVE, "pending": []},
        history,
        {
            "phase": "motion_in_progress",
            "start_xyz_m": [0, 0, 0],
            "target_xyz_m": [0, 0, 0.1],
        },
    )
    assert "still on table" in view["update"]
    assert "Contact feedback" in queue_preface(view)
    assert "KEEP" in queue_preface({"running": MOVE, "pending": [OTHER, OPEN]})


def test_nested_release_updates_before_retreat(tmp_path):
    tools = _Actions()

    def hooks(**kwargs):
        tools.on_start = kwargs.get("on_act_started")

    tools.set_act_step_hooks = hooks
    tools.set_act_completed_hook = lambda cb: setattr(tools, "on_done", cb)
    plan = ContinuousPlan(tools, tmp_path, threading.Event(), 10, None)
    try:
        assert plan.submit(0, 1, "if True:\n    " + OPEN + "\n    " + MOVE) == "replace"
        assert tools.ready.wait(1)
        before = plan.version
        opened = {
            "cell": 1,
            "call": 1,
            "tool": "set_gripper",
            "arguments": {"mode": "open"},
        }
        tools.on_start(opened, None)
        assert plan.snapshot()[0]["current_action"] == opened
        tools.on_done(
            {**opened, "result": {"result": {"ok": True, "target_gripper_open": True}}},
            None,
        )
        tools.on_start(
            {
                "cell": 1,
                "call": 2,
                "tool": "move_delta",
                "arguments": {"delta_xyz": [0, 0, 0.01]},
            },
            None,
        )
        snap, _ = plan.snapshot()
        history = [
            {
                "cell": 0,
                "code": CLOSE,
                "calls": [
                    {
                        "tool": "set_gripper",
                        "result": {"result": {"object_detected": True}},
                    }
                ],
            }
        ]
        view = planner_view(
            snap,
            history,
            {
                "phase": "motion_in_progress",
                "start_xyz_m": [0, 0, 0],
                "target_xyz_m": [0, 0, 0.01],
            },
        )
        assert view["current_action"]["tool"] == "move_delta"
        assert view["completed_actions"][0]["tool"] == "set_gripper"
        assert view["last_gripper_action"]["open"] is True
        assert not view.get("check_retention")
        assert plan.submit(before, 2, OPEN) == "stale"
    finally:
        tools.resume.set()
        plan.close()
    assert tools.on_start is tools.on_done is None


def test_guarded_descent_replay_keeps_release(plan):
    descent = (
        "if t['result']['ok']:\n    lower = robo.move_delta(delta_xyz=[0, 0, -0.075])"
    )
    release = "if lower['result']['ok']:\n    release = robo.set_gripper(mode='open')"
    assert plan.submit(0, 28, descent + "\n" + release) == "replace"
    assert plan.toolkit.ready.wait(2)
    replay = descent + "\n    " + release.replace("\n", "\n    ")
    assert plan.submit(plan.version, 30, replay) == "keep"
    assert (
        plan.submit(plan.version, 31, "# APPEND\n" + release + "\n    " + MOVE)
        == "keep"
    )
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [descent, release]


def test_guarded_visual_replay(plan):
    code = "if lift['result']['ok']:\n    t = robo.move_pose(target={'query': 'pink plate', 'offset_xyz': [0, 0, 0.12]})"
    plan.submit(0, 16, code)
    assert plan.toolkit.ready.wait(2)
    assert plan.submit(plan.version, 18, code) == "keep"
    assert (
        plan.submit(
            plan.version,
            19,
            "robo.move_pose(target={'offset_xyz':[0.,0.,0.12], 'query':'pink plate'})",
        )
        == "keep"
    )
    assert (
        plan.submit(plan.version, 20, code.replace("pink plate", "corn")) == "replace"
    )
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [code, code.replace("pink plate", "corn")]


def test_replay_of_active_second_call(plan):
    code = "if True:\n    " + CLOSE + "\n    lift = robo.move_delta(delta_xyz=vec)"
    plan.submit(0, 1, code)
    assert plan.toolkit.ready.wait(2)
    plan._act_started(
        {
            "cell": 1,
            "call": 2,
            "tool": "move_delta",
            "arguments": {"delta_xyz": [0, 0, 0.13]},
        },
        None,
    )
    assert (
        plan.submit(plan.version, 2, "a = 1\nif a:\n    robo.move_delta([0.,0.,0.13])")
        == "keep"
    )
    assert plan.submit(plan.version, 3, OTHER) == "replace"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [code, OTHER]


def test_append_does_not_repeat_last_nested_release(plan):
    pending = "if True:\n    " + OTHER + "\n    if True:\n        " + OPEN
    plan.submit(0, 1, MOVE + "\n" + pending)
    assert plan.toolkit.ready.wait(2)
    assert plan.submit(plan.version, 2, "# APPEND\nif True:\n    " + OPEN) == "keep"
    assert plan.submit(plan.version, 3, "# APPEND\n" + CLOSE) == "append"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [MOVE, pending, CLOSE]


def test_stale_move_replans_from_prefetched_fresh_idle_frame(plan):
    images = iter(["fresh", "second"])
    plan._observe = lambda: next(images)
    plan.toolkit.last_cell_calls = [{"tool": "move_pose", "result": {"ok": True}}]
    plan.submit(0, 1, MOVE)
    assert plan.toolkit.ready.wait(2)
    version = plan.version
    plan.toolkit.resume.set()
    with plan.cv:
        assert plan.cv.wait_for(lambda: bool(plan.history), timeout=2)
        assert plan._idle_frame is not None
    assert plan.submit(version, 2, "robo.move_delta([0,0,-0.09])") == "stale"
    assert plan.observation(plan.version) == "fresh"
    assert plan.observation(plan.version) == "second"
    assert plan.toolkit.seen == [MOVE]


@pytest.mark.parametrize("confirmed", [True, False])
def test_planner_interrupt_draft_and_stop_ack(plan, confirmed):
    plan.toolkit.interrupt_cell_for_replan = lambda reason, cell: cell == 1
    plan._interrupt = lambda mid: {"ok": mid == 3, "motion_id": mid}
    plan.submit(0, 1, MOVE + "\n" + CLOSE)
    assert plan.toolkit.ready.wait(1)
    action = {
        "cell": 1,
        "call": 1,
        "tool": "move_delta",
        "arguments": {"delta_xyz": [0, 0, 0.01]},
    }
    plan._act_started(action, None)
    v = plan.version
    progress = {"phase": "motion_in_progress", "motion_id": 3}
    assert plan.submit(v, 2, "# INTERRUPT\n" + MOVE, progress=progress) == "keep"
    assert plan.submit(v - 1, 2, "# INTERRUPT blocked", progress=progress) == "stale"
    assert (
        plan.submit(v, 2, "# INTERRUPT blocked", progress={**progress, "motion_id": 2})
        == "stale"
    )
    draft = "r = robo.move_pose(target={'query': 'corn'})"
    assert (
        plan.submit(v, 3, "# INTERRUPT moved\n" + draft, progress=progress)
        == "interrupt"
    )
    assert not plan.pending and plan.submit(plan.version, 4, OPEN) == "stopping"
    entry = {
        **action,
        "result": {
            "result": {
                "aborted": True,
                "motion_id": 3,
                "stationary": confirmed,
                "status": "planner_stopped",
            }
        },
    }
    plan._act_completed(entry, None)
    plan.toolkit.last_cell_calls = [entry]
    plan.toolkit.last_cell_result = {
        "interrupted": True,
        "observer_interrupted": True,
        "namespace_reset": True,
    }
    plan.toolkit.resume.set()
    with plan.cv:
        assert plan.cv.wait_for(lambda: plan.closed or plan._review, timeout=2)
        assert plan.toolkit.seen == [MOVE]
        if not confirmed:
            assert plan.closed and plan.error
            return
        assert plan._review["draft"] == draft
        assert plan.submit(plan.version, 5, "# CONFIRM") == "awaiting_observation"
        plan._observe = lambda: SimpleNamespace(
            is_error=False,
            execution_uncertain=False,
            images=[b"img"],
            data={"state": {"robot": {"eef_position_world_m": [0.5, 0.1, 0.3]}}},
        )
        plan.observation(plan.version)
        assert plan.submit(plan.version, 5, MOVE) == "keep"
        plan.toolkit.last_cell_calls = []
        plan.toolkit.last_cell_result = {"cell": 2}
        assert plan.submit(plan.version, 6, "# CONFIRM") == "replace"
    plan.complete_budget()
    assert plan.toolkit.seen == [MOVE, draft]


def test_plate_descent_revision_must_replace_not_append(plan):
    transfer = "r = robo.move_pose(target={'query': 'plate'})"
    lower = "if r['result']['ok'] and data.state()['robot']['gripper']['gOBJ'] > 0:\n    r = robo.move_delta(delta_xyz=[0, 0, -0.075])"
    revised = lower.replace("-0.075", "-0.08")
    assert plan.submit(0, 17, transfer) == "replace"
    assert plan.toolkit.ready.wait(2)
    assert plan.submit(plan.version, 20, lower) == "replace"
    assert plan.submit(plan.version, 24, "# APPEND\n" + revised) == "keep"
    assert plan.pending == [(20, lower)]
    assert "unchanged" in plan.message
    assert plan.submit(plan.version, 25, revised) == "replace"
    assert plan.submit(plan.version, 26, "# APPEND\n" + OPEN + "\n" + MOVE) == "append"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [transfer, revised, OPEN, MOVE]


def test_running_descent_compares_resolved_active_arguments(plan):
    plan.submit(0, 1, "if True:\n    r = robo.move_delta(delta_xyz=delta)")
    assert plan.toolkit.ready.wait(2)
    plan._act_started(
        {
            "cell": 1,
            "call": 1,
            "tool": "move_delta",
            "arguments": {"delta_xyz": [0, 0, -0.075]},
        },
        None,
    )
    for code in (
        "robo.move_delta([0,0,-0.08])",
        "if ok:\n    robo.move_delta([0.001,0,-0.07])",
    ):
        assert plan.submit(plan.version, 2, code) == "keep"
    assert not plan.pending
    assert plan.submit(plan.version, 3, OPEN) == "replace"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen[-1] == OPEN


def test_descent_inside_one_update_and_exclusive_branches(plan):
    down = "robo.move_delta([0,0,-0.075])"
    near = "robo.move_delta([0,0,-0.08])"
    assert plan.submit(0, 1, down + "\nif arrived:\n    " + near) == "keep"
    assert not plan.pending
    assert plan.submit(0, 2, "if a:\n    " + down + "\nelse:\n    " + near) == "replace"
    assert plan.toolkit.ready.wait(2)
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert len(plan.toolkit.seen) == 1


def test_descent_allows_distinct_steps_and_post_observation_correction(plan):
    down = "robo.move_delta([0, 0, -0.075])"
    fine = "robo.move_delta([0, 0, -0.01])"
    assert plan.submit(0, 1, down + "\n" + fine) == "replace"
    assert plan.toolkit.ready.wait(2)
    plan.toolkit.resume.set()
    with plan.cv:
        assert plan.cv.wait_for(lambda: len(plan.history) == 2, timeout=2)
    view, _ = plan.snapshot()
    assert plan.submit(view["version"], 2, fine) == "replace"
    plan.complete_budget()
    assert plan.toolkit.seen == [down, fine, fine]


def test_single_pending_action_is_enough():
    view = planner_view({"running": MOVE, "pending": [OPEN]}, [], None)
    assert "ahead_goal" not in view
    assert "One pending action is enough" in queue_preface(view)
    assert "KEEP" in view["update"]
