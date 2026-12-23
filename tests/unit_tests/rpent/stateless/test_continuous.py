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


def test_ablation_contrasts():
    from dataclasses import asdict

    from rpent.stateless.ablation import PROFILES, instructions
    from rpent.stateless.continuous import INSTRUCTIONS

    for pair, feature in [
        ("AB", "observer"),
        ("CD", "progress"),
        ("DE", "lookahead"),
        ("EF", "interrupt"),
        ("FG", "prefetch"),
        ("FH", "idle_capture"),
        ("FI", "specialized"),
        ("IJ", "compare_translation"),
        ("FK", "compare_translation"),
        ("JL", "otg"),
        ("KM", "otg"),
        ("JN", "anchors"),
        ("NO", "otg"),
        ("OP", "local_roi"),
        ("LR", "prefetch"),
        ("RQ", "parallel_capture"),
    ]:
        a, b = [asdict(PROFILES[x]) for x in pair]
        assert [k for k in a if a[k] != b[k]] == [feature]
    assert instructions(PROFILES["I"], INSTRUCTIONS) == INSTRUCTIONS
    state = {
        "version": 1,
        "running": MOVE,
        "pending": [OPEN],
        "current_action": {"tool": "move_delta"},
        "completed_actions": [],
    }
    for group in "CDEFGH":
        profile = PROFILES[group]
        prompt = instructions(profile, INSTRUCTIONS)
        view = planner_view(state, [], {"phase": "motion_in_progress"}, profile)
        assert ("progress" in view) == ("current_action" in view) == profile.progress
        assert ("# INTERRUPT" in prompt) == profile.interrupt
        assert ("Prefer a pair" in prompt) == profile.lookahead
        assert "grasp" not in prompt and "lift" not in prompt
        assert not queue_preface(view, profile)
    assert "current_action" in state


def test_ablation_disabled_interrupt_and_idle_capture(plan):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["E"]
    plan._interrupt = lambda _: pytest.fail("interrupt disabled")
    assert plan.submit(0, 1, "# INTERRUPT moved") == "invalid"
    plan.profile = PROFILES["H"]
    plan._observe = lambda: "fresh"
    plan.toolkit.last_cell_calls = [{"tool": "move_delta", "result": {"ok": True}}]
    plan.submit(0, 2, MOVE)
    assert plan.toolkit.ready.wait(2)
    plan.toolkit.resume.set()
    with plan.cv:
        assert plan.cv.wait_for(lambda: bool(plan.history), timeout=2)
        assert plan._idle_frame is None
    assert plan.observation(plan.version) == "fresh"


@pytest.mark.parametrize(
    "before,after,exact,desc,aligned",
    [
        (-0.075, -0.08, False, True, True),
        (0.13, 0.15, False, False, True),
        (0.13, -0.13, False, False, False),
        (0.02, 0.02, True, False, True),
    ],
)
def test_replay_delta_boundary(before, after, exact, desc, aligned):
    from rpent.stateless.replay_updates import pair

    result = pair(
        {
            "boundary": {"pending": [f"robo.move_delta([0,0,{before}])"]},
            "code": f"if True:\n    robo.move_delta([0,0,{after}])",
            "update": "append",
        }
    )
    assert (result["exact"], result["descent"], result["aligned"]) == (
        exact,
        desc,
        aligned,
    )


@pytest.mark.parametrize(
    "a,b,want",
    [
        ([0, 0, 0.13], [0, 0, 0.15], True),
        ([0, 0, 0.15], [0, 0, 0.12], True),
        ([0.08, 0, 0], [0.1, 0, 0], True),
        ([0.08, 0, 0], [0.101, 0, 0], False),
        ([0, 0.06, 0.06], [0, 0.065, 0.065], True),
        ([0, 0.06, 0], [0, -0.06, 0], False),
        ([0, 0.06, 0], [0.06, 0, 0], False),
        ([0, 0.06, 0], [0.01, 0.06, 0], False),
    ],
)
def test_translation_window(a, b, want):
    from rpent.stateless.continuous import translation_similarity

    def delta(v):
        return ("move_delta", {"delta_xyz": v})

    assert translation_similarity(delta(a), delta(b))["similar"] is want
    assert translation_similarity(delta(b), delta(a))["similar"] is want
    for other in [
        delta([0, 0, 0]),
        delta([0, 0, float("nan")]),
        delta([1, 2]),
        ("rotate_delta", {"delta_xyz": b}),
    ]:
        assert translation_similarity(delta(a), other) is None


@pytest.mark.parametrize("group", ["J", "K"])
def test_compare_preserves_tail_and_allows_later_segment(plan, group):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES[group]
    step = "robo.move_delta([0.08, 0, 0])"
    other = "robo.move_delta([0.1, 0, 0])"
    plan.submit(0, 1, step + "\n" + OPEN)
    assert plan.toolkit.ready.wait(2)
    v = plan.version
    for move in (step, other):
        assert plan.submit(v, 2, move + "\n" + CLOSE) == "keep"
        assert "running" in plan.message and "cosine=" in plan.message
        assert plan.pending == [(1, OPEN)] and plan.version == v
    plan.toolkit.resume.set()
    with plan.cv:
        assert plan.cv.wait_for(lambda: len(plan.history) == 2, timeout=2)
    state, _ = plan.snapshot()
    assert plan.submit(state["version"], 3, other) == "replace"
    plan.complete_budget()
    assert plan.toolkit.seen == [step, OPEN, other]


def test_compare_active_inner_call_and_pending(plan):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["J"]
    plan.submit(0, 1, "if True:\n    " + OPEN + "\n    robo.move_delta(delta_xyz=vec)")
    assert plan.toolkit.ready.wait(2)
    plan._act_started(
        {
            "tool": "move_delta",
            "arguments": {"delta_xyz": [0, 0, 0.13]},
            "cell": 1,
            "call": 2,
        },
        None,
    )
    up = "robo.move_delta([0, 0, 0.15])"
    assert plan.submit(plan.version, 2, "# APPEND\n" + up) == "keep"
    assert plan.submit(plan.version, 3, OTHER) == "replace"
    assert (
        plan.submit(
            plan.version, 4, "# APPEND\nif ok:\n    robo.move_delta([0,0.011,0])"
        )
        == "keep"
    )
    assert "pending" in plan.message
    assert plan.submit(plan.version, 5, "# APPEND\n" + up) == "append"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen[-2:] == [OTHER, up]


@pytest.mark.parametrize("group", ["L", "M"])
def test_otg_queue_once(plan, group):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES[group]
    first = "r = robo.move_delta([0, 0, 0.06])"
    second = "r = robo.move_delta([0, 0, 0.02])"
    assert plan.submit(0, 1, first + "\n" + first) == "keep"
    assert plan.submit(0, 2, first) == "replace"
    assert plan.toolkit.ready.wait(2)
    plan._act_started(
        {
            "cell": 1,
            "call": 1,
            "tool": "move_delta",
            "arguments": {"delta_xyz": [0, 0, 0.06]},
        },
        None,
    )
    progress = {"phase": "motion_in_progress", "motion_id": 12}
    offers = []

    def extend(mid, a, b):
        offers.append((mid, a, b))
        return {"ok": True, "motion_id": mid, "target": [0, 0, 0.45]}

    plan._extend = extend
    v = plan.version
    assert plan.submit(v, 3, second + "\n" + OPEN, progress=progress) == "replace"
    assert plan.submit(v, 4, second, progress=progress) == "stale"
    assert (
        plan.submit(plan.version, 5, "robo.move_delta([0,0,.021])", progress=progress)
        == "keep"
    )
    assert plan.pending == [(3, OPEN)]
    assert offers == [(12, [0, 0, 0.06], [0, 0, 0.02])]
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [first, OPEN]
    assert plan.history[0]["joined_translation"]["code"] == second


@pytest.mark.parametrize(
    "other",
    [
        OTHER,
        "robo.move_delta([0,0,-0.02])",
        "r = robo.move_delta([0,0,0.04])",
        "if ok:\n    " + OTHER,
    ],
)
def test_otg_barriers(plan, other):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["M"]
    plan._extend = lambda *_: pytest.fail("must keep an explicit boundary")
    plan.submit(0, 1, MOVE)
    assert plan.toolkit.ready.wait(2)
    plan._act_started(
        {
            "cell": 1,
            "call": 1,
            "tool": "move_delta",
            "arguments": {"delta_xyz": [0, 0, 0.01]},
        },
        None,
    )
    assert (
        plan.submit(
            plan.version,
            2,
            other,
            progress={"phase": "motion_in_progress", "motion_id": 9},
        )
        == "replace"
    )
    assert len(plan.pending) == 1


@pytest.mark.parametrize("accepted", [True, False, None])
def test_prequeued_extension_does_not_replay_on_uncertain_ack(plan, accepted):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["L"]
    first = "robo.move_delta([0, 0, 0.1])"
    second = "robo.move_delta([0, 0, 0.05])"
    plan.submit(0, 1, first + "\n" + second)
    assert plan.toolkit.ready.wait(2)
    plan._act_started(
        {
            "cell": 1,
            "call": 1,
            "tool": "move_delta",
            "arguments": {"delta_xyz": [0, 0, 0.1]},
        },
        None,
    )
    plan._observe = lambda: SimpleNamespace(
        is_error=False,
        execution_uncertain=False,
        data={"state": {"execution": {"phase": "motion_in_progress", "motion_id": 4}}},
    )
    plan._extend = lambda *_: {"ok": accepted, "motion_id": 4, "target": [0, 0, 0.4]}
    if accepted is None:
        with pytest.raises(RuntimeError, match="acknowledgement"):
            plan.observation(plan.version)
        assert plan.closed and not plan.pending
    else:
        plan.observation(plan.version)
        if accepted:
            assert plan.submit(plan.version, 3, "robo.move_delta([0,0,.15])") == "keep"
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == ([first, second] if accepted is False else [first])


def test_parallel_capture_single_flight_and_frame_accounting(plan, monkeypatch):
    from rpent import experiment_metrics as metrics
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["Q"]
    entered = threading.Event()
    release = threading.Event()
    seen = []
    monkeypatch.setattr(metrics, "planner_frame", 8, raising=False)

    def observe():
        seen.append(getattr(metrics.local, "speculative", False))
        metrics.local.frame = 11
        entered.set()
        assert release.wait(2)
        return SimpleNamespace(
            is_error=False, execution_uncertain=False, data={"state": {"id": len(seen)}}
        )

    plan._observe = observe
    plan.start_capture()
    assert entered.wait(1)
    plan.start_capture()
    release.set()
    plan._ahead.result(timeout=1)
    assert metrics.planner_frame == 8
    assert plan.observation(plan.version).data["state"]["id"] == 1
    assert metrics.planner_frame == 11
    assert seen == [True]
    plan.observation(plan.version)
    assert seen == [True, False]


@pytest.mark.parametrize("reason", ["action", "expired", "failed_gripper", "invalid"])
def test_parallel_discard(plan, reason):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["Q"]
    plan.toolkit.underlying_toolkit = SimpleNamespace(
        _gripper_failed=reason == "failed_gripper"
    )
    seen = []

    def observe():
        seen.append(1)
        return SimpleNamespace(
            is_error=reason == "invalid" and len(seen) == 1,
            execution_uncertain=False,
            data={"state": {"id": len(seen)}},
        )

    plan._observe = observe
    plan.start_capture()
    item = plan._ahead.result(timeout=1)
    if reason == "action":
        with plan.cv:
            plan._save("result")
    elif reason == "expired":
        from concurrent.futures import Future

        plan._ahead = Future()
        plan._ahead.set_result((item[0], item[1] - 1, *item[2:]))
    assert plan.observation(plan.version).data["state"]["id"] == 2


def test_control_does_not_prefetch_camera(plan):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["R"]
    plan._observe = lambda: pytest.fail("unexpected camera call")
    plan.start_capture()
    assert plan._ahead is None


def test_s_hover_correction_never_splices_descent(plan):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["S"]
    target = {"query": "block", "offset_xyz": [0, 0, 0.08], "intent": "pregrasp"}
    approach = f"r = robo.move_pose(target={target!r})"
    plan.submit(0, 1, approach)
    assert plan.toolkit.ready.wait(1)
    with plan.cv:
        plan.current_action = {"tool": "move_pose", "arguments": {"target": target}}
    version = plan.version
    candidate = (
        approach.replace("0.08", "0.07")
        + "\nif r['result']['ok']:\n    robo.move_delta([0,0,-.095])"
    )
    assert plan.submit(version, 2, candidate) == "keep"
    assert not plan.pending and "duplicate approach" in plan.message
    assert plan.submit(version, 3, approach) == "keep"
    assert "Rejected replay" in plan.message
    assert plan.submit(version, 4, approach.replace("block", "plate")) == "replace"
    assert len(plan.pending) == 1


def test_hover_replay_scope():
    from rpent.stateless.continuous import hover_replay

    target = {"query": "box", "offset_xyz": [0, 0, 0.09]}
    active = {"tool": "move_pose", "arguments": {"target": target}}

    def compare(**kwargs):
        return hover_replay(active, f"robo.move_pose(target={kwargs!r})")

    assert compare(query="box", offset_xyz=[0, 0, 0.08]) == pytest.approx(0.01)
    for key, value in [
        ("query", "cup"),
        ("intent", "pregrasp"),
        ("camera", "wrist"),
        ("offset_xyz", [0, 0, 0.04]),
        ("offset_xyz", [0, 0, 0.12]),
        ("offset_xyz", [0.01, 0, 0.08]),
    ]:
        assert compare(**{**target, key: value}) is None
    assert hover_replay(active, "robo.move_pose(target=t)") is None
    assert (
        hover_replay(
            active,
            "robo.move_pose(target={'query':'box','offset_xyz':[0,0,.08]},target_yaw=0)",
        )
        is None
    )
    assert hover_replay(None, "robo.move_pose(target=t)") is None


@pytest.mark.parametrize("group", ["S", "Q"])
def test_receipt_refresh_and_late_plan(plan, group):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES[group]
    seen = []

    def observe():
        seen.append(len(plan.history))
        return SimpleNamespace(
            is_error=False,
            execution_uncertain=False,
            data={"state": {"cell": seen[-1]}},
        )

    plan._observe = observe
    plan.toolkit.last_cell_calls = [{"tool": "move_delta", "result": {"ok": True}}]
    plan.submit(0, 1, MOVE)
    assert plan.toolkit.ready.wait(1)
    version = plan.version
    plan.start_capture()
    old = plan._ahead
    old.result(timeout=1)
    plan.toolkit.resume.set()
    with plan.cv:
        assert plan.cv.wait_for(lambda: bool(plan.history), timeout=2)
        assert (old is plan._ahead) == (group == "Q")
    assert plan.submit(version, 2, "KEEP") == ("keep" if group == "S" else "stale")
    assert plan.submit(version, 3, OPEN) == "stale"
    assert plan.observation(plan.version).data["state"]["cell"] == 1
    assert plan.toolkit.seen == [MOVE]
    assert seen == [0, 1]


def test_s_visual_update_is_specific_and_retains_progress():
    from rpent.stateless.ablation import PROFILES

    view = {
        "running": "r = robo.move_pose(target=t)",
        "pending": [],
        "current_action": {"tool": "move_pose"},
    }
    state = {"phase": "motion_in_progress", "target_xyz_m": [0.45, 0.1, 0.4]}
    result = planner_view(view, [], state, PROFILES["S"])
    assert result["progress"] == state
    assert "committed" in result["update"] and "KEEP" in result["update"]
    assert "committed" not in planner_view(view, [], state, PROFILES["Q"])["update"]


@pytest.mark.parametrize(
    "xyz,expected",
    [
        ([0, 0, -0.019], "replace"),
        ([0, 0, -0.02], "replace"),
        ([0, 0, -0.0201], "keep"),
        ([0, 0, -0.021], "keep"),
    ],
)
def test_general_fine_move_boundary(plan, xyz, expected):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["T"]
    plan.submit(0, 1, "robo.move_delta([0,0,-.021])")
    assert plan.toolkit.ready.wait(1)
    assert plan.submit(plan.version, 2, f"robo.move_delta({xyz})") == expected


def test_general_fine_adjustment_nested_and_exact_repeat_allowed(plan):
    from rpent.stateless.ablation import PROFILES
    from rpent.stateless.continuous import _within_update

    plan.profile = PROFILES["T"]
    pair = ["robo.move_delta([.013,.017,0])", "robo.move_delta([.012,.016,0])"]
    assert _within_update(pair)["similar"]
    assert _within_update(pair, fine_adjustment_m=0.02) is None
    assert _within_update(pair[::-1], fine_adjustment_m=0.02)["similar"]
    assert plan.submit(0, 1, MOVE) == "replace"
    assert plan.toolkit.ready.wait(1)
    assert plan.submit(plan.version, 2, MOVE) == "replace"


def test_general_profile_no_pnp_or_approach_filters():
    from rpent.stateless.ablation import PROFILES, instructions
    from rpent.stateless.continuous import INSTRUCTIONS

    profile = PROFILES["T"]
    assert not any(
        [
            profile.specialized,
            profile.visual_dedup,
            profile.descent_check,
            profile.prefetch,
            profile.anchors,
            profile.observer,
            profile.local_roi,
        ]
    )
    assert profile.otg and profile.compare_translation and profile.video_hz == 8
    prompt = instructions(profile, INSTRUCTIONS)
    assert "grasp" not in prompt and "gOBJ" not in prompt and "lift" not in prompt
    assert queue_preface({"check_retention": True}, profile) == ""
    assert "# INTERRUPT" in prompt


def test_t_edits_survive_claim_and_repeat_pose(plan):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["T"]
    pose = "robo.move_pose(position_xyz=[0.4, 0, 0.3])"
    assert plan.submit(0, 1, pose) == "replace"
    assert plan.toolkit.ready.wait(1)
    assert plan.submit(0, 2, pose) == "replace"
    assert plan.submit(0, 3, "# APPEND\n" + pose) == "append"
    assert plan.pending == [(2, pose), (3, pose)]


def test_t_joins_several_waypoints_and_resolved_pose(plan):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["T"]
    offers = []

    def extend(mid, first, packet):
        offers.append(packet)
        return {
            "ok": True,
            "motion_id": mid,
            "segment": packet["segment"] + 1,
            "target": [0.4, 0, 0.3],
        }

    plan._extend = extend
    plan._resolve = lambda target: [0.4, 0, 0.3]
    assert plan.submit(0, 1, "a = robo.move_delta(delta_xyz=[0,0,.1])") == "replace"
    assert plan.toolkit.ready.wait(1)
    plan._act_started(
        {
            "cell": 1,
            "call": 1,
            "tool": "move_delta",
            "arguments": {"delta_xyz": [0, 0, 0.1]},
        },
        None,
    )
    progress = {"phase": "motion_in_progress", "motion_id": 7}
    assert (
        plan.submit(0, 2, "b = robo.move_delta(delta_xyz=[0,.01,0])", progress=progress)
        == "replace"
    )
    assert (
        plan.submit(0, 3, "robo.move_delta(delta_xyz=[0,0,-.04])", progress=progress)
        == "replace"
    )
    assert (
        plan.submit(
            0, 4, 'c = robo.move_pose(target={"query":"cube"})', progress=progress
        )
        == "replace"
    )
    plan._locate_job[1].result(timeout=1)
    with plan.cv:
        plan._try_extend(progress)
    assert not plan.pending
    assert plan._joined["bindings"] == ["b", "c"]
    assert [v["segment"] for v in offers] == [0, 1, 2]
    assert offers[-1]["position_xyz"] == [0.4, 0, 0.3]
    plan.toolkit.last_cell_calls = [{"result": {"result": {"ok": True}}}]
    plan.submit(0, 5, "if c['result']['ok']:\n    robo.open_gripper()")
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert len(plan.toolkit.seen) == 2
    assert "b = " in plan.toolkit.seen[1] and "c = " in plan.toolkit.seen[1]


def test_t_does_not_guess_guarded_motion(plan):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["T"]
    plan._extend = lambda *_: pytest.fail("Cannot assume the preceding receipt")
    plan.submit(0, 1, "r = " + MOVE)
    assert plan.toolkit.ready.wait(1)
    plan._act_started(
        {
            "cell": 1,
            "call": 1,
            "tool": "move_delta",
            "arguments": {"delta_xyz": [0, 0, 0.01]},
        },
        None,
    )
    plan.submit(
        0,
        2,
        'if r["result"]["ok"]:\n    robo.move_delta(delta_xyz=[.1,0,0])',
        progress={"phase": "motion_in_progress", "motion_id": 1},
    )
    assert plan.pending


def test_t_resolves_known_if_and_arithmetic_but_not_unfinished_receipts(plan):
    from rpent.stateless.ablation import PROFILES

    plan.profile = PROFILES["T"]
    plan._remember_values("dz = 0.01\nenabled = True", True)
    plan.submit(0, 1, "r = " + MOVE)
    assert plan.toolkit.ready.wait(1)
    plan._act_started(
        {
            "cell": 1,
            "call": 1,
            "tool": "move_delta",
            "arguments": {"delta_xyz": [0, 0, 0.01]},
        },
        None,
    )
    seen = []

    def extend(mid, first, packet):
        seen.append(packet)
        return {"motion_id": mid, "ok": True, "segment": 1, "target": [0, 0, 0.2]}

    plan._extend = extend
    plan.submit(
        0,
        2,
        "if enabled:\n    second = robo.move_delta(delta_xyz=[0,0,dz * -2])",
        progress={"phase": "motion_in_progress", "motion_id": 1},
    )
    assert seen[0]["delta_xyz"] == [0, 0, -0.02]
    assert not plan.pending


def test_motion_review_uses_accepted_endpoint_without_mutating_ack():
    from rpent.stateless.ablation import describe_motion, review_request

    ack = {"motion_id": 8, "target": [0.444757, -0.174534, 0.227546]}
    progress = dict(
        phase="motion_in_progress",
        motion_id=8,
        target_xyz_m=[0.4448, -0.1745, 0.2625],
        start_xyz_m=[0.4448, -0.1745, 0.3275],
        tcp_samples=[
            (1000000000, [0.4448, -0.1745, 0.3]),
            (1200000000, [0.4448, -0.1745, 0.287]),
        ],
    )
    state = dict(
        robot={"eef_position_world_m": [0.4448, -0.1745, 0.287]},
        plan=dict(
            running=MOVE, joined_translation=ack, progress=progress, pending=[OPEN]
        ),
    )
    describe_motion(state)
    review_request(state)
    assert progress["target_xyz_m"][2] == 0.2275
    assert progress["remaining_delta_m"] == [0, 0, -0.0595]
    assert progress["mean_velocity_m_s"] == [0, 0, -0.065]
    assert progress["distance_to_target_m"] == 0.0595
    assert "start_xyz_m" not in progress
    assert "tcp_samples" not in progress
    assert ack["target"][2] == 0.227546
    assert "queued" in state["update_request"]
    assert state["plan"]["pending"] == [OPEN]


def test_motion_review_leaves_idle_state_alone():
    from rpent.stateless.ablation import describe_motion, review_request

    state = {"plan": {"running": None}}
    describe_motion(state)
    review_request(state)
    assert state == {"plan": {"running": None}}


def test_review_retains_goal_and_separates_unrelated_motion():
    from rpent.stateless.ablation import describe_motion, review_request

    state = {
        "task": "original task",
        "robot": {"eef_position_world_m": [0.45, 0, 0.3]},
        "plan": {
            "running": MOVE,
            "progress": {"phase": "motion_in_progress", "motion_id": 1},
            "joined_translation": {"motion_id": 2, "target": [0.45, 0, 0.2]},
        },
    }
    describe_motion(state)
    review_request(state)
    assert state["plan"]["progress"] == {"phase": "awaiting_current_motion_sample"}
    assert "original task" in state["task"]
    assert parse("# KEEP")[0] == "keep"


def test_gripper_memory_is_independent_of_specialized_hints():
    from rpent.stateless.ablation import PROFILES

    boundary = {"running": MOVE, "pending": [OPEN]}
    receipt = {
        "tool": "set_gripper",
        "result": {
            "state": {
                "raw_base_state": {"tcp_pose": [0.5058, 0.1443, 0.316039, 0, 0, 0, 1]}
            },
            "result": {
                "ok": True,
                "target_gripper_open": False,
                "object_detected": True,
                "gripper": {"position": 121},
            },
        },
    }
    history = [{"cell": 2, "code": CLOSE, "calls": [receipt]}]
    history.extend({"cell": i, "code": MOVE, "calls": []} for i in range(3, 8))
    history.append({"cell": 8, "code": "if False: " + OPEN, "calls": []})
    assert "last_gripper_action" not in planner_view(
        boundary, history, None, PROFILES["T"]
    )
    view = planner_view(boundary, history, None, PROFILES["U"])
    assert view["last_gripper_action"] == {
        "cell": 2,
        "ok": True,
        "open": False,
        "object_detected": True,
        "xyz": [0.5058, 0.1443, 0.316039],
        "position": 121,
    }
    assert "update" not in view and "check_retention" not in view
    boundary["completed_actions"] = [{"gripper_result": {"open": True, "cell": 9}}]
    assert planner_view(boundary, history, None, PROFILES["U"])["last_gripper_action"][
        "open"
    ]
    history.append(
        {
            "cell": 9,
            "code": OPEN,
            "calls": [{"tool": "open_gripper", "result": {"result": {"ok": False}}}],
        }
    )
    view = planner_view({"running": None, "pending": []}, history, None, PROFILES["U"])
    assert view["last_gripper_action"]["ok"] is False
    assert not view["last_gripper_action"]["xyz"]


def test_queue_prompt_is_a_prompt_only_contrast():
    from dataclasses import replace
    from rpent.stateless.ablation import PROFILES, instructions, review_request

    u, v = PROFILES["U"], PROFILES["V"]
    assert replace(v, queue_prompt=False) == u
    protocol = instructions(v, "")
    assert "# INTERRUPT moved" in protocol
    assert "# KEEP" not in protocol
    assert parse("KEEP") == ("keep", [])
    for running, phase, pending, target, expect_slot in [
        (MOVE, "motion_in_progress", [], [0.1, 0.2, 0.3], True),
        (MOVE, "motion_in_progress", [OTHER], [0.1, 0.2, 0.3], False),
        (MOVE, "locating_target", [], None, False),
        (MOVE, "awaiting_result", [], None, False),
        (None, None, [], None, False),
    ]:
        state = {
            "task": "arbitrary goal",
            "plan": {
                "running": running,
                "pending": list(pending),
                "progress": {"phase": phase, "target_xyz_m": target},
            },
        }
        review_request(state, v)
        assert state["plan"]["pending"] == pending
        assert state["plan"]["running"] == running
        assert "arbitrary goal" in state["task"]
        assert ("next slot is empty" in state.get("update_request", "")) == expect_slot
        if not running:
            assert state["task"] == "arbitrary goal"
            assert "update_request" not in state
        else:
            assert "End the response immediately after # KEEP" in state["task"]
    for flag in ("interruption", "stopping"):
        state = {"task": "original", "plan": {"running": MOVE, flag: True}}
        review_request(state, v)
        assert state["task"] == "original"
        assert "update_request" not in state


def test_queue_lookahead_preserves_task_and_running_work():
    from dataclasses import replace

    from rpent.stateless.ablation import PROFILES, instructions, review_request

    x = PROFILES["X"]
    assert replace(x, queue_lookahead=False) == PROFILES["W"]
    assert 'python(code="KEEP")' in instructions(x, "")
    for pending in ([], [OTHER]):
        state = {
            "task": "arbitrary goal",
            "plan": {"running": MOVE, "pending": pending.copy(), "review": "old"},
        }
        review_request(state, x)
        assert "arbitrary goal" in state["task"]
        assert state["plan"] == {"running": MOVE, "pending": pending}
        note = state["update_request"]
        assert 'python(code="KEEP")' in note
        assert ("Pending is empty" in note) == (not pending)
        assert ("runs automatically" in note) == bool(pending)
        assert "# KEEP" not in note
    for boundary in ({"running": None}, {"running": MOVE, "stopping": True},
                     {"running": MOVE, "interruption": True}):
        state = {"task": "original", "plan": boundary}
        review_request(state, x)
        assert "update_request" not in state


def test_plain_keep_does_not_stop_or_replace_pending(plan):
    from rpent.stateless.contracts import BackendTurnResult
    from rpent.stateless.loop import _continuous_keep

    plan.submit(0, 1, MOVE + "\n" + OTHER)
    assert plan.toolkit.ready.wait(2)
    before = plan.snapshot()
    raw = BackendTurnResult(
        status="no_code", code=None, assistant_text="# KEEP", requests=1,
        metadata={"no_code_reason": "text_only"}, output_tokens=3,
    )
    normalized = _continuous_keep(raw)
    assert normalized.requests == 1 and normalized.output_tokens == 3
    assert plan.submit(plan.version, 60, normalized.code) == "keep"
    assert plan.snapshot() == before
    plan.toolkit.resume.set()
    plan.complete_budget()
    assert plan.toolkit.seen == [MOVE, OTHER]


def test_queue_review_ignores_previous_motion_endpoint():
    from rpent.stateless.ablation import PROFILES, review_request

    owners = {}
    for cell in (1, 2):
        state = {
            "task": "arbitrary goal",
            "plan": {
                "running": MOVE,
                "current_action": {"cell": cell, "call": 1, "tool": "move_delta"},
                "progress": {"phase": "motion_in_progress", "motion_id": 3,
                             "target_xyz_m": [0.3, 0.1, 0.4]},
            },
        }
        review_request(state, PROFILES["X"], motion_owners=owners)
        assert ("Arrival at" in state["update_request"]) == (cell == 1)
    assert state["plan"]["progress"]["phase"] == "awaiting_current_motion_sample"


def test_pause_preparing_only_until_first_owned_motion_sample():
    from dataclasses import replace

    from rpent.stateless.ablation import PROFILES, pause_for_preparation, review_request

    x, y = PROFILES["X"], PROFILES["Y"]
    assert replace(y, pause_preparing=False) == x
    owners = {}

    def paused(phase, mid=None, cell=1, tool="move_pose", **updates):
        view = {
            "running": MOVE,
            "current_action": {"cell": cell, "call": 1, "tool": tool},
            "progress": {"phase": phase, "motion_id": mid},
            **updates,
        }
        review_request({"plan": view}, y, motion_owners=owners)
        assert not pause_for_preparation(view, x, owners)
        return pause_for_preparation(view, y, owners)

    assert paused("locating_target")
    assert paused("awaiting_result", 1)
    assert not paused("motion_in_progress", 1)
    assert not paused("awaiting_result")
    assert paused("motion_in_progress", 1, cell=2, tool="move_delta")
    assert not paused("motion_in_progress", 2, cell=2, tool="move_delta")
    assert not paused("gripper_feedback_pending", cell=3, tool="set_gripper")
    assert not paused("awaiting_result", cell=4, stopping=True)
    assert not paused("awaiting_result", cell=4, interruption=True)
    assert not pause_for_preparation({"running": None}, y, owners)


def test_queue_routing_only_changes_review_and_preserves_preparation_gate():
    from copy import deepcopy

    from rpent.stateless.ablation import PROFILES, pause_for_preparation, review_request

    owners = {}
    z = PROFILES["Z"]
    for cell, phase, pending, expected, paused in (
        (1, "locating_target", [], "U", True),
        (1, "motion_in_progress", [], "V", False),
        (1, "motion_in_progress", [OTHER], "U", False),
        (2, "motion_in_progress", [], "U", True),
    ):
        plan = {
            "running": MOVE,
            "pending": pending,
            "current_action": {"cell": cell, "call": 1, "tool": "move_pose"},
            "progress": {"phase": phase, "motion_id": 7, "target_xyz_m": [0.4, 0, 0.3]},
        }
        state = {"task": "generic", "plan": plan}
        reference = deepcopy(state)
        if cell == 2:
            reference["plan"]["progress"] = {"phase": "awaiting_current_motion_sample"}
        review_request(reference, PROFILES[expected])
        review_request(state, z, motion_owners=owners)
        assert state == reference
        assert pause_for_preparation(plan, z, owners) == paused
