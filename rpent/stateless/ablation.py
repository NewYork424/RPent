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

"""Fixed contrasts for the continuous planning experiment. No hardware limits here."""

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Conditions:
    continuous: bool = True
    observer: bool = False
    progress: bool = True
    lookahead: bool = True
    interrupt: bool = True
    prefetch: bool = True
    idle_capture: bool = True
    specialized: bool = False
    compare_translation: bool = False
    otg: bool = False
    anchors: bool = False
    local_roi: bool = False
    parallel_capture: bool = False
    refresh_on_completion: bool = False
    visual_dedup: bool = False
    replay_feedback: bool = False
    descent_check: bool = True
    fine_adjustment_m: float = 0.0
    video_hz: int = 0
    live_edits: bool = False
    motion_context: bool = False
    gripper_memory: bool = False
    queue_prompt: bool = False
    state_receipts: bool = False
    queue_lookahead: bool = False
    pause_preparing: bool = False
    route_by_queue: bool = False
    gripper_speed: int | None = None


_GENERIC = Conditions()
_SERIAL = Conditions(False, False, False, False, False, False, False)
PROFILES = {
    "A": _SERIAL,
    "B": replace(_SERIAL, observer=True),
    "C": replace(_GENERIC, progress=False, lookahead=False, interrupt=False),
    "D": replace(_GENERIC, lookahead=False, interrupt=False),
    "E": replace(_GENERIC, interrupt=False),
    "F": _GENERIC,
    "G": replace(_GENERIC, prefetch=False),
    "H": replace(_GENERIC, idle_capture=False),
    "I": replace(_GENERIC, specialized=True),
    "J": replace(_GENERIC, specialized=True, compare_translation=True),
    "K": replace(_GENERIC, compare_translation=True),
    "L": replace(_GENERIC, specialized=True, compare_translation=True, otg=True),
    "M": replace(_GENERIC, compare_translation=True, otg=True),
    "N": replace(_GENERIC, specialized=True, compare_translation=True, anchors=True),
    "O": replace(
        _GENERIC, specialized=True, compare_translation=True, anchors=True, otg=True
    ),
    "P": replace(
        _GENERIC,
        specialized=True,
        compare_translation=True,
        anchors=True,
        otg=True,
        local_roi=True,
    ),
}

# Same motion policy, neither condition runs visual tracking or grounding prefetch.
PROFILES["R"] = replace(PROFILES["L"], prefetch=False)
PROFILES["Q"] = replace(PROFILES["R"], parallel_capture=True)

PROFILES["S"] = replace(
    PROFILES["Q"], refresh_on_completion=True, visual_dedup=True, replay_feedback=True
)

# General planning without per-task approach, descent, or lift heuristics.
PROFILES["T"] = replace(
    PROFILES["Q"],
    specialized=False,
    descent_check=False,
    fine_adjustment_m=0.02,
    video_hz=8,
    live_edits=True,
    gripper_speed=64,
    parallel_capture=False,
    idle_capture=False,
    replay_feedback=False,
)

PROFILES["U"] = replace(PROFILES["T"], motion_context=True, gripper_memory=True)

PROFILES["V"] = replace(PROFILES["U"], queue_prompt=True)
PROFILES["W"] = replace(PROFILES["V"], state_receipts=True)
PROFILES["V3"] = replace(PROFILES["W"], pause_preparing=True)
PROFILES["X"] = replace(PROFILES["W"], queue_lookahead=True)
PROFILES["Y"] = replace(PROFILES["X"], pause_preparing=True)
# Offline contrast: use the U review except for a moving, empty queue (V).
PROFILES["Z"] = replace(PROFILES["W"], pause_preparing=True, route_by_queue=True)


def pause_for_preparation(plan, profile, motion_owners):
    """After review_request, wait only until the first observed translation sample."""
    if not profile.pause_preparing or not plan.get("running"):
        return False
    if plan.get("stopping") or plan.get("interruption"):
        return False
    action = plan.get("current_action") or {}
    if action.get("tool") not in {"move_pose", "move_delta"}:
        return False
    owner = (action.get("cell"), action.get("call"))
    return owner not in motion_owners.values()


_BASE = """Edit one live Python plan. The host claims one top-level statement at a time.
state.plan.running and all history are read only. Only pending is editable.
An if or loop runs as a unit. Its remaining statements execute automatically.
Use the expected end of running, never treat an intermediate state as completion.
Do not repeat work in progress or already scheduled. If the next step depends on
missing evidence, wait for the receipt and a fresh observation. On failure the
remaining queue is discarded. Inspect actual state before retrying.
Submit only the replacement suffix, or put # APPEND on the first line to add
distinct steps. To clear pending, submit # CLEAR followed by a newline and pass.
If no update is justified, reply exactly python(code="KEEP"). KEEP changes nothing.
When idle, use actual results to continue or finish."""

_PROGRESS = """
current_action is the active call within running. completed_actions contains
its receipts so far. recent_read_only contains prior statements. progress
may describe a planned endpoint target_xyz_m. It is not a measured result."""

_AHEAD = """
While work runs, plan the next independent step early when justified.
Prefer a pair of steps when both are supported. Never pad the queue or
speculate about outcomes. If pending already covers the next step, prefer KEEP."""

_INTERRUPT = """
During motion_in_progress only, if fresh evidence shows a displaced target,
blocked path or lost payload, use # INTERRUPT moved, # INTERRUPT blocked or
# INTERRUPT lost on the first line. Optional replacement code is a draft only.
The host stops the motion and discards the tail. After confirmed stop inspect
fresh images and measured state in a fresh namespace. Never replay a relative
move. Only a standalone visual approach draft can be accepted with # CONFIRM."""


def instructions(profile, original):
    if profile.specialized:
        return original
    motion = _QUEUE_MOTION if profile.queue_lookahead else _MOTION
    return (
        _BASE
        + (_PROGRESS if profile.progress else "")
        + (motion if profile.motion_context else "")
        + (_AHEAD if profile.lookahead and not profile.queue_lookahead else "")
        + (_INTERRUPT if profile.interrupt else "")
    )


_QUEUE_MOTION = """
Use the python tool for every reply. During execution, plan from the committed
endpoint. remaining_delta_m is already commanded. Never repeat running code,
including later steps inside its branches. If pending is empty, queue one
distinct next step now when justified by current evidence and independent of
unconfirmed outcomes. If the next step needs new evidence or pending already
covers it, call python(code="KEEP"). Correct invalid pending work. Once idle,
advance or finish."""


_MOTION = """
Review the committed plan before editing. Live images show motion partway through.
remaining_delta_m is ALREADY commanded. Every new move_delta starts AFTER the
committed endpoint and adds to the displacement. Never resend work in flight.
If the current action and pending steps still match the task, or if the result
is needed to decide, reply python(code="KEEP"). Only change pending for new
evidence or add a distinct independent step. Once idle, advance or finish."""


def describe_motion(state):
    """Annotate only the planner snapshot, never the executor or its queue."""
    plan = state["plan"]
    progress = plan.get("progress") or {}
    if not plan.get("running"):
        return
    plan["review"] = (
        "Pending runs automatically. KEEP if still correct."
        if plan.get("pending")
        else "Running already. KEEP if the next step depends on its result."
    )
    if progress.get("phase") != "motion_in_progress":
        return
    samples = progress.pop("tcp_samples", [])
    pose = state["robot"]["eef_position_world_m"]
    joined = plan.get("joined_translation") or {}
    target = progress.get("target_xyz_m")
    if joined and joined.get("motion_id") != progress.get("motion_id"):
        progress.clear()
        progress["phase"] = "awaiting_current_motion_sample"
        return
    if joined.get("target") is not None:
        target = [round(v, 4) for v in joined["target"]]
        if target != progress.get("target_xyz_m"):
            progress.pop("start_xyz_m", None)
            progress["sample_before_extension"] = True
        plan["joined_translation"] = {**joined, "target": target}
    if target is None:
        return
    progress["target_xyz_m"] = target
    progress["remaining_delta_m"] = [round(t - x, 4) for t, x in zip(target, pose)]
    progress["distance_to_target_m"] = round(math.dist(target, pose), 4)
    if len(samples) > 1:
        end = samples[-1][0]
        dt = (end - samples[0][0]) / 1e9
        if dt > 0:
            progress["recent_xyz_m"] = [
                [round(v, 4) for v in xyz] for _, xyz in samples
            ]
            progress["sample_span_s"] = round(dt, 3)
            progress["mean_velocity_m_s"] = [
                round((b - a) / dt, 4) for a, b in zip(samples[0][1], samples[-1][1])
            ]


def review_request(state, profile=PROFILES["U"], *, motion_owners=None):
    """Put the decision question next to the task, after the live state."""
    plan = state["plan"]
    if not plan.get("running"):
        return
    progress = plan.get("progress", {})
    target = progress.get("target_xyz_m")
    if profile.queue_prompt and (plan.get("stopping") or plan.get("interruption")):
        return
    if profile.pause_preparing and not (profile.queue_lookahead or profile.route_by_queue):
        action = plan.get("current_action") or {}
        mid = progress.get("motion_id")
        if motion_owners is not None and mid is not None and action and progress.get("phase") == "motion_in_progress":
            motion_owners.setdefault(mid, (action.get("cell"), action.get("call")))
    if profile.queue_lookahead or profile.route_by_queue:
        action = plan.get("current_action") or {}
        active = action.get("tool", "statement")
        mid = progress.get("motion_id")
        # The video sample can still show a previous action at a cell boundary.
        # Only annotate the planner copy. Never change dispatch or queue policy.
        if profile.pause_preparing and progress.get("phase") != "motion_in_progress":
            mid = None
        if motion_owners is not None and mid is not None and action:
            owner = (action.get("cell"), action.get("call"))
            if motion_owners.setdefault(mid, owner) != owner:
                plan["progress"] = progress = {"phase": "awaiting_current_motion_sample"}
                target = None
        if profile.route_by_queue:
            ready = not plan.get("pending") and progress.get("phase") == "motion_in_progress"
            review_request(state, PROFILES["V" if ready else "U"])
            return
        if not plan.get("pending") and progress.get("phase") == "motion_in_progress" and target:
            note = (
                f"Already executing {active}. Never reissue it. "
                f"Arrival at {target} m is already commanded. Pending is empty. "
                "Plan only the first distinct action AFTER the whole running statement. "
                "Use the committed endpoint as the starting point. If it requires "
                'new evidence, use python(code="KEEP").'
            )
        else:
            reason = (
                "Pending runs automatically. Preserve the queue if valid."
                if plan.get("pending")
                else "Pending is empty. Wait for current feedback before planning."
            )
            state["task"] = (
                "Review the ongoing execution of this goal: " + state.get("task", "")
                + '\nIf no correction is necessary, call python(code="KEEP") only.'
            )
            note = (
                f"Already executing {active}. Never repeat it. {reason} "
                'Unless new evidence invalidates the plan, submit only python(code="KEEP").'
            )
        plan.pop("review", None)
        state["update_request"] = note
        return
    note = "LIVE PLAN REVIEW. This is a snapshot during execution."
    if target:
        note += f" Already moving to {target} m. That endpoint is already covered."
    if plan.get("pending"):
        note += " Next steps are already queued. Preserve them unless new evidence invalidates them."
    elif (
        profile.queue_prompt
        and target
        and progress.get("phase") == "motion_in_progress"
    ):
        note += " The next slot is empty. Queue one distinct independent step now if justified after arrival."
    else:
        note += " Queue a distinct next step only if it is already justified."
    state["update_request"] = (
        note
        + " If nothing changed or the action needs to finish first, submit only the Python comment # KEEP. Repeating the action will execute it twice."
    )
    state["task"] = (
        "Review the ongoing execution of this goal: "
        + state.get("task", "")
        + "\nThis is an IN-FLIGHT CHECK, not a new task. If execution is normal, "
        "the correct code is exactly: # KEEP"
    )
    if profile.queue_prompt:
        state["task"] += (
            "\nEnd the response immediately after # KEEP. If editing, omit that line."
        )
