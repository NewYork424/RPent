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

"""Single-writer plan with one sequential code-policy consumer."""

import ast
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rpent import experiment_metrics as metrics
from rpent.code_policy.feedback import validate_python_syntax

INSTRUCTIONS = """You edit one live plan while the host executes it one top-level statement at a time.
READ ONLY: prior cells and receipts, state.plan.recent_read_only (copies of
recent attempted statements), and state.plan.running (already claimed).
Inside an if or loop, current_action is the active tool call and
completed_actions are actual receipts in the running statement. Its remaining
branches execute automatically when their conditions hold. Never queue those
calls again. The running source alone does not prove a call ran.
Only state.plan.pending is editable. It will run automatically. Never
resubmit history, the running action, or an unchanged queued step.
Plan from the expected END of running, never from an intermediate live TCP.
A visual move_pose includes localization AND motion to the resolved point
plus its offset. During locating_target, the endpoint is unknown. If the
next step needs it, return python(code="KEEP"). Never compute another
descent from the current height. During motion, target_xyz_m is the planned
endpoint. It does not confirm arrival. Use the actual receipt for that.
Changing the query wording or nudging the offset of the same approach is
not a new step without fresh evidence. If the current approach must finish
before you can judge the grasp point, output python(code="KEEP").
When planning ahead, start directly with the next statement, omitting the
running assignment even if its variable is used in the new code.
Plan to the next evidence boundary. During final approach, queue the close
only when its grasp point is justified. During closing, never repeat close.
For closing check result.ok and result.object_detected. For opening check result.ok.
Wait for confirmed contact and visual alignment before lifting. During lift,
inspect whether the object actually rises with the fingers. gOBJ=2 alone
cannot prove retention. Never queue a transfer before seeing the object
clear the surface and follow the gripper. If it stays on the table, skip
the trip to the destination. Reobserve and locate the object again before
retrying; do not replay a failed grasp or probe lower. If uncertain, KEEP
while running. Once idle, inspect fresh evidence or report stuck.
Prepare independent pairs such as release then vertical retreat once
placement is supported. A failed receipt discards the remaining queue.
During motion_in_progress ONLY, if fresh images clearly show a displaced target,
blocked path or lost payload, override KEEP with a first line # INTERRUPT moved,
# INTERRUPT blocked or # INTERRUPT lost. Optionally put proposed replacement
Python below it. Never interrupt ordinary progress or unchanged targets.
The host binds the request to this motion, stops it, discards the entire old
tail and resets Python. Replacement is a draft only. After confirmed stop
inspect fresh images and measured TCP. Resubmit corrected code with NEW
variables, never repeat a relative move. For a single fresh visual approach
draft only, # CONFIRM accepts it after review. KEEP never authorizes a draft.
Choose one update:
1. If the pending plan needs correction, submit only the corrected future code.
   To cancel all pending statements submit # CLEAR followed by a newline and pass.
2. One justified queued action is enough. Prefer KEEP when pending already
   covers the next step. If the next distinct step is also justified, use
   # APPEND followed by a newline and only that new step. Do not pad the queue.
   A revised descent distance replaces the pending descent, never adds to it.
   Once descending, wait for the receipt and fresh evidence before planning
   any further descent. If placement is supported, queue release then retreat.
3. If nothing new is justified or you need the result or next image, output
   exactly python(code="KEEP"). No explanation. KEEP leaves the plan unchanged.
Once idle, use the latest receipts to advance the task or finish."""


QUEUE_REVIEW = (
    "Running and pending execute automatically. One pending action is enough. "
    "KEEP if it covers the next step. Only # APPEND a distinct justified step. "
    "Never append another descent to adjust a queued distance. "
    "For a clear disturbance during motion, use # INTERRUPT."
)


LIFT_REVIEW = """The upward lift is already running. Review the live agentview first: look at the source on the tabletop below the fingers. If the object is still visible there, or the fingers look empty, reply python(code="KEEP") while lifting, or cancel a queued transfer with # CLEAR followed by newline and pass. Never repeat the lift. Contact feedback is not proof of carrying. Queue the destination only if the object itself is visibly raised between the fingers.
"""


def queue_preface(boundary):
    """Use a short review prompt at a grasp boundary or with queued work."""
    if boundary.get("interruption"):
        return "Stopped. Inspect live images. Fresh namespace. Submit new code or # CONFIRM for a valid standalone visual approach draft. Never repeat interrupted displacement."
    if boundary.get("check_retention"):
        return LIFT_REVIEW
    if boundary["running"] and boundary["pending"]:
        if len(boundary["pending"]) >= 2:
            return '\nReview for changes only. If queued actions remain correct, output python(code="KEEP").\n'
        return "\n" + QUEUE_REVIEW + "\n"
    return ""


def planner_view(boundary, history, execution):
    """Describe immutable context and the editable suffix without changing the plan."""
    view = {
        **boundary,
        "recent_read_only": [
            {"cell": record["cell"], "code": record["code"]} for record in history[-3:]
        ],
        "editable": "pending",
    }
    view["pending_statements"] = len(boundary["pending"])
    # Only actual calls count: a guarded Python statement may do nothing.
    for record in reversed(history):
        last = next(
            (
                c
                for c in reversed(record.get("calls", []))
                if c.get("tool") in {"set_gripper", "open_gripper", "close_gripper"}
            ),
            None,
        )
        if last is not None:
            data = last.get("result") or {}
            receipt = data.get("result") or {}
            raw = (data.get("state") or {}).get("raw_base_state") or {}
            view["last_gripper_action"] = {
                "cell": record["cell"],
                "ok": receipt.get("ok"),
                "object_detected": receipt.get("object_detected"),
                "xyz": raw.get("tcp_pose", [])[:3],
                "position": (receipt.get("gripper") or {}).get("position"),
            }
            break
    for action in reversed(boundary.get("completed_actions", [])):
        if "gripper_result" in action:
            view["last_gripper_action"] = action["gripper_result"]
            break
    if not boundary["running"]:
        return view

    progress = execution or {"phase": "awaiting_result"}
    view["progress"] = progress
    active = boundary.get("current_action") or {}
    if progress["phase"] == "gripper_feedback_pending" or active.get("tool") in {
        "set_gripper",
        "open_gripper",
        "close_gripper",
    }:
        view["update"] = (
            "Gripper busy. Cached sample is historical. Do not repeat the command or infer success. KEEP if the receipt is needed."
        )
        return view
    if progress["phase"] == "locating_target":
        hint = (
            "The running move already includes the approach. Endpoint unknown. "
            "KEEP if the next step needs its pose. Preserve a queued grasp. "
            "Do not add a second approach or descent."
        )
    elif progress.get("target_xyz_m") is not None:
        hint = (
            "Plan from target_xyz_m. Never reapply the remaining displacement. "
            "KEEP if you need the measured final pose."
        )
    else:
        hint = "Running has no final receipt yet. KEEP if the next step needs it."
    if (
        view.get("last_gripper_action", {}).get("object_detected")
        and progress.get("target_xyz_m")
        and progress.get("start_xyz_m")
        and progress["target_xyz_m"][2] > progress["start_xyz_m"][2]
    ):
        view["check_retention"] = True
        view["update"] = (
            "Check the lift now. Is the object following the fingers and off the surface? Only then plan transfer. If still on table cancel any pending transfer. KEEP if uncertain and no transfer is queued."
        )
        return view
    view["update"] = hint + (
        " One queued action is enough. KEEP unless a distinct next step is justified."
        if boundary["pending"]
        else " Plan ahead if independent of missing information, using the running assignment's future result."
    )
    return view


def parse(code: str) -> tuple[str, list[str]]:
    """Use the original cell syntax check. Keep compound statements intact."""
    if isinstance(code, str) and code.strip() in {"KEEP", "keep"}:
        return "keep", []
    error = validate_python_syntax(code)
    if error:
        raise ValueError(error["message"])
    tree = ast.parse(code)
    if not tree.body or (len(tree.body) == 1 and isinstance(tree.body[0], ast.Pass)):
        return ("clear" if code.lstrip().startswith("# CLEAR") else "keep"), []
    mode = "append" if code.lstrip().startswith("# APPEND") else "replace"
    return mode, [ast.unparse(node) for node in tree.body]


def _robot_calls(tree):
    calls = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "robo"
    )
    return sorted(calls, key=lambda node: (node.lineno, node.col_offset))


def _boundary_action(source: str, *, last=False):
    """Find the first or last robot call in source order, including guarded calls."""
    calls = _robot_calls(ast.parse(source))
    return calls[-1 if last else 0] if calls else None


def _literal_action(node):
    """Match concrete arguments without executing planner expressions."""
    if node is None or any(k.arg is None for k in node.keywords):
        return None
    tool = node.func.attr
    positional = {
        "move_delta": ("delta_xyz",),
        "rotate_delta": ("delta_rpy",),
        "move_pose": ("position_xyz", "target", "quaternion_xyzw", "target_yaw"),
        "set_gripper": ("open", "mode"),
    }.get(tool, ())
    if len(node.args) > len(positional):
        return None
    try:
        args = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
        for key, value in zip(positional, node.args):
            if key in args:
                return None
            args[key] = ast.literal_eval(value)
    except (TypeError, ValueError, RecursionError):
        return None
    return tool, args


def same_call(left: str, right: str, active=None, *, append=False) -> bool:
    """Detect a replay of the claimed statement or its active inner call."""
    candidate = _boundary_action(right)
    if candidate is None:
        return False
    original = _boundary_action(left, last=append)
    if original is not None and ast.dump(original) == ast.dump(candidate):
        return True
    key = _literal_action(candidate)
    if key is None:
        return False
    return key == _literal_action(original) or (
        active is not None and key == (active["tool"], active["arguments"])
    )


def _descent(action):
    """Return the downward travel for a near-vertical literal translation."""
    if not action or action[0] != "move_delta":
        return None
    xyz = action[1].get("delta_xyz")
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
        return None
    if not all(type(v) in (float, int) and math.isfinite(v) for v in xyz):
        return None
    x, y, z = xyz
    if z < 0 and math.hypot(x, y) <= min(0.002, -0.1 * z):
        return -z
    return None


def _repeated_descent(running, active, tail):
    """Compare consecutive proposed descents, keeping mutually exclusive paths apart."""
    previous = None
    if active:
        previous = (active["tool"], active["arguments"])
    elif running:
        previous = _literal_action(_boundary_action(running, last=True))

    def scan(statements, prior):
        for stmt in statements:
            if isinstance(stmt, ast.If):
                yes, conflict = scan(stmt.body, prior)
                if conflict:
                    return prior, conflict
                no, conflict = scan(stmt.orelse, prior)
                if conflict:
                    return prior, conflict
                prior = yes | no
                continue
            for call in _robot_calls(stmt):
                if call.func.attr not in {
                    "move_delta",
                    "move_pose",
                    "rotate_delta",
                    "set_gripper",
                    "open_gripper",
                    "close_gripper",
                }:
                    continue
                distance = _descent(_literal_action(call))
                if distance is not None:
                    for before in prior:
                        if (
                            before is not None
                            and math.isclose(before, distance, rel_tol=0.2)
                            and round(abs(before - distance), 9) <= 0.010
                        ):
                            return prior, (before, distance)
                prior = {distance}
        return prior, None

    statements = ast.parse("\n".join(line for _, line in tail)).body
    _, duplicate = scan(statements, {_descent(previous)})
    return duplicate


def _confirmable(code):
    """Only a standalone literal visual move can be confirmed without rewriting."""
    nodes = ast.parse(code).body
    if len(nodes) != 1 or not isinstance(nodes[0], (ast.Expr, ast.Assign)):
        return False
    node = nodes[0]
    if isinstance(node, ast.Assign) and (
        len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name)
    ):
        return False
    call = _boundary_action(code)
    if (
        call is None
        or not isinstance(node.value, ast.Call)
        or ast.dump(node.value) != ast.dump(call)
    ):
        return False
    key = _literal_action(call)
    return bool(
        key
        and key[0] == "move_pose"
        and set(key[1]) == {"target"}
        and isinstance(key[1]["target"], dict)
    )


def failed(call: dict) -> bool:
    data = call.get("result") or {}
    receipt = data.get("result") or data
    return bool(
        call.get("error")
        or data.get("error")
        or receipt.get("error")
        or receipt.get("ok") is False
        or receipt.get("command_completed") is False
        or receipt.get("target_reached") is False
        or receipt.get("aborted")
        or receipt.get("interrupted")
    )


class ContinuousPlan:
    """Serialize claim and edit, leaving capture, inference and motion concurrent."""

    def __init__(
        self,
        toolkit: Any,
        root: Path,
        stop: threading.Event,
        limit: int,
        deadline: float | None,
    ):
        self.toolkit = toolkit
        self.root = root
        self.stop = stop
        self.limit = limit
        self.deadline = deadline
        self.cv = threading.Condition()
        self.pending = []
        self.running = None
        self.version = 0
        self.history = []
        self.message = ""
        self.error = None
        self.verdict = None
        self.closed = False
        self.drain = False
        self.tracking = getattr(
            getattr(toolkit, "underlying_toolkit", None), "tracking", None
        )
        self.current_action = None
        self.completed_actions = []
        self.frames = getattr(
            getattr(toolkit, "underlying_toolkit", None), "state", None
        )
        if hasattr(self.frames, "start_frames"):
            self.frames.start_frames()
        if hasattr(toolkit, "set_act_step_hooks"):
            toolkit.set_act_step_hooks(on_act_started=self._act_started)
            toolkit.set_act_completed_hook(self._act_completed)
        self._observe = getattr(
            getattr(toolkit, "underlying_toolkit", None), "planner_observation", None
        )
        self._camera = ThreadPoolExecutor(1, thread_name_prefix="idle-frame")
        self._idle_frame = None
        self._stopping = None
        self._review = None
        self._review_frame = None
        self._interrupt = getattr(
            getattr(toolkit, "underlying_toolkit", None), "interrupt_motion", None
        )
        self.thread = threading.Thread(target=self._run, name="plan-executor")
        self.thread.start()

    def observation(self, version):
        """Overlap a fresh post-action capture with an outstanding planner request."""
        with self.cv:
            idle, self._idle_frame = self._idle_frame, None
        if idle is not None:
            v, started, future = idle
            if v == version:
                result = future.result()
                age = time.monotonic() - started
                if age <= 0.45:
                    metrics.log("idle_frame_hit", version=v, age_s=age)
                    return result
            metrics.log("idle_frame_expired", version=v)
        result = self._camera.submit(self._observe).result()
        with self.cv:
            if (
                self._review
                and self.version == version
                and not result.is_error
                and not result.execution_uncertain
                and result.images
                and result.data.get("state", {})
                .get("robot", {})
                .get("eef_position_world_m")
            ):
                self._review_frame = version
        return result

    def _request_interrupt(self, turn, code, progress):
        header, _, draft = code.strip().partition("\n")
        if header.strip() not in {
            "# INTERRUPT",
            "# INTERRUPT moved",
            "# INTERRUPT blocked",
            "# INTERRUPT lost",
        }:
            return "invalid"
        action = self.current_action
        motion_id = progress.get("motion_id")
        if (
            not action
            or action["tool"] not in ("move_delta", "move_pose")
            or progress.get("phase") != "motion_in_progress"
            or type(motion_id) is not int
            or not callable(self._interrupt)
            or not hasattr(self.toolkit, "interrupt_cell_for_replan")
        ):
            return "stale"
        if draft.strip():
            _, lines = parse(draft)
            if not lines:
                return "invalid"
            if same_call(self.running, draft, action):
                visual = action["arguments"].get("target")
                if header.strip() in ("# INTERRUPT blocked", "# INTERRUPT lost"):
                    draft = ""
                elif not (visual and header.strip() == "# INTERRUPT moved"):
                    return "keep"
        # The native side checks the motion ID again under its motion lock.
        # Hold the execution boundary until the stop RPC is acknowledged.
        self._stopping = {
            "motion_id": motion_id,
            "cell": action["cell"],
            "call": action["call"],
            "reason": header.strip(),
            "draft": draft.strip(),
            "action": action,
            "target": progress.get("target_xyz_m"),
        }
        try:
            ack = self._interrupt(motion_id)
            if ack.get("motion_id") != motion_id or type(ack.get("ok")) is not bool:
                raise RuntimeError("Invalid planner stop acknowledgement")
        except Exception:
            self.pending.clear()
            self._save("stop_uncertain")
            raise
        if not ack["ok"]:
            self._stopping = None
            return "stale"
        self.pending.clear()
        self._save("interrupt")
        metrics.log("planner_interrupt", turn=turn, motion_id=motion_id)
        return "interrupt"

    def _act_started(self, context, _images):
        with self.cv:
            if self._stopping:
                raise RuntimeError("Frozen cell after planner interrupt")
            if self.closed or not self.running:
                return
            self.current_action = {
                k: context[k] for k in ("cell", "call", "tool", "arguments")
            }
            self.version += 1
            metrics.log(
                "primitive_started", version=self.version, **self.current_action
            )

    def _act_completed(self, entry, _images):
        with self.cv:
            if self.closed or not self.running:
                return
            data = entry.get("result") or {}
            receipt = data.get("result") or {}
            if self._stopping:
                # End even an unguarded multi-call cell before returning control
                # to its Python process. Only a verified receipt permits replan.
                self._stopping["cancelled"] = self.toolkit.interrupt_cell_for_replan(
                    "Planner requested stop", cell=self._stopping["cell"]
                )
            action = {k: entry[k] for k in ("cell", "call", "tool")}
            action["ok"] = not failed(entry)
            if entry["tool"] in {"set_gripper", "close_gripper", "open_gripper"}:
                raw = (data.get("state") or {}).get("raw_base_state") or {}
                action["gripper_result"] = {
                    "cell": entry["cell"],
                    "ok": receipt.get("ok"),
                    "object_detected": receipt.get("object_detected"),
                    "open": receipt.get("target_gripper_open", raw.get("gripper_open")),
                    "xyz": list(raw.get("tcp_pose", []))[:3],
                    "position": (receipt.get("gripper") or {}).get("position"),
                }
            self.completed_actions.append(action)
            self.current_action = None
            self.version += 1
            metrics.log("primitive_completed", version=self.version, **action)

    def _save(self, event: str):
        self.version += 1
        if self.tracking is not None:
            self.tracking.update(
                event, self.running, [x[1] for x in self.pending], self.closed
            )
        lines = [r["code"] for r in self.history]
        if self.running:
            lines.append(self.running)
        lines.extend(x[1] for x in self.pending)
        path = self.root / "plan.py"
        temp = path.with_suffix(".tmp")
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temp.replace(path)
        with (self.root / "plan.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        time=time.time(),
                        event=event,
                        completed=len(self.history),
                        **self._view(),
                    )
                )
                + "\n"
            )

    def _view(self):
        return {
            "version": self.version,
            "running": self.running,
            "current_action": self.current_action,
            "completed_actions": list(self.completed_actions),
            "pending": [x[1] for x in self.pending],
            "feedback": self.message,
            **({"interruption": self._review} if self._review else {}),
            **({"stopping": True} if self._stopping else {}),
        }

    def snapshot(self):
        """Freeze progress before requesting a new camera sample."""
        with self.cv:
            return self._view(), list(self.history)

    def submit(self, version: int, turn: int, code: str, *, progress=None) -> str:
        """Accept only updates generated against the current execution boundary."""
        with self.cv:
            if version != self.version or self.closed or self.stop.is_set():
                metrics.log(
                    "plan_stale",
                    turn=turn,
                    submitted=version,
                    current=self.version,
                    empty=not self.pending,
                )
                return "stale"
            if self._stopping:
                return "stopping"
            if self._review and version != self._review_frame:
                return "awaiting_observation"
            try:
                directive = code.strip()
                if directive.startswith("# INTERRUPT"):
                    return self._request_interrupt(turn, code, progress or {})
                if directive.startswith("# CONFIRM"):
                    if directive != "# CONFIRM" or not self._review:
                        return "invalid"
                    code = self._review["draft"]
                    if not _confirmable(code):
                        return "invalid"
                mode, lines = parse(code)
                if mode == "keep":
                    return mode
                if (
                    self.running
                    and lines
                    and same_call(self.running, "\n".join(lines), self.current_action)
                ):
                    # Never splice a guarded block. Preserve the existing queue
                    # unless an entire, identical leading statement can be skipped.
                    if len(lines) == 1 or self.running != lines[0]:
                        return "keep"
                    lines = lines[1:]
                    if same_call(self.running, "\n".join(lines), self.current_action):
                        return "keep"
                if (
                    mode == "append"
                    and self.pending
                    and lines
                    and same_call(self.pending[-1][1], "\n".join(lines), append=True)
                ):
                    return "keep"
                tail = (self.pending if mode == "append" else []) + [
                    (turn, line) for line in lines
                ]
                if lines and (
                    pair := _repeated_descent(self.running, self.current_action, tail)
                ):
                    metrics.log(
                        "duplicate_descent",
                        turn=turn,
                        mode=mode,
                        first_m=pair[0],
                        second_m=pair[1],
                    )
                    self.message = (
                        "Similar consecutive descents rejected. Queue unchanged. "
                        "KEEP or submit only a distinct next step. For another descent, "
                        "wait for completion and reobserve."
                    )
                    return "keep"
                if lines and [line for _, line in tail] == [
                    line for _, line in self.pending
                ]:
                    return "keep"
            except (SyntaxError, ValueError, OverflowError, RecursionError) as exc:
                self.message = str(exc)
                return "invalid"
            if self._review and lines:
                prev = self._review["action"]
                if not prev["arguments"].get("target") and same_call(
                    "pass", code, prev
                ):
                    return "keep"
                self._review = None
            self.pending = tail
            self.message = ""
            self._save(mode)
            self.cv.notify()
            return mode

    def _run(self):
        try:
            while True:
                with self.cv:
                    waiting = time.monotonic()
                    self.cv.wait_for(lambda: self.pending or self.closed or self.drain)
                    if self.closed or self.stop.is_set() or not self.pending:
                        return
                    if self.deadline and time.monotonic() >= self.deadline:
                        raise TimeoutError("Planner deadline reached")
                    turn, self.running = self.pending.pop(0)
                    metrics.log(
                        "queue_claim",
                        turn=turn,
                        cell=len(self.history) + 1,
                        remaining=len(self.pending),
                        wait_s=time.monotonic() - waiting,
                    )
                    self._save("claim")
                metrics.executing_turn = turn
                result = self.toolkit.execute_tool("python", {"code": self.running})
                meta = self.toolkit.last_cell_result or result.data
                calls = self.toolkit.last_cell_calls
                with self.cv:
                    n = len(self.history) + 1
                    self.history.append(
                        {
                            "cell": n,
                            "cell_id": f"cell_{n:06d}",
                            "planner_turn": turn,
                            "code": self.running,
                            "calls": calls,
                            "primitive_call_count": len(calls),
                            "exception": meta.get("exception"),
                            "interrupted": bool(meta.get("interrupted")),
                            "timed_out": bool(meta.get("timed_out")),
                            "namespace_reset": bool(meta.get("namespace_reset")),
                            "elapsed_s": meta.get("elapsed_s", 0.0),
                        }
                    )
                    self.running = None
                    self.current_action = None
                    self.completed_actions = []
                    if self._stopping:
                        request = self._stopping
                        last = calls[-1] if calls else {}
                        receipt = (last.get("result") or {}).get("result") or {}
                        if (
                            not request.get("cancelled")
                            or not meta.get("observer_interrupted")
                            or result.execution_uncertain
                            or meta.get("timed_out")
                            or self.stop.is_set()
                            or self.closed
                            or last.get("cell") != request["cell"]
                            or last.get("call") != request["call"]
                            or receipt.get("motion_id") != request["motion_id"]
                            or receipt.get("status") != "planner_stopped"
                            or receipt.get("stationary") is not True
                            or not receipt.get("aborted")
                        ):
                            raise RuntimeError(
                                f"Planner stop unconfirmed: {receipt.get('error') or meta.get('exception')}"
                            )
                        self._stopping = None
                        self.pending.clear()
                        self._review_frame = None
                        self._review = request
                        self.message = "Stop confirmed. Python reset. Check the new scene and measured TCP before submitting a fresh plan. Draft is NOT queued."
                        self.closed = n >= self.limit
                        self._save("stopped")
                        metrics.log("planner_stopped", motion_id=request["motion_id"])
                        self.cv.notify_all()
                        if self.closed:
                            return
                        continue
                    if (
                        result.execution_uncertain
                        or meta.get("interrupted")
                        or meta.get("timed_out")
                        or meta.get("namespace_reset")
                    ):
                        detail = next(
                            (
                                (c.get("result") or {}).get("error")
                                for c in calls
                                if (c.get("result") or {}).get("error")
                            ),
                            None,
                        )
                        raise RuntimeError(
                            f"Execution uncertain or interrupted: {detail or meta.get('exception')}"
                        )
                    if self.toolkit.finish_result:
                        self.verdict = self.toolkit.finish_result
                        self.closed = True
                    elif (
                        result.is_error
                        or meta.get("exception")
                        or any(failed(c) for c in calls)
                    ):
                        self.pending.clear()
                        self.message = (
                            "Statement failed. Tail discarded. Check measured state."
                        )
                    if n >= self.limit:
                        self.closed = True
                    self._save("result")
                    # Never replay old motion. Prepare a new live observation
                    # when the queue drains, while the old inference finishes.
                    if (
                        self._observe
                        and not self.pending
                        and not self.closed
                        and not self.drain
                        and calls
                        and not result.is_error
                        and not meta.get("exception")
                        and not any(failed(c) for c in calls)
                    ):
                        self._idle_frame = (
                            self.version,
                            time.monotonic(),
                            self._camera.submit(self._observe),
                        )
                    self.cv.notify_all()
                    if self.closed:
                        return
        except Exception as exc:
            with self.cv:
                self.error = str(exc)
                self.closed = True
                self.pending.clear()
                self._save("fault")

    def complete_budget(self) -> None:
        """Let the final accepted statements finish before normal budget shutdown."""
        with self.cv:
            self.drain = True
            self.cv.notify()
        self.thread.join(
            None if self.deadline is None else max(0, self.deadline - time.monotonic())
        )

    def close(self) -> None:
        """Discard unclaimed code and drain the sole consumer."""
        with self.cv:
            self.closed = True
            self.pending.clear()
            self.cv.notify()
        if self.running:
            self.toolkit.cancel_active_and_wait()
        self.thread.join()
        self._camera.shutdown(wait=True, cancel_futures=True)
        try:
            if hasattr(self.toolkit, "set_act_step_hooks"):
                self.toolkit.set_act_step_hooks()
                self.toolkit.set_act_completed_hook(None)
            self._save("closed")
            if self.tracking is not None:
                self.tracking.close()
        finally:
            if hasattr(self.frames, "close_frames"):
                try:
                    self.frames.close_frames()
                except Exception as exc:
                    self.error = f"{self.error or ''} PNG archive failed: {exc}".strip()
