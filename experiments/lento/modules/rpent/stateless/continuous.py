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
from rpent.stateless.ablation import PROFILES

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
    "KEEP if it covers the next step. Otherwise write the full corrected future plan. "
    "Never append another descent to adjust a queued distance. "
    "For a clear disturbance during motion, use INTERRUPT."
)


LIFT_REVIEW = """The upward lift is already running. Review the live agentview first: look at the source on the tabletop below the fingers. If the object is still visible there, or the fingers look empty, reply python(code="KEEP") while lifting, or cancel a queued transfer with pass. Never repeat the lift. Contact feedback is not proof of carrying. Queue the destination only if the object itself is visibly raised between the fingers.
"""


def queue_preface(boundary, profile=PROFILES["I"]):
    """Use a short review prompt at a grasp boundary or with queued work."""
    if boundary.get("stopping") and boundary.get("progress",{}).get("phase")=="braking":
        return "Braking now. Plan the next one or two actions from the live images and measured TCP in a fresh namespace. They start only after confirmed stop. Do not repeat the aborted displacement. KEEP if uncertain."
    if boundary.get("interruption"):
        return "Stopped. Inspect live images. Fresh namespace. Submit new code after review. Never repeat interrupted displacement."
    if not profile.specialized:
        return ""
    if boundary.get("check_retention"):
        return LIFT_REVIEW
    if boundary["running"] and boundary["pending"]:
        if len(boundary["pending"]) >= 2:
            return '\nReview for changes only. If queued actions remain correct, output python(code="KEEP").\n'
        return "\n" + QUEUE_REVIEW + "\n"
    return ""


_GRIPPER_TOOLS = {"set_gripper", "close_gripper", "open_gripper"}


def _gripper_record(entry, cell):
    """Measured TCP in base meters at the gripper receipt, not the current pose."""
    data = entry.get("result") or {}
    receipt = data.get("result") or {}
    raw = (data.get("state") or {}).get("raw_base_state") or {}
    return {
        "cell": cell,
        "ok": receipt.get("ok"),
        "object_detected": receipt.get("object_detected"),
        "open": receipt.get("target_gripper_open", raw.get("gripper_open")),
        "xyz": list(raw.get("tcp_pose", []))[:3],
        "position": (receipt.get("gripper") or {}).get("position"),
    }


def _last_gripper_action(boundary, history):
    # A compound statement can have completed a call before the cell ends.
    for action in reversed(boundary.get("completed_actions", [])):
        if "gripper_result" in action:
            return action["gripper_result"]
    for record in reversed(history):
        for entry in reversed(record.get("calls", [])):
            if entry.get("tool") in _GRIPPER_TOOLS:
                return _gripper_record(entry, record["cell"])
    return None


def planner_view(boundary, history, execution, profile=PROFILES["I"]):
    """Describe immutable context and the editable suffix without changing the plan."""
    if not profile.progress:
        return {
            key: value
            for key, value in boundary.items()
            if key not in {"current_action", "completed_actions"}
        }
    view = {
        **boundary,
        "recent_read_only": [
            {"cell": record["cell"], "code": record["code"]} for record in history[-3:]
        ],
        "editable": "pending",
    }
    view["pending_statements"] = len(boundary["pending"])
    if profile.gripper_memory or profile.specialized:
        last = _last_gripper_action(boundary, history)
        if last is not None:
            view["last_gripper_action"] = last
    if not profile.specialized:
        if boundary["running"]:
            view["progress"] = execution or {"phase": "awaiting_result"}
        return view
    if not boundary["running"]:
        return view
    progress = execution or {"phase": "awaiting_result"}
    view["progress"] = progress
    if progress.get("phase")=="braking" and boundary.get("stopping"):
        view["feedback"]="Braking. Propose fresh post-stop code now. Execution waits for confirmation."
        view["pending"]=[]
        view["pending_statements"]=0
        return view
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
    if profile.replay_feedback and active.get("tool") == "move_pose":
        view["update"] = hint + (
            " The visual approach is committed. Do not copy the running assignment or change its offset. "
            'Return python(code="KEEP") while waiting for evidence or if pending is sufficient. '
            "Otherwise start directly with the next distinct step guarded by the receipt. "
            "For clear disturbance during motion use INTERRUPT."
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
        "move_delta": ("dxyz",),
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


def hover_replay(active, source):
    """Compare literal same-view approaches only while their target is in flight."""
    if not active or active.get("tool") != "move_pose":
        return None
    candidate = _literal_action(_boundary_action(source))
    if not candidate or candidate[0] != "move_pose":
        return None
    before, after = active["arguments"], candidate[1]
    if set(before) != {"target"} or set(after) != {"target"}:
        return None
    a, b = before["target"], after["target"]
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    if not a.get("query") or a.get("query") != b.get("query"):
        return None
    for field, default in (("camera", "agentview"), ("intent", "locate")):
        if a.get(field, default) != b.get(field, default):
            return None
    offsets = []
    for target in (a, b):
        if set(target) - {"query", "camera", "intent", "offset_xyz"}:
            return None
        xyz = target.get("offset_xyz")
        if (
            not isinstance(xyz, (list, tuple))
            or len(xyz) != 3
            or not all(type(x) in (int, float) and math.isfinite(x) for x in xyz)
        ):
            return None
        offsets.append(xyz)
    first, second = offsets
    if tuple(first[:2]) != tuple(second[:2]) or min(first[2], second[2]) < 0.06:
        return None
    change = abs(second[2] - first[2])
    if 0 < change <= 0.015 + 1e-9:
        return change
    return None


def _translation(action):
    """Read a concrete displacement without evaluating planner expressions."""
    if not action or action[0] != "move_delta":
        return None
    xyz = action[1].get("dxyz")
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
        return None
    if not all(type(v) in (float, int) and math.isfinite(v) for v in xyz):
        return None
    return xyz


def translation_similarity(previous, candidate, *, fine_adjustment_m=0.0):
    """Compare base-frame move_delta calls only, with no motion or model RPC."""
    a, b = _translation(previous), _translation(candidate)
    if a is None or b is None:
        return None
    u, v = math.hypot(*a), math.hypot(*b)
    if not (0 < u < math.inf and 0 < v < math.inf):
        return None
    if v <= fine_adjustment_m:
        return None
    cosine = sum((x / u) * (y / v) for x, y in zip(a, b))
    ratio = min(u, v) / max(u, v)
    return {
        "before": list(a),
        "after": list(b),
        "cosine": cosine,
        "ratio": ratio,
        "similar": cosine >= 0.99 and ratio >= 0.80 - 1e-12,
    }


def compare_update(
    running, active, completed, pending, mode, source, *, fine_adjustment_m=0.0
):
    """The predecessor of an append is the queue tail, not a replaced action."""
    origin = "running"
    if mode == "append" and pending:
        prior = _literal_action(_boundary_action("\n".join(pending), last=True))
        origin = "pending"
    elif active:
        prior = (active["tool"], active["arguments"])
    elif running and not completed:
        # Before the first tool callback, only a single unambiguous call is known.
        calls = _robot_calls(ast.parse(running))
        prior = _literal_action(calls[0]) if len(calls) == 1 else None
    else:
        return None
    if not prior or prior[0] != "move_delta":
        return None
    score = translation_similarity(
        prior,
        _literal_action(_boundary_action(source)),
        fine_adjustment_m=fine_adjustment_m,
    )
    if score is not None:
        return {"origin": origin, **score}
    return None


class _ResolvedValues(ast.NodeTransformer):
    """Fold inert Python data only. Never execute model code on the host."""

    def __init__(self, known):
        self.known = known

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.known:
            return ast.parse(repr(self.known[node.id]), mode="eval").body
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        try:
            a, b = ast.literal_eval(node.left), ast.literal_eval(node.right)
            if type(a) not in (float, int) or type(b) not in (float, int):
                return node
            if not math.isfinite(a) or not math.isfinite(b):
                return node
            if isinstance(node.op, ast.Add):
                value = a + b
            elif isinstance(node.op, ast.Sub):
                value = a - b
            elif isinstance(node.op, ast.Mult):
                value = a * b
            elif isinstance(node.op, ast.Div):
                value = a / b
            else:
                return node
            return ast.Constant(value) if math.isfinite(value) else node
        except (TypeError, ValueError, ArithmeticError):
            return node


def _resolved_statement(line, known):
    stmt = _ResolvedValues(known).visit(ast.parse(line).body[0])
    while isinstance(stmt, ast.If):
        try:
            branch = stmt.body if ast.literal_eval(stmt.test) else stmt.orelse
        except (TypeError, ValueError):
            return None
        if len(branch) != 1:
            return None
        stmt = branch[0]
    return stmt


def _simple_delta(source):
    """Only a standalone literal call or a single-name receipt assignment."""
    nodes = ast.parse(source).body
    if len(nodes) != 1:
        return None
    stmt = nodes[0]
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        name = stmt.targets[0].id
    elif isinstance(stmt, ast.Expr):
        name = None
    else:
        return None
    node = _boundary_action(source)
    if (
        node is None
        or not isinstance(stmt.value, ast.Call)
        or ast.dump(stmt.value) != ast.dump(node)
    ):
        return None
    action = _literal_action(node)
    if (
        not action
        or set(action[1]) != {"dxyz"}
        or len(node.args) + len(node.keywords) != 1
    ):
        return None
    xyz = _translation(action)
    return (name, xyz) if xyz else None


def _within_update(lines, *, fine_adjustment_m=0.0):
    """Find literal adjacent replays, including inside a single conditional branch."""

    def scan(stmts, prior):
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                left, hit = scan(stmt.body, prior)
                if hit:
                    return [], hit
                right, hit = scan(stmt.orelse, prior)
                if hit:
                    return [], hit
                prior = list({repr(v): v for v in left + right}.values())
                continue
            if not isinstance(stmt, (ast.Expr, ast.Assign)):
                prior = []
                continue
            for call in _robot_calls(stmt):
                action = _literal_action(call)
                for prev in prior:
                    score = translation_similarity(
                        prev, action, fine_adjustment_m=fine_adjustment_m
                    )
                    if score and score["similar"]:
                        return [], dict(origin="proposal", **score)
                prior = [action] if action and action[0] == "move_delta" else []
        return prior, None

    return scan(ast.parse("\n".join(lines)).body, [])[1]


def _descent(action):
    """Return the downward travel for a near-vertical literal translation."""
    xyz = _translation(action)
    if xyz is None:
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
        *,
        profile=PROFILES["I"],
    ):
        self.profile = profile
        self._joined = None
        self._extend = getattr(
            getattr(toolkit, "underlying_toolkit", None), "extend_translation", None
        )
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
        self._resolve = getattr(
            getattr(toolkit, "underlying_toolkit", None), "resolve_waypoint", None
        )
        self._vision = ThreadPoolExecutor(1, thread_name_prefix="waypoint")
        self._locate_job = None
        self._bindings = {}
        self._known = {}
        self._camera = ThreadPoolExecutor(1, thread_name_prefix="idle-frame")
        self._idle_frame = None
        self._ahead = None
        self._capture_epoch = 0
        self._stopping = None
        self._review = None
        self._review_frame = None
        self._interrupt = getattr(
            getattr(toolkit, "underlying_toolkit", None), "interrupt_motion", None
        )
        self.thread = threading.Thread(target=self._run, name="plan-executor")
        self.thread.start()

    def start_capture(self):
        """Overlap the next RGB/state pair with inference. Never queue camera calls."""
        if not self.profile.parallel_capture or not self._observe:
            return
        with self.cv:
            if (
                self._ahead is not None
                or self.closed
                or self.drain
                or self.stop.is_set()
            ):
                return
            self._ahead = self._camera.submit(self._capture_next)

    def _capture_next(self):
        # A speculative read cannot release a failed-gripper interlock or change
        # the frame number being attributed to the current inference request.
        with self.cv:
            epoch = self._capture_epoch
        started = time.monotonic()
        metrics.local.speculative = True
        metrics.local.frame = None
        try:
            result = self._observe()
            return epoch, started, time.monotonic(), metrics.local.frame, result
        finally:
            metrics.local.speculative = False

    def _parallel_observation(self, version):
        with self.cv:
            future, self._ahead = self._ahead, None
        if future is None:
            return self._camera.submit(self._observe).result()
        requested = time.monotonic()
        epoch, started, finished, frame, result = future.result()
        now = time.monotonic()
        with self.cv:
            if version != self.version:
                # The loop already retries changed snapshots. Avoid a second
                # camera call whose result it would immediately discard.
                metrics.log(
                    "planner_capture",
                    frame=frame,
                    version=version,
                    reason="retry_snapshot",
                    age_s=now - started,
                    wait_s=now - requested,
                    ready=finished <= requested,
                )
                return result
            if epoch != self._capture_epoch:
                reason = "boundary"
            elif (
                self._stopping
                or self._review
                or getattr(
                    getattr(self.toolkit, "underlying_toolkit", None),
                    "_gripper_failed",
                    False,
                )
            ):
                reason = "recovery"
            elif now - started > 0.45:
                reason = "expired"
            elif result.is_error or result.execution_uncertain:
                reason = "invalid"
            else:
                reason = "hit"
        metrics.log(
            "planner_capture",
            frame=frame,
            version=version,
            reason=reason,
            age_s=now - started,
            wait_s=now - requested,
            ready=finished <= requested,
        )
        if reason == "hit":
            if frame is not None:
                metrics.planner_frame = frame
            return result
        return self._camera.submit(self._observe).result()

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
        result = (
            self._parallel_observation(version)
            if self.profile.parallel_capture
            else self._camera.submit(self._observe).result()
        )
        with self.cv:
            if (
                self.profile.otg
                and (self.profile.live_edits or version == self.version)
                and not result.is_error
                and not result.execution_uncertain
            ):
                self._try_extend(result.data.get("state", {}).get("execution"))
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

    def _try_extend(self, progress):
        """Transfer a pending motion to the controller under the queue lock."""
        if (
            not self.profile.otg
            or not self.profile.compare_translation
            or not self._extend
            or (self._joined and not self.profile.live_edits)
            or self._stopping
            or self._review
            or self.closed
            or self.stop.is_set()
            or not self.running
            or not self.pending
            or not self.current_action
            or self.current_action["tool"] != "move_delta"
            or (self.completed_actions and not self.profile.live_edits)
            or not progress
            or progress.get("phase") != "motion_in_progress"
            or type(progress.get("motion_id")) is not int
            or (self.deadline and time.monotonic() >= self.deadline)
        ):
            return
        turn, line = self.pending[0]
        if self.profile.live_edits:
            self._extend_queue(progress["motion_id"], turn, line)
            return
        a, b = _simple_delta(self.running), _simple_delta(line)
        if not a or not b or a[0] != b[0]:
            return
        first, second = a[1], b[1]
        if list(self.current_action["arguments"].get("dxyz") or []) != list(first):
            return
        # Small corrections execute separately; they must not be fused into the prior move.
        if math.hypot(*second) <= self.profile.fine_adjustment_m:
            return
        score = translation_similarity(
            ("move_delta", {"dxyz": first}), ("move_delta", {"dxyz": second})
        )
        if (
            not score
            or score["similar"]
            or score["cosine"] < 1 - 1e-12
            or min(first[2], second[2]) < 0
        ):
            return
        mid = progress["motion_id"]
        try:
            ack = self._extend(mid, first, second)
            if (
                ack.get("motion_id") != mid
                or type(ack.get("ok")) is not bool
                or (
                    ack["ok"]
                    and _translation(("move_delta", {"dxyz": ack.get("target")}))
                    is None
                )
            ):
                raise RuntimeError("Invalid extension acknowledgement")
        except Exception:
            self.pending.clear()
            self.closed = True
            self._save("extension_uncertain")
            raise
        metrics.log("otg_decision", turn=turn, first=first, second=second, **ack)
        if not ack["ok"]:
            return
        self.pending.pop(0)
        self._joined = {
            "turn": turn,
            "code": line,
            "motion_id": mid,
            "target": ack["target"],
            "segments": {
                "first": first,
                "second": second,
                "combined": [x + y for x, y in zip(first, second)],
            },
        }
        self.running += "\n" + line
        self.current_action = {
            **self.current_action,
            "arguments": {"dxyz": second},
        }
        self._save("otg_join")

    def _extend_queue(self, mid, turn, line):
        """Append a resolved motion. Never speculate through unexecuted Python."""
        first = _translation(("move_delta", self.current_action["arguments"]))
        if first is None:
            return
        known = self._known.copy()
        for active in ast.parse(self.running).body:
            # No outstanding side effects may be bypassed. The hook confirms
            # that the enclosing conditional actually entered its motion.
            while (
                isinstance(active, ast.If)
                and len(active.body) == 1
                and not active.orelse
            ):
                active = active.body[0]
            if (
                not isinstance(active, (ast.Expr, ast.Assign))
                or not isinstance(active.value, ast.Call)
                or _robot_calls(active) != [active.value]
            ):
                return
            if isinstance(active, ast.Assign):
                for dest in active.targets:
                    if not isinstance(dest, ast.Name):
                        return
                    known.pop(dest.id, None)
        stmt = _resolved_statement(line, known)
        name = None
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            name = stmt.targets[0].id
        elif not isinstance(stmt, ast.Expr):
            return
        node = stmt.value
        if not isinstance(node, ast.Call) or _robot_calls(stmt) != [node]:
            return
        if len({k.arg for k in node.keywords}) != len(node.keywords):
            return
        action = _literal_action(node)
        if not action:
            return
        tool, args = action
        if tool == "move_delta":
            if set(args) != {"dxyz"} or _translation(action) is None:
                return
        elif tool == "move_pose":
            if set(args) - {"target", "position_xyz", "quaternion_xyzw", "target_yaw"}:
                return
            if (args.get("target") is None) == (args.get("position_xyz") is None):
                return
            args = {k: v for k, v in args.items() if v is not None}
            if "target" in args:
                if not self._resolve:
                    return
                key = (mid, line)
                if self._locate_job is None or self._locate_job[0] != key:
                    if self._locate_job and not self._locate_job[1].done():
                        return
                    self._locate_job = (
                        key,
                        self._vision.submit(self._resolve, args["target"]),
                    )
                    return
                job = self._locate_job[1]
                if not job.done():
                    return
                try:
                    xyz = job.result()
                except Exception:
                    return
                if xyz is None:
                    return
                del args["target"]
                args["position_xyz"] = xyz
            if (
                _translation(("move_delta", {"dxyz": args["position_xyz"]}))
                is None
            ):
                return
        else:
            return
        if tool == "move_delta":
            score = translation_similarity(
                ("move_delta", self.current_action["arguments"]),
                action,
                fine_adjustment_m=self.profile.fine_adjustment_m,
            )
            if score and score["similar"]:
                return
        prior = self._joined or {}
        packet = dict(args, tool=tool, segment=prior.get("segment", 0))
        try:
            ack = self._extend(mid, first, packet)
            if ack.get("motion_id") != mid or type(ack.get("ok")) is not bool:
                raise RuntimeError("Invalid continuation acknowledgement")
            metrics.log("otg_decision", turn=turn, first=first, second=packet, **ack)
            if not ack["ok"]:
                return
            if (
                ack.get("segment") != packet["segment"] + 1
                or _translation(("move_delta", {"dxyz": ack.get("target")}))
                is None
            ):
                raise RuntimeError("Invalid continuation endpoint")
        except Exception:
            self.pending.clear()
            self.closed = True
            self._save("extension_uncertain")
            raise
        self.pending.pop(0)
        names = prior.get("bindings", [])
        self._joined = {
            "motion_id": mid,
            "segment": ack["segment"],
            "target": ack["target"],
            "turn": turn,
            "code": line,
            "bindings": names + ([name] if name else []),
            "segments": {
                **prior.get("segments", {"first": first}),
                **(
                    {str(ack["segment"]): args["dxyz"]}
                    if tool == "move_delta"
                    else {}
                ),
            },
        }
        self.running += "\n" + line
        self.current_action = {**self.current_action, "tool": tool, "arguments": args}
        self._save("otg_join")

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
            if not self.profile.live_edits and same_call(self.running, draft, action):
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
            self._capture_epoch += 1
            metrics.log(
                "primitive_started", version=self.version, **self.current_action
            )

    def _act_completed(self, entry, _images):
        with self.cv:
            if self.closed or not self.running:
                return
            if self._stopping:
                # End even an unguarded multi-call cell before returning control
                # to its Python process. Only a verified receipt permits replan.
                self._stopping["cancelled"] = self.toolkit.interrupt_cell_for_replan(
                    "Planner requested stop", cell=self._stopping["cell"]
                )
            action = {k: entry[k] for k in ("cell", "call", "tool")}
            action["ok"] = not failed(entry)
            if entry["tool"] in _GRIPPER_TOOLS:
                action["gripper_result"] = _gripper_record(entry, entry["cell"])
            self.completed_actions.append(action)
            self.current_action = None
            self.version += 1
            self._capture_epoch += 1
            metrics.log("primitive_completed", version=self.version, **action)

    def _save(self, event: str):
        self.version += 1
        __import__("v6").event(self,event)
        # Editing only unclaimed Python does not change the physical scene.
        if event not in {"append", "replace"}:
            self._capture_epoch += 1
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
            **({"joined_translation": self._joined} if self._joined else {}),
            **({"interruption": self._review} if self._review else {}),
            **({"stopping": True} if self._stopping else {}),
        }

    def snapshot(self):
        """Freeze progress before requesting a new camera sample."""
        with self.cv:
            return self._view(), list(self.history)

    def submit(self,version,turn,code,*,progress=None):
        import v6
        with self.cv:
            ans=v6.apply(self,version,turn,code,progress,type(self)._submit_raw,parse)
            metrics.log("v6_response",turn=turn,tag=v6.directive(code),result=ans)
            return ans

    def _submit_raw(self, version: int, turn: int, code: str, *, progress=None) -> str:
        """Edit the current unclaimed tail under the executor lock."""
        from stream_protocol import directive,registry
        label=directive(code)
        registry.log("final_tag",None,turn=turn,label=label)
        if label=="invalid" and not code.startswith(("# APPEND\n","# CLEAR\n")):
            with self.cv:
                self.message="Conflicting or malformed directive rejected. KEEP alone or action code without KEEP."
            return "invalid"
        if label=="keep":code="KEEP"
        with self.cv:
            if (
                self.profile.refresh_on_completion
                and version != self.version
                and not self.closed
                and not self.stop.is_set()
                and isinstance(code, str)
                and code.strip() in {"KEEP", "keep"}
            ):
                metrics.log(
                    "late_keep", turn=turn, submitted=version, current=self.version
                )
                return "keep"
            if self.closed or self.stop.is_set():
                return "closed" if self.profile.live_edits else "stale"
            if version < getattr(self, "_failure_floor", -1):
                metrics.log("plan_stale_failure", turn=turn, submitted=version, current=self.version)
                return "stale"
            if not self.profile.live_edits and version != self.version:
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
            if self._review and (
                self._review_frame is None or version < self._review_frame
            ):
                return "awaiting_observation"
            try:
                directive = code.strip()
                if directive.startswith("# INTERRUPT"):
                    if not self.profile.interrupt:
                        return "invalid"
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
                if self.profile.visual_dedup and lines and self.running:
                    dz = hover_replay(self.current_action, code)
                    if dz is not None:
                        # Never splice a descent calculated from the discarded height.
                        self.message = (
                            "Rejected duplicate approach. Pending unchanged. Use the running endpoint "
                            "and recompute any dependent steps after the receipt. KEEP if uncertain."
                        )
                        metrics.log("hover_replay", turn=turn, delta_m=dz, mode=mode)
                        return "keep"
                if self.profile.compare_translation and lines:
                    score = compare_update(
                        self.running,
                        self.current_action,
                        self.completed_actions,
                        [stmt for _, stmt in self.pending],
                        mode,
                        code,
                        fine_adjustment_m=self.profile.fine_adjustment_m,
                    )
                    if not score or not score["similar"]:
                        score = (
                            _within_update(
                                lines, fine_adjustment_m=self.profile.fine_adjustment_m
                            )
                            or score
                        )
                    if self._joined and not (score and score["similar"]):
                        candidate = _literal_action(_boundary_action(code))
                        for label, xyz in self._joined["segments"].items():
                            match = translation_similarity(
                                ("move_delta", {"dxyz": xyz}),
                                candidate,
                                fine_adjustment_m=self.profile.fine_adjustment_m,
                            )
                            if match and match["similar"]:
                                score = {"origin": label, **match}
                                break
                    if score:
                        metrics.log(
                            "translation_comparison",
                            turn=turn,
                            mode=mode,
                            version=version,
                            **score,
                        )
                        if score["similar"]:
                            self.message = (
                                f"Rejected {mode}: move_delta {score['after']} m resembles "
                                f"{score['origin']} move_delta {score['before']} m "
                                f"(cosine={score['cosine']:.3f}, ratio={score['ratio']:.3f}). "
                                "Queue unchanged. KEEP or submit a distinct step. "
                                "For another similar move, wait for completion and reobserve."
                            )
                            return "keep"
                if (
                    self.running
                    and lines
                    and same_call(self.running, "\n".join(lines), self.current_action)
                ):
                    metrics.log("same_call_match", turn=turn, origin="running")
                    # Never splice a guarded block. Preserve the existing queue
                    # unless an entire, identical leading statement can be skipped.
                    if len(lines) == 1 or self.running != lines[0]:
                        if self.profile.replay_feedback:
                            self.message = (
                                "Rejected replay of the active call. The host is already executing it. "
                                'Output only a distinct next step, or python(code="KEEP") if waiting for evidence.'
                            )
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
                    metrics.log("same_call_match", turn=turn, origin="pending")
                    return "keep"
                tail = (self.pending if mode == "append" else []) + [
                    (turn, line) for line in lines
                ]
                if (
                    self.profile.descent_check
                    and lines
                    and (
                        pair := _repeated_descent(
                            self.running, self.current_action, tail
                        )
                    )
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
                if (
                    not self.profile.live_edits
                    and lines
                    and [line for _, line in tail] == [line for _, line in self.pending]
                ):
                    return "keep"
            except (SyntaxError, ValueError, OverflowError, RecursionError) as exc:
                self.message = str(exc)
                return "invalid"
            if self._review and lines:
                prev = self._review["action"]
                if (
                    not self.profile.live_edits
                    and not prev["arguments"].get("target")
                    and same_call("pass", code, prev)
                ):
                    return "keep"
                self._review = None
            if self._locate_job and (not tail or self._locate_job[0][1] != tail[0][1]):
                self._locate_job[1].cancel()
                self._locate_job = None
            self.pending = tail
            self.message = ""
            self._save(mode)
            self._try_extend(progress)
            self.cv.notify()
            return mode

    def _remember_values(self, source, succeeded):
        """Only track completed, simple literal assignments across plain tool calls."""
        if not succeeded:
            self._known.clear()
            return
        for stmt in ast.parse(source).body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                name = stmt.targets[0].id
                self._known.pop(name, None)
                try:
                    value = ast.literal_eval(stmt.value)
                except (ValueError, TypeError):
                    pass
                else:
                    self._known[name] = value
                    continue
            if (
                isinstance(stmt, (ast.Expr, ast.Assign))
                and isinstance(stmt.value, ast.Call)
                and _robot_calls(stmt) == [stmt.value]
                and _literal_action(stmt.value)
            ):
                continue
            self._known.clear()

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
                # Joined statements share the actual path receipt. Bind it in
                # the sandbox before a subsequent statement reads its result.
                code = self.running
                if self._bindings:
                    code = (
                        "".join(
                            f"{key} = {value}\n"
                            for key, value in self._bindings.items()
                        )
                        + code
                    )
                    self._bindings.clear()
                result = self.toolkit.execute_tool("python", {"code": code})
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
                            **(
                                {"joined_translation": self._joined}
                                if self._joined
                                else {}
                            ),
                            "calls": calls,
                            "primitive_call_count": len(calls),
                            "exception": meta.get("exception"),
                            "interrupted": bool(meta.get("interrupted")),
                            "timed_out": bool(meta.get("timed_out")),
                            "namespace_reset": bool(meta.get("namespace_reset")),
                            "elapsed_s": meta.get("elapsed_s", 0.0),
                        }
                    )
                    if self.profile.live_edits:
                        self._remember_values(
                            self.running,
                            not (
                                self._stopping
                                or result.is_error
                                or meta.get("exception")
                                or any(failed(c) for c in calls)
                            ),
                        )
                    if self.profile.compare_translation and self.message.startswith(
                        "Rejected "
                    ):
                        self.message = ""
                    if (
                        self._joined
                        and self._joined.get("bindings")
                        and calls
                        and not self._stopping
                    ):
                        # Only plain JSON data, never source from the policy or a tool.
                        literal = repr(
                            json.loads(json.dumps(calls[-1]["result"], allow_nan=False))
                        )
                        self._bindings = dict.fromkeys(
                            self._joined["bindings"], literal
                        )
                    self._joined = None
                    self._locate_job = None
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
                        self._failure_floor = self.version + 1
                        self.pending.clear()
                        self._review_frame = None
                        self._review = request
                        self.message = "Stop confirmed. Python reset. Check the new scene and measured TCP before submitting a fresh plan. Draft is NOT queued."
                        self.closed = metrics.action_count >= self.limit
                        self._save("stopped")
                        metrics.log("planner_stopped", motion_id=request["motion_id"])
                        __import__("v6").confirmed(self,request)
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
                        self._failure_floor = self.version + 1
                        self.pending.clear()
                        self.message = (
                            "Statement failed. Tail discarded. Check measured state."
                        )
                    if metrics.action_count >= self.limit:
                        self.closed = True
                    self._save("result")
                    # Never replay old motion. Prepare a new live observation
                    # when the queue drains, while the old inference finishes.
                    if (
                        self.profile.idle_capture
                        and (
                            not self.profile.parallel_capture
                            or self.profile.refresh_on_completion
                        )
                        and self._observe
                        and not self.pending
                        and not self.closed
                        and not self.drain
                        and calls
                        and not result.is_error
                        and not meta.get("exception")
                        and not any(failed(c) for c in calls)
                    ):
                        if self.profile.refresh_on_completion:
                            # An inference that spans a receipt has already started
                            # its read. Replace it with a post-receipt pair on the
                            # same single-thread executor; never overlap camera RPCs.
                            if self._ahead is not None:
                                self._ahead.cancel()
                                self._ahead = None
                            self.start_capture()
                            metrics.log("receipt_capture", cell=n, version=self.version)
                        else:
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
        self._vision.shutdown(wait=True, cancel_futures=True)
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
