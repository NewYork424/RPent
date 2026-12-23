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

"""Single-Franka observation and grounding tools for the stateless planner."""

import ast
import base64
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from scipy.spatial.transform import Rotation

from robots.franka import perception as franka_perception
from robots.franka.flash.common import GroundingError, localize, tcp_pose, vector
from robots.franka.native.symmetry import (
    canonicalize_parallel_jaw_goal,
    rotation_within_workspace,
)
from robots.franka.runtime_config import get_robot_config_path, load_mapping
from robots.franka.toolkit import FrankaToolkit, _encode_rgb_png
from robots.franka.tools import view_env_state
from rpent import experiment_metrics as metrics
from rpent.session import StepRecord
from rpent.tools import ToolResult, iter_tools, tool

XYZ = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
Quaternion = Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]


def _not_dispatched(message: str) -> ToolResult:
    return ToolResult(data={"error": message, "motion_attempted": False})


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class VisualTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    camera: Literal["agentview", "wrist"] = "agentview"
    intent: Literal["locate", "pregrasp"] = "locate"
    offset_xyz: XYZ = Field(default_factory=lambda: [0.0, 0.0, 0.0])


def _visual_key(line):
    """Read a literal target without evaluating planner code."""
    if not line:
        return None
    try:
        calls = [
            n
            for n in ast.walk(ast.parse(line))
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "robo"
            and n.func.attr in {"move_pose", "ground"}
        ]
        if len(calls) != 1:
            return None
        call = calls[0]
        args = {k.arg: k.value for k in call.keywords}
        if call.func.attr == "move_pose":
            opts = ast.literal_eval(args["target"])
        else:
            opts = {
                name: ast.literal_eval(args[name] if name in args else call.args[i])
                for i, name in enumerate(("query", "camera", "intent"))
                if name in args or i < len(call.args)
            }
        if (
            not isinstance(opts, dict)
            or not isinstance(opts.get("query"), str)
            or not opts["query"].strip()
        ):
            return None
        return (
            opts["query"],
            str(opts.get("camera", "agentview")),
            str(opts.get("intent", "locate")),
        )
    except (ValueError, SyntaxError, KeyError, TypeError, RecursionError):
        return None


class ShadowGrounding:
    """Prefetch candidate pixels. Only execution-time depth can supply a motion target."""

    def __init__(self, env, selector):
        self.env = env
        self.selector = selector
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="molmo-shadow")
        self.active = self.next_key = self.key = self.sample = None
        self.prefetch = os.getenv("RPENT_TRACKING") == "prefetch"
        self.candidate = None
        self.generation = 0
        self.busy = False
        self.resolving = False
        self.closed = False

    def _select(self):
        key = self.active or self.next_key
        if key != self.key:
            self.key = key
            self.generation += 1
            self.sample = self.candidate = None
            metrics.log("track_target", generation=self.generation, target=key)

    def update(self, event, running, pending, closed):
        with self.lock:
            if closed:
                self.closed = True
                self.active = self.next_key = None
            else:
                if event == "claim":
                    self.active = _visual_key(running)
                elif not running:
                    self.active = None
                self.next_key = next(
                    (k for line in pending if (k := _visual_key(line))), None
                )
            self._select()

    def ticket(self):
        with self.lock:
            if self.closed or self.busy or self.resolving or not self.key:
                return None
            if self.prefetch and (self.active or self.key[1] != "agentview"):
                return None
            return self.generation, self.key, time.monotonic()

    def offer(self, ticket, frame):
        if ticket is None or "tracking_id" not in frame:
            return
        with self.lock:
            if (
                self.closed
                or self.resolving
                or ticket[0] != self.generation
                or self.busy
            ):
                return
            self.busy = True
            self.pool.submit(self._poll, ticket, frame)

    def _poll(self, ticket, frame):
        gen, key, start = ticket
        query, camera, intent = key
        seq = frame["tracking_id"]
        point = None
        error = None
        try:
            rgb = (
                frame["main_images"]
                if camera == "wrist"
                else frame["extra_view_images"][0]
            )
            result = self.selector.ground(_encode_rgb_png(rgb), query, timeout_s=2)
            if not result.found or result.point_xy is None:
                error = "not_found"
            else:
                x, y = result.point_xy
                if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
                    raise ValueError("invalid pixel")
                with self.lock:
                    if gen != self.generation or self.closed:
                        error = "superseded"
                        return
                proj = self.env.edge_call(
                    "edge.track_project", seq, camera=camera, row=int(y), col=int(x)
                )
                error = proj.get("error")
                if not error:
                    point = vector(proj["point_base"]).tolist()
        except Exception as exc:
            error = type(exc).__name__
        finally:
            with self.lock:
                stale = gen != self.generation or self.closed
                if not stale:
                    self.sample = (seq, start, point)
                    self.candidate = (
                        (rgb.copy(), int(x), int(y))
                        if self.prefetch and point is not None
                        else None
                    )
                self.busy = False
            metrics.log(
                "track_sample",
                generation=gen,
                frame_id=seq,
                xyz=point,
                error=error,
                stale=stale,
                elapsed_s=time.monotonic() - start,
            )

    def begin_read(self):
        # Only count samples already available before authoritative grounding.
        with self.lock:
            self.resolving = True
            return self.sample

    def validate_pixel(self, key, sample, image, project):
        """Reject stale pixels, changed local appearance or inconsistent fresh depth."""
        with self.lock:
            if (
                not self.prefetch
                or self.active != key
                or key[1] != "agentview"
                or sample is not self.sample
                or not self.candidate
            ):
                return None, "unavailable"
            previous, x, y = self.candidate
        _, start, point = sample
        if time.monotonic() - start > 1.25:
            return None, "expired"
        current = image()
        if (
            previous.shape != current.shape
            or min(x, y, current.shape[1] - x, current.shape[0] - y) < 32
        ):
            return None, "bounds"
        region = np.s_[y - 32 : y + 32, x - 32 : x + 32]
        diff = np.abs(previous[region].astype(np.int16) - current[region])
        if diff.reshape(8, 8, 8, 8, 3).mean(axis=(1, 3, 4)).max() > 12:
            return None, "changed"
        fresh = project(camera="third_person", row=y, col=x)
        if fresh.get("error") or fresh.get("point_base") is None:
            return None, "depth"
        xyz = vector(fresh["point_base"])
        if np.linalg.norm(xyz - point) > 0.005:
            return None, "drift"
        if time.monotonic() - start > 1.25:
            return None, "expired"
        return xyz, "hit"

    def consume(self, key, actual, decision_time, sample):
        with self.lock:
            self.resolving = False
            if key != self.active:
                return
            gen = self.generation
            self.active = None
            self._select()
        seq, start, point = sample or (None, None, None)
        metrics.log(
            "track_compare",
            generation=gen,
            frame_id=seq,
            actual=actual,
            xyz=point,
            age_s=decision_time - start if start is not None else None,
            delta_mm=float(np.linalg.norm(np.subtract(actual, point)) * 1000)
            if actual is not None and point is not None
            else None,
        )

    def close(self):
        with self.lock:
            self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)


class StatelessFrankaToolkit(FrankaToolkit):
    """Bind Lento turn boundaries to RPent step records and environment RPC."""

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        task_requirements: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._task_requirements = task_requirements or {}
        runtime = dict(runtime_kwargs)
        reference = runtime.pop("reference_image", None)
        from rpent.stateless.ablation import PROFILES

        self._native = runtime["env"].meta.get("backend") == "native_fr3"
        profile = PROFILES.get(os.getenv("RPENT_ABLATION"))
        self._state_receipts = bool(self._native and profile and profile.state_receipts)
        self._grasp_offset = vector(
            runtime["env"].meta.get("global_grasp_offset_base_m", [0, 0, 0])
        )
        self._locating = False
        self._gripper_failed = False
        self._selector = runtime.pop("stateless_grounder")
        self._workspace = load_mapping(get_robot_config_path())["workspace"]
        super().__init__(runtime_kwargs=runtime, **kwargs)
        self.tracking = None
        if (
            self._native
            and self._selector is not None
            and os.getenv("RPENT_CONTINUOUS_PLANNER") == "1"
            and os.getenv("RPENT_TRACKING") in {"shadow", "prefetch"}
            and os.getenv("RPENT_IMAGE_SOCKET")
        ):
            self.tracking = ShadowGrounding(self._primitives.env, self._selector)
        if reference is not None:
            from PIL import Image

            with Image.open(reference.expanduser()) as img:
                self.state.save(
                    "reference.png", np.asarray(img.convert("RGB")), step=None
                )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Replan before issuing further actuations after a failed native grasp."""
        if self._gripper_failed and name in {
            "finish",
            "move_pose",
            "move_delta",
            "rotate_delta",
            "set_gripper",
            "open_gripper",
            "close_gripper",
        }:
            return ToolResult(
                data={
                    "error": "Gripper command failed this turn; observe and replan.",
                    "motion_attempted": False,
                }
            )
        result = super().execute_tool(name, input_dict)
        if name == "observe" and not result.is_error:
            self._gripper_failed = False
        if self._native and name in {"set_gripper", "open_gripper", "close_gripper"}:
            receipt = result.data.get("result") or result.data
            if (
                not receipt.get("aborted")
                and not receipt.get("interrupted")
                and (result.is_error or receipt.get("ok") is False)
            ):
                self._gripper_failed = True
        return result

    def _register_tools(self) -> None:
        # Register only the clean Lento/stateless Franka tool surface (avoiding
        # duplicate open_gripper/close_gripper and raw-pixel back_project tools
        # that conflict with set_gripper/ground).
        for definition in iter_tools(self._primitives):
            if definition.name in {"move_delta", "rotate_delta"}:
                self.add_tool(definition)
        for definition in iter_tools(franka_perception):
            if definition.name == "view_perception_setup":
                self.add_tool(
                    definition.with_handler(partial(definition, state=self._state))
                )
        self.add_tool(self.set_gripper)
        self.add_tool(
            self.move_pose if self._selector is not None else self._move_pose_fixed
        )
        self.add_tool(self.observe)
        self.add_tool(self.data_state)
        self.add_tool(self.data_read)
        if self._selector is not None:
            self.add_tool(self.ground)

    def observer_arguments(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Describe the last measured gripper state only to the observer."""
        if not self._native:
            return args
        if name == "set_gripper":
            mode = args.get("mode")
            opened = args.get("open")
            if isinstance(opened, bool):
                implied = "open" if opened else "close"
                if mode is not None and mode != implied:
                    return args
                mode = implied
            if mode in ("open", "close"):
                return {**args, "gripper": mode}
            return args
        if name not in {"move_delta", "move_pose"}:
            return args
        raw = self.state.get().state.get("raw_base_state") or {}
        status = raw.get("gripper") or {}
        if not isinstance(status, dict) or self._gripper_failed:
            return args
        if any(
            status.get(k) != v
            for k, v in (("fault", 0), ("gACT", 1), ("gSTA", 3), ("gGTO", 1))
        ):
            return args
        position = status.get("position")
        if type(position) is not int or not 0 <= position <= 255:
            return args
        feedback = (status.get("position_echo"), status.get("gOBJ"))
        if feedback == (0, 3) and raw.get("gripper_open") is True and position <= 3:
            intent = "open"
        elif feedback == (255, 2) and raw.get("gripper_open") is False and position > 3:
            intent = "hold"
        else:
            return args
        return {**args, "gripper": intent, "measured_position_register": position}

    def get_env_state(self, *, command, result, elapsed_s):
        measured = result.pop("_endpoint_state", None)
        if not self._state_receipts or measured is None or result.get("error"):
            return super().get_env_state(
                command=command, result=result, elapsed_s=elapsed_s
            )
        with self.state.record_step(
            state={**measured, "state_only": True},
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        ) as step:
            pass
        data = self.state.get(step).to_blob()
        data.update(images=[], agent_elapsed_s=elapsed_s)
        return ToolResult(data=data)

    def _visual_record(self):
        """Acquire a paired frame only when a tool actually needs pixels."""
        record = self.state.get()
        if record.state.get("state_only"):
            record = self._tools_module.dump_state(
                self._primitives,
                self.state,
                command=record.command,
                result=record.result,
                elapsed_s=record.elapsed_s,
            )
            self._publish_step(record)
        return record

    def snapshot_observation_images(self) -> tuple[list[dict], list[bytes]]:
        """Return cached RGB views for asynchronous action monitoring."""
        snapshot = view_env_state(self._visual_record().step_idx, state=self.state)
        return snapshot.data["images"], snapshot.images

    def _turn_state(self, record: StepRecord) -> dict[str, Any]:
        pose = tcp_pose(record.state, "franka")
        opened = record.state["raw_base_state"].get("gripper_open")
        receipt = record.result or {}
        return {
            "task": self._primitives.task_description,
            **self._task_requirements,
            "step_idx": record.step_idx,
            "observation_id": str(record.step_idx),
            "robot": {
                "eef_position_world_m": pose[:3].tolist(),
                "eef_quaternion_xyzw": pose[3:].tolist(),
                "gripper_open": None if opened is None else bool(opened),
                **{
                    key: record.state["raw_base_state"][key]
                    for key in ("motion_reference", "gripper", "board_z_m")
                    if key in record.state["raw_base_state"]
                },
            },
            "observation_refs": [
                f"{record.step_idx}/{name}"
                for name in (
                    "camera.png",
                    "wrist.png",
                    "camera_depth.npy",
                    "wrist_depth.npy",
                )
                if name in record.artifacts
                or name in record.state.get("edge_depths", ())
            ]
            + (
                ["reference.png"]
                if self.state.exists("reference.png", step=None)
                else []
            ),
            "command": record.command,
            "result": {
                key: receipt[key]
                for key in (
                    "ok",
                    "error",
                    "aborted",
                    "final_error_m",
                    "command_completed",
                    "target_reached",
                    "symmetry_flipped",
                    "object_detected",
                    "opening_obstructed",
                    "final_error_rad",
                    "pen_motion_warning",
                    "gripper",
                )
                if key in receipt
            },
        }

    def resolve_waypoint(self, spec):
        """Localize an independent queued target using a separate RGB-D snapshot."""
        target = VisualTarget.model_validate(spec)
        frame = self._primitives.env.planner_frame(tracking=True)
        rgb = (
            frame["main_images"]
            if target.camera == "wrist"
            else frame["extra_view_images"][0]
        )
        found = self._selector.ground(_encode_rgb_png(rgb), target.query, timeout_s=2)
        if not found.found or found.point_xy is None:
            return None
        x, y = found.point_xy
        if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
            return None
        result = self._primitives.env.edge_call(
            "edge.track_project",
            frame["tracking_id"],
            camera=target.camera,
            row=int(y),
            col=int(x),
        )
        if result.get("error") or result.get("point_base") is None:
            return None
        xyz = vector(result["point_base"]) + vector(target.offset_xyz)
        if target.camera == "agentview" and target.intent == "pregrasp":
            xyz += self._grasp_offset
        return xyz.tolist()

    def extend_translation(self, motion_id, first, second):
        return self._primitives.env.extend_translation(motion_id, first, second)

    def interrupt_motion(self, motion_id):
        return self._primitives.env.interrupt_motion(motion_id)

    def planner_observation(self) -> ToolResult:
        """Sample the native camera streams and measured TCP during an action."""
        retry_gripper = self._gripper_failed
        locating = self._locating
        if self.tracking is None:
            frame = self._primitives.env.planner_frame()
        else:
            ticket = self.tracking.ticket()
            frame = self._primitives.env.planner_frame(tracking=ticket is not None)
            self.tracking.offer(ticket, frame)
        raw = frame["planner_state"]["raw_base_state"]
        pose = tcp_pose(frame["planner_state"], "franka")
        robot = {
            key: raw[key] for key in ("gripper", "gripper_open", "motion_reference")
        }
        robot.update(
            eef_position_world_m=pose[:3].tolist(),
            eef_quaternion_xyzw=pose[3:].tolist(),
        )
        state = {
            "task": self._primitives.task_description,
            **self._task_requirements,
            "robot": robot,
        }
        motion = raw.get("active_translation")
        if motion is not None:
            start, target = map(np.asarray, motion)
            state["execution"] = {
                "phase": "motion_in_progress",
                "motion_id": raw.get("motion_id"),
                **({"tcp_samples": raw["tcp_samples"]} if "tcp_samples" in raw else {}),
                "start_xyz_m": start.round(4).tolist(),
                "target_xyz_m": target.round(4).tolist(),
                "distance_to_target_m": round(
                    float(np.linalg.norm(target - pose[:3])), 4
                ),
            }
        elif raw.get("gripper_feedback_pending"):
            state["execution"] = {
                "phase": "gripper_feedback_pending",
                "last_sample_only": raw.get("last_gripper_sample"),
            }
        elif locating and self._locating:
            state["execution"] = {"phase": "locating_target"}
        if (
            retry_gripper
            and not getattr(metrics.local, "speculative", False)
            and not raw.get("gripper_feedback_pending")
        ):
            # Match observe() after a failed grasp, once a new observation exists.
            self._gripper_failed = False
        return ToolResult(
            data={
                "state": state,
                "images": [{"camera": "agentview"}, {"camera": "wrist"}],
            },
            images=[
                _encode_rgb_png(frame["extra_view_images"][0]),
                _encode_rgb_png(frame["main_images"]),
            ],
        )

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Read the last completed observation with its global and wrist views."""
        record = self._visual_record()
        snapshot = view_env_state(record.step_idx, state=self.state)
        metadata, images = snapshot.data["images"], snapshot.images
        if not images:
            raise RuntimeError(
                f"Franka step {record.step_idx} contains no camera images"
            )
        if self.state.exists("reference.png", step=None):
            metadata.append({"camera": "target", "role": "task_reference"})
            images.append(self.state.load_bytes("reference.png", step=None))
        return ToolResult(
            data={"state": self._turn_state(record), "images": metadata}, images=images
        )

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Read the current recorded step including measured TCP pose and last action result."""
        return ToolResult(data=self._turn_state(self.state.get()))

    @tool(readonly=True)
    def data_read(self, ref: str) -> ToolResult:
        """Read a current observation_refs entry as a NumPy array; depth is in metres."""
        record = self.state.get()
        if ref not in self._turn_state(record)["observation_refs"]:
            raise ValueError("Unknown or expired observation reference")
        if ref == "reference.png":
            array = self.state.load(ref, step=None)
        elif ref.split("/", 1)[1] in record.state.get("edge_depths", ()):
            array = self._primitives.env.edge_call(
                "edge.depth", record.state["edge_frame"], name=ref.split("/", 1)[1]
            )["main_depths"]
        else:
            array = self.state.load(ref.split("/", 1)[1], step=record.step_idx)
        value = np.ascontiguousarray(array)
        return ToolResult(
            data={
                "__ndarray__": {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "b64": base64.b64encode(value.tobytes()).decode("ascii"),
                }
            }
        )

    @tool(readonly=True)
    def ground(
        self,
        query: str,
        camera: Literal["agentview", "wrist"] = "agentview",
        intent: Literal["locate", "pregrasp"] = "locate",
    ) -> ToolResult:
        """Locate a visible point in base metres. Use intent=pregrasp for a grasp target."""
        if not query.strip():
            raise ValueError("ground requires a nonempty query")
        record = self._visual_record()
        step = record.step_idx
        options = {}
        selected = {}
        if "edge_frame" in record.state:

            def project(**kwargs):
                selected["xy"] = [kwargs["col"], kwargs["row"]]
                return self._primitives.env.edge_call(
                    "edge.project", record.state["edge_frame"], **kwargs
                )

            options["project"] = project
        xyz = None
        sample = self.tracking.begin_read() if self.tracking is not None else None
        decision_time = time.monotonic()
        try:
            if (
                self._locating
                and self.tracking is not None
                and self.tracking.prefetch
                and "project" in options
            ):
                try:
                    xyz, reason = self.tracking.validate_pixel(
                        (query, camera, intent),
                        sample,
                        lambda: self.state.load("camera.png", step=step),
                        options["project"],
                    )
                except (ValueError, TypeError, KeyError):
                    xyz, reason = None, "invalid"
                metrics.log(
                    "ground_prefetch",
                    reason=reason,
                    step=step,
                    frame_id=sample[0] if sample else None,
                    elapsed_s=time.monotonic() - decision_time,
                )
            if xyz is None:
                xyz = localize(
                    self.state,
                    "franka",
                    {
                        "camera": "third_person" if camera == "agentview" else camera,
                        "phrase": query,
                    },
                    self._selector,
                    step=step,
                    **options,
                )
        finally:
            if self.tracking is not None:
                self.tracking.consume(
                    (query, camera, intent),
                    xyz.tolist() if xyz is not None else None,
                    decision_time,
                    sample,
                )
        if self._locating:
            self._visual_seed = None
            from rpent.stateless.ablation import PROFILES

            profile = PROFILES.get(os.getenv("RPENT_ABLATION"))
            if camera == "agentview" and selected and profile and profile.anchors:
                self._visual_seed = {
                    "query": query,
                    "intent": intent,
                    "frame": record.state["edge_frame"],
                    "xy": selected["xy"],
                    "xyz": xyz.tolist(),
                }
        offset = (
            self._grasp_offset
            if camera == "agentview" and intent == "pregrasp"
            else np.zeros(3)
        )
        return ToolResult(
            data={
                "world_xyz": (xyz + offset).tolist(),
                "raw_world_xyz": xyz.tolist(),
                "applied_offset_base_m": offset.tolist(),
                "frame": "base",
                "units": "m",
                "camera": camera,
                "step_idx": step,
            }
        )

    @tool
    def set_gripper(
        self,
        open: bool | None = None,
        mode: Literal["open", "close"] | None = None,
    ) -> ToolResult:
        """Open or close the gripper (accepts open=True/False or mode='open'/'close') and wait for feedback."""
        if open is None and mode is None:
            raise ValueError("set_gripper requires either open or mode")
        if open is not None and mode is not None and bool(open) != (mode == "open"):
            raise ValueError("open and mode disagree")
        target_open = bool(open) if open is not None else (mode == "open")
        action = (
            self._primitives.open_gripper
            if target_open
            else self._primitives.close_gripper
        )
        return action()

    @tool(name="move_pose")
    def _move_pose_fixed(
        self,
        position_xyz: XYZ,
        quaternion_xyzw: Quaternion | None = None,
        target_yaw: FiniteFloat | None = None,
    ) -> ToolResult:
        """Move to absolute base-frame XYZ in meters with optional orientation (quaternion_xyzw or target_yaw)."""
        return self.move_pose(
            position_xyz=position_xyz,
            quaternion_xyzw=quaternion_xyzw,
            target_yaw=target_yaw,
        )

    @tool
    def move_pose(
        self,
        position_xyz: XYZ | None = None,
        target: VisualTarget | None = None,
        quaternion_xyzw: Quaternion | None = None,
        target_yaw: FiniteFloat | None = None,
    ) -> ToolResult:
        """Move to absolute XYZ or freshly locate target.query, with optional orientation (quaternion_xyzw or target_yaw; parallel-jaw 180-deg symmetry canonicalized when open)."""
        if (position_xyz is None) == (target is None):
            return _not_dispatched("supply exactly one of position_xyz or target")
        if quaternion_xyzw is not None and target_yaw is not None:
            return _not_dispatched(
                "supply at most one of quaternion_xyzw or target_yaw"
            )
        if target is not None:
            if self._selector is None:
                return _not_dispatched("a visual target requires a configured grounder")
            self._visual_seed = None
            self._locating = True
            try:
                record = self._tools_module.dump_state(
                    self._primitives,
                    self.state,
                    command={"action": "locate_move_target"},
                    result=None,
                    elapsed_s=None,
                )
                self._publish_step(record)
                self.raise_if_cancelled()
                try:
                    grounding = self.ground(
                        target.query, target.camera, target.intent
                    ).data
                except GroundingError as exc:
                    # Localization precedes dispatch. No motion needs recovery.
                    return _not_dispatched(str(exc))
            finally:
                self._locating = False
            destination = vector(grounding["world_xyz"]) + vector(target.offset_xyz)
        else:
            destination = vector(position_xyz)
        lower = vector(self._workspace["ee_pose_limit_min"][:3])
        upper = vector(self._workspace["ee_pose_limit_max"][:3])
        if np.any(destination < lower) or np.any(destination > upper):
            return _not_dispatched("target is outside the configured arm workspace")
        # Native absolute translation uses the live controller pose at dispatch.
        if not self._state_receipts or target_yaw is not None:
            robot_state = self._primitives.env.get_robot_state()
            pose = tcp_pose(robot_state, "franka")
            current_rot = Rotation.from_quat(pose[3:])

        goal_quat: list[float] | None = None
        if quaternion_xyzw is not None:
            q_arr = np.asarray(quaternion_xyzw, dtype=float)
            norm = float(np.linalg.norm(q_arr))
            if not np.isfinite(q_arr).all() or abs(norm - 1.0) > 0.05 or norm < 1e-6:
                return _not_dispatched(
                    "quaternion_xyzw must be a finite unit quaternion"
                )
            goal_quat = (q_arr / norm).tolist()
        elif target_yaw is not None:
            current_yaw = float(current_rot.as_euler("xyz")[2])
            delta_z = _wrap_angle(float(target_yaw) - current_yaw)
            goal_rot = Rotation.from_euler("z", delta_z) * current_rot
            goal_quat = goal_rot.as_quat().tolist()

        self.raise_if_cancelled()
        if self._native:
            data = self._primitives.env.move_pose(
                destination.tolist(),
                quaternion_xyzw=goal_quat,
                **(
                    {"anchor": self._visual_seed}
                    if target is not None
                    and getattr(self, "_visual_seed", None)
                    and goal_quat is None
                    else {}
                ),
            )
            self._primitives._raise_if_aborted(data)
            result = ToolResult(data=data)
        else:
            result = self._primitives.move_delta((destination - pose[:3]).tolist())
            if goal_quat is not None and result.data.get("ok") is True:
                raw_state = (robot_state or {}).get("raw_base_state") or {}
                gripper_open = raw_state.get("gripper_open")
                allow_flip = bool(gripper_open)
                goal_rot, flipped = canonicalize_parallel_jaw_goal(
                    current_rot,
                    Rotation.from_quat(goal_quat),
                    allow_flip=allow_flip,
                    is_within_workspace=lambda rot: rotation_within_workspace(
                        rot, self._workspace
                    ),
                )
                delta_rpy = (goal_rot * current_rot.inv()).as_euler("xyz")
                self.raise_if_cancelled()
                rot_res = self._primitives.rotate_delta(delta_rpy.tolist())
                merged = dict(result.data)
                merged.update(rot_res.data)
                merged["symmetry_flipped"] = bool(flipped)
                result = ToolResult(data=merged)

        if target is not None:
            effective = (
                result.data.get("target_tcp_pose") if "anchor" in result.data else None
            )
            result.data.update(
                grounding=grounding,
                target_xyz=list(effective[:3])
                if effective is not None
                else destination.tolist(),
            )
        if result.data.get("ok") is not True:
            result.data.setdefault("error", "Franka did not confirm target arrival")
        return result

    def refresh_observation_for_replan(self) -> bool:
        """Capture the scene after a planning interruption."""
        self.refresh_observation()
        return True
