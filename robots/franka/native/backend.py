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

"""Native Franky motion and Robotiq feedback behind the RPent environment contract."""

import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.franka.flash.common import vector
from robots.franka.native.cartesian import (
    DEFAULT_DURATION_S,
    ObserverStop,
    require_stationary,
)
from robots.franka.native.symmetry import (
    FRANKA_WRIST_JOINT_INDEX,
    FRANKA_WRIST_LIMITS_RAD,
    canonicalize_parallel_jaw_goal,
    rotation_within_workspace,
)
from robots.franka.native.tool_frames import ee_to_grasp_tcp
from robots.franka.runtime_config import CONTROL


def can_extend(a, b):
    """Never cut a corner, bypass a contact boundary or repeat a similar displacement."""
    u, v = np.linalg.norm(a), np.linalg.norm(b)
    return bool(
        min(u, v) > 1e-6
        and a[2] >= 0
        and b[2] >= 0
        and min(u, v) / max(u, v) < 0.8 - 1e-6
        and np.linalg.norm(a / u - b / v) < 1e-6
    )


def pose7(matrix: np.ndarray) -> list[float]:
    """Convert a homogeneous pose to XYZ and an XYZW quaternion."""
    return [
        *matrix[:3, 3].tolist(),
        *Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
    ]


class NativeBackend:
    """Own native motion, gripper receipts and camera observations."""

    def __init__(
        self,
        arm: Any,
        gripper: Any,
        cameras: Any,
        config: dict[str, Any],
        workspace: dict[str, Any],
    ) -> None:
        self.arm = arm
        self.gripper = gripper
        self.cameras = cameras
        self.config = config
        self.workspace = workspace
        self._gripper_lock = threading.Lock()
        self._last_feedback = None
        self._closed = threading.Event()
        self._motion_fault = None
        self._active_translation = None
        self.anchors = None
        self._motion_guard = threading.Lock()
        self._motion_id = 0
        self._offer = None
        self.waypoint_queue = False
        self._via = None
        self._segment = 0
        self._extendible = False
        self._stopped_goal = None
        self._planner_abort = threading.Event()
        self._abort = threading.Event()
        self._motions = threading.Lock()
        self.arm.observer_stop_requested = lambda: (
            self._closed.is_set()
            or self._abort.is_set()
            or self._planner_abort.is_set()
        )

    def _transform(self, raw):
        return ee_to_grasp_tcp(
            raw.F_T_EE.matrix,
            self.config["grasp_tcp_flange_xyz_m"],
            self.config.get("pen_offset_tcp_m"),
        )

    def get_env_meta(self) -> dict[str, Any]:
        """Describe the native environment and grounding offsets."""
        return {
            "backend": "native_fr3",
            "action_dim": 7,
            "global_grasp_offset_base_m": self.config.get(
                "global_grasp_offset_base_m", [0, 0, 0]
            ),
        }

    def reset(self) -> dict[str, Any]:
        """Attach to the current state without homing or activating hardware."""
        return {"ok": True, "robot_state": self.get_robot_state()}

    def _sample_gripper(self):
        # Only the holder of _gripper_lock may touch the serial port.
        status = self.gripper.checked_status()
        self._last_feedback = (time.monotonic(), dict(status))
        return status

    def get_robot_state(self, *, planner=False) -> dict[str, Any]:
        """Read measured active TCP, controller pose and gripper feedback."""
        with self._motion_guard:
            motion = self._active_translation
            motion_id = self._motion_id
        raw = self.arm._robot.state
        ee = np.asarray(raw.O_T_EE.matrix)
        extra = {}
        if self._gripper_lock.acquire(blocking=not planner):
            try:
                status = self._sample_gripper()
            finally:
                self._gripper_lock.release()
        else:
            sample = self._last_feedback
            extra = {"gripper_feedback_pending": True}
            if sample:
                extra["last_gripper_sample"] = dict(
                    sample[1], age_s=round(time.monotonic() - sample[0], 3)
                )
            status = {}
        return {
            "raw_base_state": {
                **extra,
                "tcp_pose": pose7(ee @ self._transform(raw)),
                **(
                    {"active_translation": motion, "motion_id": motion_id}
                    if motion is not None and motion is self._active_translation
                    else {}
                ),
                "ee_pose": pose7(ee),
                "motion_reference": "pen_tip"
                if self.config.get("pen_offset_tcp_m") is not None
                else "pad_center_tcp",
                **(
                    {"board_z_m": self.config["board_z_m"]}
                    if "board_z_m" in self.config
                    else {}
                ),
                "joint_positions": list(raw.q),
                "joint_velocities": list(raw.dq),
                "gripper": status,
                "gripper_open": status["position"] <= 3 if status else None,
            }
        }

    def get_observation(self) -> dict[str, Any]:
        """Capture a synchronized observation."""
        return self.cameras.capture()

    def get_camera_meta(self) -> dict[str, Any]:
        """Return the geometry associated with the captured views."""
        return self.cameras.meta

    def extend_translation(self, motion_id, first, second):
        """Only the owner of the live Franky control session can consume an offer."""
        ack = {"ok": False, "motion_id": motion_id}
        queued = self.waypoint_queue and isinstance(second, dict)
        first = vector(first)
        if not queued:
            second = vector(second)
        done = threading.Event()
        with self._motion_guard:
            if (
                not self._extendible
                or type(motion_id) is not int
                or motion_id != self._motion_id
                or self._offer is not None
                or self._active_translation is None
            ):
                return ack
            start, target = map(np.array, self._active_translation)
            if queued:
                if second.get("segment") != self._segment or self._via is not None:
                    return ack
                if not np.allclose(target - start, first, atol=1e-7, rtol=0):
                    return ack
            elif not np.allclose(
                target - start, first, atol=1e-7, rtol=0
            ) or not can_extend(target - start, second):
                return ack
            offer = (second, done, ack)
            self._offer = offer
        if queued:
            # The owner wakes us on acceptance, rejection, or motion teardown.
            done.wait()
        elif not done.wait(0.15):
            with self._motion_guard:
                if self._offer is offer:
                    self._offer = None
        return ack

    def _waypoint_goal(self, raw, goal, packet):
        """Resolve against the commanded waypoint, never against the moving TCP."""
        dest = goal.copy()
        flipped = False
        if packet["tool"] == "move_delta":
            dest[:3, 3] += vector(packet["delta_xyz"])
        elif packet["tool"] == "move_pose":
            dest[:3, 3] = vector(packet["position_xyz"])
            quat, yaw = packet.get("quaternion_xyzw"), packet.get("target_yaw")
            if quat is not None and yaw is not None:
                raise ValueError("Conflicting orientation")
            if quat is not None or yaw is not None:
                start_rot = Rotation.from_matrix(goal[:3, :3])
                if quat is not None:
                    q = vector(quat, 4)
                    if abs(np.linalg.norm(q) - 1) > 0.05:
                        raise ValueError("Invalid quaternion")
                    end = Rotation.from_quat(q)
                else:
                    if type(yaw) not in (int, float) or not np.isfinite(yaw):
                        raise ValueError("Invalid target yaw")
                    end = (
                        Rotation.from_euler("z", yaw - start_rot.as_euler("xyz")[2])
                        * start_rot
                    )
                wrist, limits = self._wrist_joint_state(raw)
                end, flipped = canonicalize_parallel_jaw_goal(
                    start_rot,
                    end,
                    wrist_joint_rad=wrist,
                    wrist_limits_rad=limits,
                    allow_flip=self._allow_waypoint_flip,
                    is_within_workspace=self._rotation_within_workspace,
                )
                dest[:3, :3] = end.as_matrix()
        else:
            raise ValueError("Invalid waypoint type")
        if self._stopped_goal is not None:
            previous, delta = self._stopped_goal
            if np.linalg.norm(previous - dest[:3, 3]) < 0.005 or (
                delta is not None
                and packet["tool"] == "move_delta"
                and np.allclose(packet["delta_xyz"], delta, atol=1e-6, rtol=0)
            ):
                raise ValueError("Interrupted goal cannot be replayed as a waypoint")
        self.check_workspace(
            dest, check_rotation="quaternion_xyzw" in packet or "target_yaw" in packet
        )
        return dest, flipped

    def _update_translation(self, raw, redirect, goal, ee_tcp):
        if self._via is not None:
            measured = (np.asarray(raw.O_T_EE.matrix) @ ee_tcp)[:3, 3]
            if np.linalg.norm(measured - self._via) <= CONTROL["move"]["tolerance_m"]:
                with self._motion_guard:
                    self._via = None
        if self._offer is None:
            return
        with self._motion_guard:
            if self._offer is None:
                return
            delta, done, ack = self._offer
            self._offer = None
            try:
                if self.arm.observer_stop_requested() or self._motion_fault is not None:
                    return
                start, target = map(np.array, self._active_translation)
                if isinstance(delta, dict):
                    pose = delta["tool"] == "move_pose"
                    try:
                        next_goal, flipped = self._waypoint_goal(raw, goal, delta)
                    except (ValueError, KeyError, TypeError, OverflowError):
                        return
                    inv = np.linalg.inv(ee_tcp)
                    if not redirect((goal @ inv, next_goal @ inv)):
                        return
                    self._joined_flip = flipped
                    self._via = target.copy()
                    self._segment += 1
                    self._extendible = not pose
                    goal[:] = next_goal
                    self._active_translation = (target.tolist(), goal[:3, 3].tolist())
                    ack.update(
                        ok=True, segment=self._segment, target=goal[:3, 3].tolist()
                    )
                    return
                step = target - start
                measured = (np.asarray(raw.O_T_EE.matrix) @ ee_tcp)[:3, 3]
                fraction = float((measured - start) @ step / (step @ step))
                if not 0.05 <= fraction <= 0.70:
                    return
                next_goal = goal.copy()
                next_goal[:3, 3] += delta
                try:
                    self.check_workspace(next_goal, check_rotation=False)
                except ValueError:
                    return
                if not redirect(next_goal @ np.linalg.inv(ee_tcp)):
                    return
                goal[:] = next_goal
                self._extendible = False
                self._active_translation = (start.tolist(), goal[:3, 3].tolist())
                ack.update(ok=True, fraction=fraction, target=goal[:3, 3].tolist())
            finally:
                done.set()

    def request_planner_stop(self, motion_id):
        """Atomically bind a planner stop to the currently executing trajectory."""
        with self._motion_guard:
            accepted = (
                type(motion_id) is int
                and motion_id == self._motion_id
                and self._active_translation is not None
                and not self._planner_abort.is_set()
                and not self._abort.is_set()
                and not self._closed.is_set()
            )
            if accepted:
                self._planner_abort.set()
            return {"ok": accepted, "motion_id": motion_id}

    def _confirm_planner_stop(self):
        deadline = time.monotonic() + 1
        while True:
            state = self.arm._robot.state
            self.arm.check_motion_state(state)
            dq = np.asarray(state.dq)
            if (
                state.robot_mode == self.arm._franky.RobotMode.Idle
                and dq.shape == (7,)
                and np.all(np.abs(dq) <= 0.01)
            ):
                return state
            if time.monotonic() >= deadline:
                raise RuntimeError("Planner stop did not settle")
            time.sleep(0.01)

    def abort_motion(self) -> None:
        """Request a controlled stop of the current action."""
        self._abort.set()

    def shutdown(self) -> None:
        """Drain active motion before releasing devices."""
        self._closed.set()
        with self._motions:
            pass  # Drain the owner before disconnecting its devices.

    def _check_available(self):
        if self._closed.is_set():
            raise RuntimeError("Native environment is shutting down")
        if self._motion_fault is not None:
            raise RuntimeError(
                "Prior native motion failed; inspect the controller before reconnecting"
            ) from self._motion_fault

    def _wait_gripper(self, target):
        deadline = time.monotonic() + 5
        while True:
            raw = self.arm._robot.state
            self.arm.check_motion_state(raw)
            require_stationary(raw, self.arm._franky.RobotMode.Idle)
            status = self._sample_gripper()
            if (
                status["gGTO"] == 1
                and status["position_echo"] == target
                and status["gOBJ"] in (1, 2, 3)
            ):
                return status
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Robotiq did not settle at target {target}: {status}"
                )
            time.sleep(0.05)

    def set_gripper(self, *, open: bool) -> dict[str, Any]:
        """Command the gripper and wait for its position echo."""
        with self._motions, self._gripper_lock:
            self._check_available()
            self._abort.clear()
            raw = self.arm._robot.state
            try:
                self.arm.check_motion_state(raw)
            except ObserverStop:
                return {"ok": False, "aborted": True, "status": "aborted"}
            require_stationary(raw, self.arm._franky.RobotMode.Idle)
            target = 0 if open else 255
            self.gripper._goto(
                target,
                self.config["gripper_speed_register"] / 255,
                self.config["gripper_force_register"] / 255,
            )
            try:
                status = self._wait_gripper(target)
            except ObserverStop:
                return {"ok": False, "aborted": True, "status": "aborted"}
            obj = status["gOBJ"]
            if open:
                opening_obstructed = obj == 1
                return {
                    "ok": obj == 3,
                    "target_reached": obj == 3,
                    "command_completed": True,
                    "opening_obstructed": opening_obstructed,
                    "gripper": status,
                    "target_gripper_open": True,
                }
            object_detected = obj == 2
            return {
                "ok": object_detected,
                "target_reached": object_detected,
                "command_completed": True,
                "object_detected": object_detected,
                "gripper": status,
                "target_gripper_open": False,
            }

    def _rotation_within_workspace(self, rotation: Rotation) -> bool:
        return rotation_within_workspace(rotation, self.workspace)

    def _wrist_joint_state(
        self, raw: Any
    ) -> tuple[float | None, tuple[float, float] | None]:
        q = getattr(raw, "q", None)
        if q is None or len(q) <= FRANKA_WRIST_JOINT_INDEX:
            return None, None
        wrist_q = float(q[FRANKA_WRIST_JOINT_INDEX])
        bounds = getattr(self.arm, "execution_bounds", None)
        if bounds is not None and len(bounds) > FRANKA_WRIST_JOINT_INDEX:
            row = bounds[FRANKA_WRIST_JOINT_INDEX]
            return wrist_q, (float(row[0]), float(row[1]))
        return wrist_q, FRANKA_WRIST_LIMITS_RAD

    def move_delta(self, delta_xyz: Sequence[float]) -> dict[str, Any]:
        """Translate the active TCP by a base-frame displacement in meters."""
        return self._move(delta_xyz, [0, 0, 0])

    def rotate_delta(
        self,
        delta_rpy: Sequence[float],
        *,
        allow_symmetry_flip: bool | None = None,
    ) -> dict[str, Any]:
        """Rotate about the active TCP by base-frame Euler increments in radians."""
        return self._move([0, 0, 0], delta_rpy, allow_symmetry_flip=allow_symmetry_flip)

    def check_workspace(self, goal: np.ndarray, *, check_rotation: bool = True) -> None:
        """Validate a base-frame TCP transform against the configured limits."""
        lower, upper = (
            self.workspace["ee_pose_limit_min"],
            self.workspace["ee_pose_limit_max"],
        )
        if np.any(goal[:3, 3] < lower[:3]) or np.any(goal[:3, 3] > upper[:3]):
            raise ValueError("TCP target outside configured workspace")
        if check_rotation and not self._rotation_within_workspace(
            Rotation.from_matrix(goal[:3, :3])
        ):
            raise ValueError("TCP rotation outside configured workspace")

    def move_pose(
        self,
        position_xyz: Sequence[float],
        quaternion_xyzw: Sequence[float] | None = None,
        *,
        allow_symmetry_flip: bool | None = None,
        anchor=None,
    ) -> dict[str, Any]:
        """Move the active TCP to an absolute base-frame position and optional orientation."""
        return self._move(
            [0, 0, 0],
            [0, 0, 0],
            target_xyz=position_xyz,
            anchor=anchor,
            target_quaternion_xyzw=quaternion_xyzw,
            allow_symmetry_flip=allow_symmetry_flip,
        )

    def _move(
        self,
        delta_xyz,
        delta_rpy,
        *,
        anchor=None,
        target_xyz: Sequence[float] | None = None,
        target_quaternion_xyzw: Sequence[float] | None = None,
        allow_symmetry_flip: bool | None = None,
    ):
        with self._motions:
            self._check_available()
            self._abort.clear()
            with self._gripper_lock:
                status = self._sample_gripper()
                if status["gGTO"] == 1 and status["gOBJ"] == 0:
                    try:
                        status = self._wait_gripper(status["position_echo"])
                    except ObserverStop:
                        return {"ok": False, "aborted": True, "status": "aborted"}
            raw = self.arm._robot.state
            ee_tcp = self._transform(raw)
            start = np.asarray(raw.O_T_EE.matrix) @ ee_tcp
            start_rot = Rotation.from_matrix(start[:3, :3])
            goal = start.copy()
            if target_xyz is not None:
                goal[:3, 3] = vector(target_xyz)
            else:
                goal[:3, 3] += vector(delta_xyz)
            rotation = vector(delta_rpy)
            has_rotation = target_quaternion_xyzw is not None or bool(np.any(rotation))
            symmetry_flipped = False
            if target_quaternion_xyzw is not None:
                quat = np.asarray(target_quaternion_xyzw, dtype=float)
                if quat.shape != (4,) or not np.isfinite(quat).all():
                    raise ValueError("quaternion_xyzw must contain 4 finite values")
                norm = float(np.linalg.norm(quat))
                if abs(norm - 1.0) > 0.05 or norm < 1e-6:
                    raise ValueError("quaternion_xyzw must be a unit quaternion")
                goal_rot = Rotation.from_quat(quat / norm)
            elif np.any(rotation):
                goal_rot = Rotation.from_euler("xyz", rotation) * start_rot
            else:
                goal_rot = start_rot
            holding_object = status.get("gOBJ") == 2
            if has_rotation:
                allow_flip = (
                    status.get("gOBJ") == 3
                    and status["position"] <= 3
                    and self.config.get("pen_offset_tcp_m") is None
                    and allow_symmetry_flip is not False
                )
                wrist_q, wrist_limits = self._wrist_joint_state(raw)
                goal_rot, symmetry_flipped = canonicalize_parallel_jaw_goal(
                    start_rot,
                    goal_rot,
                    wrist_joint_rad=wrist_q,
                    wrist_limits_rad=wrist_limits,
                    allow_flip=allow_flip,
                    is_within_workspace=self._rotation_within_workspace,
                )
                goal[:3, :3] = goal_rot.as_matrix()
            self.check_workspace(goal, check_rotation=has_rotation)
            if self._stopped_goal is not None:
                previous_goal, previous_delta = self._stopped_goal
                repeated_delta = (
                    target_xyz is None
                    and previous_delta is not None
                    and np.allclose(delta_xyz, previous_delta, atol=1e-6, rtol=0)
                )
                if (
                    repeated_delta
                    or np.linalg.norm(previous_goal - goal[:3, 3]) < 0.005
                ):
                    return {
                        "ok": False,
                        "motion_attempted": False,
                        "error": "Repeated interrupted displacement or endpoint within 5 mm. Reobserve and replan.",
                    }
            ee_cmd = goal @ np.linalg.inv(ee_tcp)
            follow = None
            if anchor is not None:
                from .anchors import Follow

                track = self.anchors.bind(anchor) if self.anchors else None
                if track is None:
                    return {
                        "ok": False,
                        "motion_attempted": False,
                        "error": "Expired or invalid anchor. Reobserve.",
                    }
                enabled = bool(
                    getattr(self, "otg_enabled", False)
                    and not has_rotation
                    and not holding_object
                    and not self.config.get("pen_offset_tcp_m")
                    and self._stopped_goal is None
                    and min(start[2, 3], goal[2, 3]) - track.origin[2] >= 0.06
                )
                follow = Follow(self, track, goal, ee_tcp, enabled)
            with self._motion_guard:
                self._motion_id += 1
                self._segment = 0
                self._joined_flip = False
                self._allow_waypoint_flip = (
                    status.get("gOBJ") == 3
                    and status.get("position", 255) <= 3
                    and self.config.get("pen_offset_tcp_m") is None
                )
                self._via = None
                self._extendible = bool(
                    getattr(self, "otg_enabled", False)
                    and not has_rotation
                    and target_xyz is None
                    and (
                        self.waypoint_queue
                        or (
                            self._stopped_goal is None
                            and self.config.get("pen_offset_tcp_m") is None
                        )
                    )
                )
                self._active_translation = (start[:3, 3].tolist(), goal[:3, 3].tolist())
            try:
                stopped = False
                try:
                    options = {}
                    if follow and follow.enabled:
                        options["update"] = follow
                    if self._extendible:
                        options["update"] = lambda raw, redirect: (
                            self._update_translation(raw, redirect, goal, ee_tcp)
                        )
                    final = self.arm.move_ee_motion(
                        ee_cmd, DEFAULT_DURATION_S, holding=holding_object, **options
                    )
                except ObserverStop:
                    stopped = True
                finally:
                    if follow:
                        self.anchors.release(follow.track)
                    with self._motion_guard:
                        self._extendible = False
                        if self._offer is not None:
                            self._offer[1].set()
                            self._offer = None
                        self._active_translation = None
                        requested = self._planner_abort.is_set()
                        self._planner_abort.clear()
                if requested and not self._abort.is_set() and not self._closed.is_set():
                    # A request can arrive just as the trajectory naturally ends.
                    settled = self._confirm_planner_stop()
                    self._stopped_goal = (
                        goal[:3, 3].copy(),
                        None if target_xyz is not None else vector(delta_xyz).copy(),
                    )
                    return {
                        "ok": False,
                        "aborted": True,
                        "status": "planner_stopped",
                        "stationary": True,
                        "motion_id": self._motion_id,
                        "ended_before_stop": not stopped,
                        "final_tcp_pose": pose7(
                            np.asarray(settled.O_T_EE.matrix) @ self._transform(settled)
                        ),
                    }
                if stopped:
                    if follow and follow.reason:
                        return {
                            "ok": False,
                            "aborted": True,
                            "status": "anchor_stopped",
                            "error": follow.reason,
                            "anchor": follow.receipt(),
                        }
                    return {"ok": False, "aborted": True, "status": "aborted"}
            except Exception as exc:
                self._motion_fault = exc
                raise
            self._stopped_goal = None
            actual = np.asarray(final.O_T_EE.matrix) @ self._transform(final)
            error = np.linalg.norm(actual[:3, 3] - goal[:3, 3])
            angle_error = Rotation.from_matrix(
                goal[:3, :3] @ actual[:3, :3].T
            ).magnitude()
            result = {
                "ok": True,
                "command_completed": True,
                "target_reached": bool(
                    error <= CONTROL["move"]["tolerance_m"]
                    and angle_error <= CONTROL["rotate"]["tolerance_rad"]
                ),
                "symmetry_flipped": bool(symmetry_flipped or self._joined_flip),
                "final_error_rad": float(angle_error),
                "final_error_m": float(error),
                "start_tcp_pose": pose7(start),
                "final_tcp_pose": pose7(actual),
                "target_tcp_pose": pose7(goal),
            }
            if follow:
                result["anchor"] = follow.receipt()
                if follow.enabled and not result["anchor"]["verified"]:
                    result.update(
                        ok=False,
                        error="Unverified visual target. Reobserve before proceeding.",
                    )
            board = self.config.get("board_z_m")
            if (
                board is not None
                and abs(actual[2, 3] - board) <= 0.005
                and goal[2, 3] < start[2, 3]
                and actual[2, 3] - goal[2, 3] >= 0.008
                and np.linalg.norm(actual[:3, 3] - start[:3, 3]) <= 0.002
            ):
                result["pen_motion_warning"] = {
                    "reason": "Downward target missed near board",
                    "actual_z_m": actual[2, 3],
                    "target_z_m": goal[2, 3],
                }
            return result

    def chunk_step(self, *args: Any, **kwargs: Any) -> None:
        """Reject action-model chunks on the analytic backend."""
        raise ValueError("Native Franka backend supports analytic primitives only")
