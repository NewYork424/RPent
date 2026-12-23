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

"""Native FR3 Cartesian motion and monitored stop handling."""

import signal
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from rpent import experiment_metrics as metrics

START_HOLD_MS = 20
STOP_HOLD_MS = 150
DEFAULT_DURATION_S = 5.0
DEFAULT_STATIONARY_TIMEOUT_S = 2.0
# Decoupled (velocity, acceleration, jerk) relative dynamics ratios to prevent
# grasp-breakaway slip and FR3 joint-jerk (9000 rad/s^3) reflex faults.
DEFAULT_ACCEL_TO_VEL_RATIO = 0.6
DEFAULT_JERK_TO_VEL_RATIO = 0.35
HOLDING_DYNAMICS_SCALE = 0.70


class ObserverStop(InterruptedError):
    """A stop was requested for this active Cartesian trajectory."""


def joint_bounds(config: dict[str, Any]) -> np.ndarray:
    """Read the seven joint position intervals from the configured URDF."""
    model = ET.parse(config["robot_urdf"]).getroot()
    limits = {
        joint.attrib["name"]: joint.find("limit") for joint in model.findall("joint")
    }
    bounds = []
    for index in range(7):
        candidates = [
            value
            for name, value in limits.items()
            if name
            in {f"joint{index + 1}", f"fr3_joint{index + 1}", f"panda_joint{index + 1}"}
        ]
        if len(candidates) != 1 or candidates[0] is None:
            raise ValueError("Cannot identify actual FR3 joint limits")
        bounds.append(
            [
                float(candidates[0].attrib["lower"]),
                float(candidates[0].attrib["upper"]),
            ]
        )
    bounds = np.asarray(bounds)
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Invalid controller URDF joint position limits")
    return bounds


def dynamics_factor(duration_s: float) -> float:
    """Map the requested duration to relative Franky dynamics."""
    if (
        not isinstance(duration_s, (int, float, np.number))
        or isinstance(duration_s, bool)
        or not np.isfinite(duration_s)
        or duration_s <= 0
    ):
        raise ValueError("duration_s must be finite and positive")
    return min(0.1, 0.25 / duration_s)


def is_stationary(raw: Any, idle_mode: Any) -> bool:
    """Check whether the controller reports idle mode."""
    return raw.robot_mode == idle_mode


def require_stationary(raw: Any, idle_mode: Any) -> None:
    """Require the controller to report idle mode before motion."""
    if not is_stationary(raw, idle_mode):
        raise RuntimeError("FR3 is not idle")


def wait_for_stationary(
    robot: Any,
    check: Callable[[Any], None],
    idle_mode: Any,
    *,
    timeout_s: float = DEFAULT_STATIONARY_TIMEOUT_S,
) -> Any:
    """Confirm the measured endpoint before acknowledging the trajectory."""
    deadline = time.monotonic() + timeout_s
    while True:
        state = robot.state
        check(state)
        if is_stationary(state, idle_mode):
            return state
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"FR3 is not idle after {timeout_s:g} s: "
                f"mode={state.robot_mode}, dq_rad_s={list(state.dq)}"
            )
        time.sleep(min(0.01, remaining))


def run_native(
    robot: Any,
    motion: Any,
    check: Callable[[Any], None],
    idle_mode: Any,
    *,
    observer_stop_motion: Callable[[], Any] | None = None,
    sample_stop: Callable[[Any], None] | None = None,
) -> Any:
    """One native trajectory. Timed joins allow cancellation and state checks."""

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Motion interrupted by signal {signum}")

    start = robot.state
    check(start)
    require_stationary(start, idle_mode)
    handlers = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGHUP):
                handlers[sig] = signal.signal(sig, interrupt)
        try:
            robot.move(motion, asynchronous=True)
            while not robot.join_motion(0.02):
                check(robot.state)
            return wait_for_stationary(robot, check, idle_mode)
        except BaseException as cause:
            try:
                if robot.is_in_control:
                    if (
                        isinstance(cause, ObserverStop)
                        and observer_stop_motion is not None
                    ):
                        try:
                            robot.move(observer_stop_motion(), asynchronous=True)
                        except Exception:
                            # A failed replacement must not leave the old command running.
                            if robot.is_in_control:
                                robot.stop()
                                robot.join_motion()
                            raise
                    else:
                        robot.stop()
                    if isinstance(cause, ObserverStop) and sample_stop is not None:
                        # Do not dispatch the same interrupt again during braking.
                        while not robot.join_motion(0.01):
                            try:
                                sample_stop(robot.state)
                            except Exception:
                                # Telemetry must never cause an early exit from join.
                                robot.join_motion()
                                break
                    else:
                        robot.join_motion()
                if isinstance(cause, ObserverStop):
                    wait_for_stationary(
                        robot,
                        lambda _: None,
                        idle_mode,
                        timeout_s=DEFAULT_STATIONARY_TIMEOUT_S,
                    )
                    if metrics.path:
                        metrics.log(
                            "stationary", seq=getattr(metrics.local, "seq", None)
                        )
            except Exception as stop_error:
                if isinstance(cause, ObserverStop):
                    raise RuntimeError(
                        f"Franky could not confirm observer stop: {type(stop_error).__name__}: {stop_error}"
                    ) from stop_error
                raise RuntimeError(f"Franky stop/join failed: {stop_error}") from cause
            raise
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


def make_relative_dynamics(
    api: Any,
    vel_factor: float,
    *,
    accel_factor: float | None = None,
    jerk_factor: float | None = None,
) -> Any:
    """Build a Franky RelativeDynamicsFactor with decoupled vel/acc/jerk when supported."""
    vel = float(vel_factor)
    acc = (
        vel * DEFAULT_ACCEL_TO_VEL_RATIO
        if accel_factor is None
        else float(accel_factor)
    )
    jerk = (
        vel * DEFAULT_JERK_TO_VEL_RATIO if jerk_factor is None else float(jerk_factor)
    )
    try:
        return api.RelativeDynamicsFactor(vel, acc, jerk)
    except TypeError:
        return api.RelativeDynamicsFactor(vel)


def _braking_distance(speed, acceleration, a_limit, j_limit):
    """Integrate a jerk-limited ramp down, optional plateau, then ramp to zero."""
    a = float(np.clip(acceleration, -a_limit, a_limit))
    # At the end of a deceleration ramp the original segment is already stopping.
    if a < 0 and speed <= a * a / (2 * j_limit):
        return float("inf")
    peak = min(a_limit, np.sqrt(j_limit * speed + 0.5 * a * a))
    ramp = (peak + a) / j_limit
    cruise = max(0.0, (speed + (a * a / 2 - peak * peak) / j_limit) / peak)
    x = 0.0
    for dt, jerk in ((ramp, -j_limit), (cruise, 0.0), (peak / j_limit, j_limit)):
        x += dt * (speed + dt * (a / 2 + jerk * dt / 6))
        speed += dt * (a + jerk * dt / 2)
        a += jerk * dt
    return x


def _translation_stop(raw, goal, limits):
    """Shorten a straight segment using Franky's local waypoint reference frame."""
    if limits is None or goal is None:
        return None
    pose = np.asarray(raw.O_T_EE_c.matrix)
    rotation = pose[:3, :3]
    velocity = rotation.T @ np.asarray(raw.O_dP_EE_c.linear)
    acceleration = rotation.T @ np.asarray(raw.O_ddP_EE_c.linear)
    remaining = rotation.T @ (goal[:3, 3] - pose[:3, 3])
    if not np.isfinite([velocity, acceleration, remaining]).all():
        return None
    if not np.allclose(rotation, goal[:3, :3], atol=1e-5, rtol=0):
        return None
    axis = int(np.argmax(np.abs(velocity)))
    speed = abs(velocity[axis])
    if speed < 1e-6 or velocity[axis] * remaining[axis] <= 0:
        return None
    # Franky synchronizes time across axes, so the velocity need not be parallel
    # to the endpoint vector. Brake along the tangent within each axis's travel.
    distance = _braking_distance(speed, np.sign(velocity[axis]) * acceleration[axis], *limits)
    # Budget three control ticks for sampling and submitting a replacement.
    # Bound this allowance by the original segment even during deceleration.
    offset = velocity * (distance / speed + 0.003) if np.isfinite(distance) else remaining
    offset = np.clip(offset, np.minimum(remaining, 0), np.maximum(remaining, 0))
    target = pose.copy()
    world_offset = rotation @ offset
    world_remaining = goal[:3, 3] - pose[:3, 3]
    target[:3, 3] += np.clip(
        world_offset, np.minimum(world_remaining, 0), np.maximum(world_remaining, 0)
    )
    return target


def move_cartesian(
    arm: Any,
    command: np.ndarray,
    duration_s: float,
    check: Callable[[Any], None],
    *,
    motion_log: Path | None = None,
    holding: bool = False,
    update=None,
) -> Any:
    """Execute one absolute controller-frame Cartesian trajectory."""
    api = arm._franky
    motion_vel = dynamics_factor(duration_s) * (
        HOLDING_DYNAMICS_SCALE if holding else 1.0
    )
    dynamics = make_relative_dynamics(api, motion_vel)
    # Read limits before control starts. Use the same dynamics for replacement.
    robot = arm._robot
    stop_goal = command
    limits = None
    if hasattr(robot, "translation_acceleration_limit"):
        scale = robot.relative_dynamics_factor
        limits = (
            robot.translation_acceleration_limit.get() * scale.acceleration * dynamics.acceleration,
            robot.translation_jerk_limit.get() * scale.jerk * dynamics.jerk,
        )
        if not all(np.isfinite(x) and x > 0 for x in limits):
            raise ValueError("Invalid Franky translation limits")
    # Keep the initial setpoint constant while FCI starts accepting commands.
    # A relative identity holds the current pose within the same native motion.
    start = api.CartesianState(api.RobotPose(api.Affine(np.eye(4))))
    target = api.CartesianState(api.RobotPose(api.Affine(command)))
    motion = api.CartesianWaypointMotion(
        [
            api.CartesianWaypoint(
                start,
                api.ReferenceType.Relative,
                hold_target_duration=api.Duration(START_HOLD_MS),
            ),
            api.CartesianWaypoint(target, api.ReferenceType.Absolute),
        ],
        relative_dynamics_factor=dynamics,
    )

    def redirect(command):
        nonlocal stop_goal
        # Same control session and dynamics. Never insert a second startup hold.
        # A queued continuation must pass through the original endpoint.
        targets = command if isinstance(command, tuple) else (command,)
        replacement = api.CartesianWaypointMotion(
            [
                api.CartesianWaypoint(
                    api.CartesianState(api.RobotPose(api.Affine(pose))),
                    api.ReferenceType.Absolute,
                )
                for pose in targets
            ],
            relative_dynamics_factor=dynamics,
        )
        if not arm._robot.is_in_control:
            return False
        arm._robot.move(replacement, asynchronous=True)
        stop_goal = targets[0] if len(targets) == 1 else None
        return True

    def stop_motion():
        target = _translation_stop(robot.state, stop_goal, limits)
        # Keep the previous relative hold for rotations and unverified segments.
        relative = target is None
        waypoint = api.CartesianWaypoint(
            api.CartesianState(api.RobotPose(api.Affine(np.eye(4) if relative else target))),
            api.ReferenceType.Relative if relative else api.ReferenceType.Absolute,
            hold_target_duration=api.Duration(STOP_HOLD_MS),
        )
        return api.CartesianWaypointMotion(
            [waypoint], relative_dynamics_factor=dynamics
        )

    def execute(check_state, sample_stop=None):
        def monitor(raw):
            check_state(raw)
            if update is not None and raw.robot_mode == api.RobotMode.Move:
                update(raw, redirect)

        return run_native(
            arm._robot,
            motion,
            monitor,
            api.RobotMode.Idle,
            observer_stop_motion=stop_motion,
            sample_stop=sample_stop,
        )

    if motion_log is None:
        return execute(check)

    from .fault_trace import MotionTrace

    trace = MotionTrace(motion_log, arm._robot.fci_hostname)

    samples = []

    def checked_state(raw):
        if metrics.path and len(samples) < 4096:
            samples.append(raw)
        trace.observe(raw)
        check(raw)

    try:
        result = execute(checked_state, trace.observe)
    except Exception as exc:
        # Native control has stopped before any disk I/O.
        trace.write(exc, arm._robot)
        raise
    else:
        trace.write(None, arm._robot)
        return result
    finally:
        trace.close()
        if metrics.path and samples:
            try:
                xyz = np.array([s.O_T_EE.matrix[:3, 3] for s in samples])
                metrics.log(
                    "travel",
                    seq=getattr(metrics.local, "seq", None),
                    samples=len(samples),
                    ee_path_m=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
                    sample_s=(samples[-1].time.to_msec() - samples[0].time.to_msec())
                    / 1000,
                    capped=len(samples) == 4096,
                )
            except Exception:
                metrics.log("missing_travel", seq=getattr(metrics.local, "seq", None))
