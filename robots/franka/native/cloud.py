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

"""Launch the Franka Lento worker from the robot host over SSH."""

import argparse
import json
import math
import os
import select
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from robots.franka.native import wire
from robots.franka.native.server import open_native
from rpent import experiment_metrics as metrics
from rpent.session import EnvState
from rpent.stateless.ablation import PROFILES
from rpent.utils.rpc.http_rpc import _from_json, _NumpyEncoder
from rpent.utils.rpc.rpc_facade import make_error_response


def worker_command(args, path):
    """Build the GPU-side RPent command without forwarding hardware flags."""
    command = [
        ".venv-franka-real/bin/rpent",
        "--robot",
        "franka",
        "--robot-config",
        args.worker_config,
        "--env-endpoint",
        "unix:" + path,
        "--planner",
        "stateless",
        "--policy-mode",
        "code",
        "--stateless-backend",
        "api",
        "--no-am",
        "--ruainfer-url",
        args.ruainfer_url,
        "--franka-task=" + args.franka_task,
        "--async-observer" if args.async_observer else "--no-async-observer",
    ]
    if args.async_observer:
        if args.observer_mid_act:
            command.extend(
                [
                    "--observer-mid-act-poll-interval-s",
                    str(args.observer_mid_act_poll_interval_s),
                    "--observer-mid-act-min-steps",
                    str(args.observer_mid_act_min_steps),
                ]
            )
        else:
            command.append("--no-observer-mid-act")
    if args.franka_reference_image:
        command.extend(["--franka-reference-image", args.franka_reference_image])
    if metrics.path:
        command[:1] = [
            "env",
            "FRANKA_METRICS_FILE=" + Path(metrics.path).parent.name + ".jsonl",
            "FRANKA_METRICS_URL=http://127.0.0.1:26793/metrics",
            ".venv-franka-real/bin/python",
            "-c",
            "from rpent.experiment_metrics import worker;raise SystemExit(worker())",
        ]
    if metrics.path and os.getenv("FRANKA_COLD_TRIAL") == "1":
        command[4:6] = ["-m", "rpent.cold_trial"]
    if args.continuous_planner or args.ablation:
        command.extend(["--no-code-explanation", "--max-tokens", "144"])
    if args.continuous_planner and not args.ablation:
        command = ["env", "RPENT_CONTINUOUS_PLANNER=1", *command]
    if args.ablation:
        command = [
            "env",
            "RPENT_ABLATION=" + args.ablation,
            "RPENT_VIDEO_HZ=" + str(PROFILES[args.ablation].video_hz),
            "RPENT_CONTINUOUS_PLANNER=" + str(int(args.continuous_planner)),
            *command,
        ]
    return command


@contextmanager
def ssh(args, command, *, terminal):
    """Own one outbound SSH child for the duration of this run."""
    remote = (
        f"cd {shlex.quote(args.worker_root)} && "
        'export PATH="$PWD/.venv-franka-real/bin:$HOME/.local/bin:$PATH" '
        'OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}" && exec ' + shlex.join(command)
    )
    child = subprocess.Popen(
        [
            "ssh",
            "-t" if terminal else "-T",
            *([] if terminal else ["-S", "none"]),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=3",
            "--",
            args.worker,
            remote,
        ],
        stdin=None if terminal else subprocess.PIPE,
        stdout=None if terminal else subprocess.PIPE,
    )
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
        child.wait()
        if not terminal:
            child.stdin.close()
            child.stdout.close()


class EdgeFrames:
    """Keep paired RGB-D and measured state on the robot host for one session."""

    def __init__(self, directory, *, reuse=False):
        self.state = EnvState(directory)
        self.allow_reuse = reuse
        self.capture_lock = threading.Lock()
        self.track_lock = threading.Lock()
        self.tracked = {}
        self.endpoint = None

    def capture(self, facade, seq):
        self.endpoint = None
        started = time.monotonic()
        with self.capture_lock:
            obs = dict(facade._dispatch("env.get_observation", (), {}))
            meta = facade._dispatch("env.get_camera_meta", (), {})
        robot = facade._dispatch("env.get_robot_state", (), {})
        depths = {}
        for key, name in (
            ("main_depths", "wrist_depth.npy"),
            ("extra_view_depths", "camera_depth.npy"),
        ):
            depth = obs.pop(key, None)
            if depth is not None:
                depths[name] = depth[0] if depth.ndim == 3 else depth
        with self.state.record_step(state=robot, command={"seq": seq}) as idx:
            for name, array in depths.items():
                self.state.save(name, array, step=idx)
            self.state.save("camera_meta.json", meta, step=idx)
            self.state.save("robot.json", robot, step=idx)
        if getattr(self, "anchors", None) is not None:
            from .anchors import Frame

            self.anchors.seed(
                idx,
                Frame(
                    metrics.local.frame_ns,
                    obs["extra_view_images"][0],
                    depths["camera_depth.npy"],
                    meta,
                    True,
                ),
            )
        obs.update(edge_frame=idx, edge_depths=list(depths), paired_state=robot)
        if seq < 0:
            self.endpoint = (started, obs)
        return obs, meta

    def compare(self, idx, live):
        if self.endpoint is None:
            return {"reason": "not_endpoint"}
        started, obs = self.endpoint
        age = time.monotonic() - started
        info = {"age_s": age}
        if idx != obs["edge_frame"]:
            return dict(info, reason="different_frame")
        if age > 0.6:
            return dict(info, reason="expired")
        current = live["paired_state"]["raw_base_state"]
        old = obs["paired_state"]["raw_base_state"]
        if "active_translation" in current:
            return dict(info, reason="moving")
        if current["gripper"] != old["gripper"]:
            return dict(
                info,
                reason="gripper",
                changed=[
                    k
                    for k, v in current["gripper"].items()
                    if v != old["gripper"].get(k)
                ],
            )
        if not np.allclose(current["tcp_pose"], old["tcp_pose"], atol=0.0005, rtol=0):
            return dict(info, reason="pose")
        for key in ("main_images", "extra_view_images"):
            a, b = obs[key], live[key]
            if a.shape != b.shape or a.shape[-3:] != (512, 512, 3):
                return dict(info, reason="shape")
            delta = np.abs(a.astype(np.int16) - b).reshape(-1, 64, 8, 64, 8, 3)
            score = float(delta.mean(axis=(2, 4, 5)).max())
            info[key] = score
            if score > 12:
                return dict(info, reason=key)
        return dict(info, reason="match")

    def tracking_frame(self, backend, seq):
        """Pair depth to a planner image without replacing the executor's frame."""
        with self.capture_lock:
            obs = dict(backend.get_observation())
            meta = backend.get_camera_meta()
            robot = backend.get_robot_state(planner=True)
        depths = {
            "main": obs.pop("main_depths", None),
            "extra_0": obs.pop("extra_view_depths", None),
        }
        with self.track_lock:
            self.tracked[seq] = (robot, meta, depths)
            while len(self.tracked) > 3:
                self.tracked.pop(next(iter(self.tracked)))
        return dict(obs, tracking_id=seq, planner_state=robot)

    def project_track(self, frame_id, camera, row, col):
        from robots.franka import perception as p

        with self.track_lock:
            sample = self.tracked.get(frame_id)
        if sample is None:
            return {"error": "expired"}
        robot, meta, depths = sample
        wrist = camera == "wrist"
        alias = "wrist" if wrist else "third_person"
        key, _ = p._resolve_camera_alias(meta, alias)
        depth = depths.get(key)
        if depth is None:
            return {"error": "missing_depth"}
        if wrist and "active_translation" in robot["raw_base_state"]:
            return {"error": "moving_wrist"}
        calibration = p.load_calibration_bundle(require_wrist=wrist)
        return p._project_view_to_base(
            meta=meta,
            state=self.state,
            step_idx=frame_id,
            camera_alias=alias,
            row=row,
            col=col,
            t_camera_target=calibration["wrist" if wrist else "external"]["matrix"],
            target_frame="tcp" if wrist else "base",
            t_base_tcp=p.pose7_to_matrix(p._tcp_pose(robot)),
            depth_cache={
                key: (depth[0] if depth.ndim == 3 else depth, Path("planner_snapshot"))
            },
        )

    def fetch(self, method, frame_id, **kw):
        from robots.franka.perception import back_project

        if (
            type(frame_id) is not int
            or frame_id < 0
            or self.state.get().step_idx != frame_id
        ):
            raise ValueError("Expired edge frame")
        if method == "edge.depth":
            name = kw["name"]
            if name not in {"camera_depth.npy", "wrist_depth.npy"}:
                raise ValueError("Unknown depth artifact")
            return {"main_depths": self.state.load(name, step=frame_id)}
        return back_project(
            state=self.state,
            step=frame_id,
            camera=kw["camera"],
            row=kw["row"],
            col=kw["col"],
        ).to_dict()


class _VideoWindow:
    """Bound video backlog independently of motion and depth requests."""

    def __init__(self):
        self.pending = {}
        self.limit = 2
        self.fast = 0

    def ready(self, now):
        if self.pending and now - min(self.pending.values()) >= 250_000_000:
            self.limit, self.fast = 1, 0
        return len(self.pending) < self.limit

    def ack(self, seq, now):
        start = self.pending.pop(seq, None)
        if start is None:
            return
        elapsed = now - start
        if elapsed >= 250_000_000:
            self.limit, self.fast = 1, 0
        elif self.limit == 1:
            self.fast = self.fast + 1 if elapsed < 200_000_000 else 0
            if self.fast >= 3:
                self.limit, self.fast = 2, 0


def serve(
    channel,
    worker,
    facade,
    *,
    overlap=True,
    image_channel=None,
    edge=None,
    otg=False,
    video_hz=0,
    motion_context=False,
    state_receipts=False,
):
    """Dispatch ordinary calls in order, with independent observation and stop lanes."""
    write_lock = threading.Lock()
    image_lock = threading.Lock()
    failed = threading.Event()
    closing = threading.Event()

    last_meta = None
    video_thread = None
    window = _VideoWindow()
    video_lock = threading.Lock()

    def send(payload, seq=None):
        if seq is not None and image_channel is not None:
            images.submit(write, image_channel, image_lock, payload, seq)
        else:
            write(channel, write_lock, payload, seq)

    def write(pipe, lock, payload, seq):
        try:
            with lock:
                if closing.is_set():
                    return
                sent = time.monotonic_ns()
                view = memoryview(payload)
                while view:
                    view = view[os.write(pipe.stdin.fileno(), view) :]
                if seq is not None:
                    metrics.log("send", seq=seq, start_ns=sent, bytes=len(payload))
        except OSError:
            if not closing.is_set():
                failed.set()

    def pack(seq, method, codec, response):
        if metrics.path:
            response["_bench_ack"] = True
        start = time.monotonic_ns()
        data = codec.encode(seq, response)
        metrics.log(
            "frame",
            seq=seq,
            method=method,
            frame_ns=getattr(metrics.local, "frame_ns", None),
            pack_s=(time.monotonic_ns() - start) / 1e9,
            bytes=len(data),
        )
        return data

    def video():
        """Send paired RGB/state on the image lane. Drop ticks under backpressure."""
        trail = deque(maxlen=5)
        last_motion = None
        period = 1 / video_hz
        due = time.monotonic()
        seq = 1_000_000_000
        try:
            while not closing.wait(max(0, due - time.monotonic())):
                due += period
                if due <= time.monotonic():
                    due = time.monotonic() + period
                with video_lock:
                    if not window.ready(time.monotonic_ns()):
                        metrics.log("video_drop", reason="in_flight")
                        continue
                metrics.local.frame_ns = None
                before = time.monotonic_ns()
                rgb = facade._dispatch("env.get_live_frames", (), {})
                stamp = metrics.local.frame_ns or before
                sample_ns = time.monotonic_ns()
                state = facade._backend.get_robot_state(planner=True)
                if motion_context:
                    raw = state["raw_base_state"]
                    mid = raw.get("motion_id")
                    if mid != last_motion:
                        trail.clear()
                        last_motion = mid
                    if mid is not None:
                        trail.append((sample_ns, list(raw["tcp_pose"][:3])))
                        raw["tcp_samples"] = list(trail)
                if closing.is_set():
                    return
                seq += 1
                metrics.local.frame_ns = stamp
                payload = pack(
                    seq,
                    "env.get_live_frames",
                    wire.VIDEO,
                    {
                        "ok": True,
                        "_video_ns": stamp,
                        "result": {**rgb, "planner_state": state},
                    },
                )
                with video_lock:
                    window.pending[seq] = time.monotonic_ns()
                send(payload, seq)
        except Exception as exc:
            if not closing.is_set():
                metrics.log("video_error", error=str(exc))
                failed.set()

    def observation(seq, reuse_id=None):
        nonlocal last_meta
        try:
            metrics.local.frame_ns = None
            if edge is None:
                result = facade._dispatch("env.get_observation", (), {})
                meta = facade._dispatch("env.get_camera_meta", (), {})
            else:
                if (
                    reuse_id is not None
                    and edge.allow_reuse
                    and edge.endpoint is not None
                ):
                    live = facade._dispatch("env.get_live_frames", (), {})
                    live["paired_state"] = facade._dispatch(
                        "env.get_robot_state", (), {}
                    )
                    info = edge.compare(reuse_id, live)
                    if info["reason"] == "match":
                        edge.endpoint = None
                        metrics.log(
                            "edge_reuse",
                            seq=seq,
                            frame_id=reuse_id,
                            reused=True,
                            **info,
                        )
                        return wire.FULL.encode(
                            seq, {"ok": True, "result": {"reused": reuse_id}}
                        )
                else:
                    info = None
                previous = edge.endpoint
                result, meta = edge.capture(facade, seq)
                if reuse_id is not None:
                    if info is None:
                        edge.endpoint = previous
                        try:
                            info = edge.compare(reuse_id, result)
                        finally:
                            edge.endpoint = None
                    metrics.log(
                        "edge_reuse",
                        seq=seq,
                        frame_id=reuse_id,
                        reused=False,
                        shadow=not edge.allow_reuse,
                        **info,
                    )
            signature = json.dumps(meta, sort_keys=True, cls=_NumpyEncoder)
            response = {"ok": True, "result": result}
            if signature != last_meta:
                response["calibration"] = meta
            data = pack(seq, "env.get_observation", wire.FULL, response)
            last_meta = signature
            return data
        except Exception as exc:
            return wire.FULL.encode(seq, make_error_response(exc))

    def reply(seq, method, args, kwargs, received):
        metrics.local.seq = seq
        metrics.local.frame_ns = None
        started = time.monotonic_ns()
        if method == "env.get_observation" and not args and set(kwargs) <= {"reuse_id"}:
            send(observation(seq, kwargs.get("reuse_id")), seq)
            return
        try:
            planner_frame = method == "env.get_live_frames" and kwargs.pop(
                "planner_frame", False
            )
            tracking = (
                planner_frame and kwargs.pop("tracking", False) and edge is not None
            )
            if method == "edge.extend_translation":
                if not otg or args:
                    raise ValueError("Continuous translation disabled")
                result = facade._backend.extend_translation(**kwargs)
            elif tracking:
                try:
                    result = edge.tracking_frame(facade._backend, seq)
                except Exception as exc:
                    metrics.log(
                        "track_capture_error", seq=seq, error=type(exc).__name__
                    )
                    tracking = False
                    result = facade._dispatch("env.get_live_frames", (), {})
            elif edge is not None and method == "edge.track_project":
                result = edge.project_track(**kwargs)
            elif edge is not None and method in {"edge.project", "edge.depth"}:
                result = edge.fetch(method, **kwargs)
            else:
                if edge is not None and method in {
                    "env.move_delta",
                    "env.rotate_delta",
                    "env.move_pose",
                    "env.reset",
                    "env.set_gripper",
                    "env.abort_motion",
                }:
                    edge.endpoint = None
                result = facade._dispatch(
                    method, tuple(_from_json(args)), _from_json(kwargs)
                )
            if planner_frame and not tracking:
                result["planner_state"] = facade._backend.get_robot_state(planner=True)
            if method in (
                "env.move_delta",
                "env.move_pose",
                "env.rotate_delta",
                "env.set_gripper",
                "env.abort_motion",
            ):
                detail = {
                    k: result[k]
                    for k in (
                        "start_tcp_pose",
                        "final_tcp_pose",
                        "target_tcp_pose",
                        "aborted",
                        "command_completed",
                        "target_reached",
                        "ok",
                    )
                    if isinstance(result, dict) and k in result
                }
                metrics.log(
                    "action",
                    seq=seq,
                    method=method,
                    received_ns=received,
                    start_ns=started,
                    detail=detail,
                )
            response = {"ok": True, "result": result}
            if (
                overlap
                and method
                in {
                    "env.move_delta",
                    "env.move_pose",
                    "env.rotate_delta",
                    "env.set_gripper",
                }
                and isinstance(result, dict)
                and result.get("ok") is True
                and result.get("command_completed") is True
                and result.get("target_reached", True) is True
                and not any(
                    result.get(k)
                    for k in ("aborted", "interrupted", "recovery", "error")
                )
            ):
                if state_receipts:
                    # Video already runs independently. Return measured feedback
                    # without scheduling another RGB-D capture on the action lane.
                    try:
                        measured = facade._backend.get_robot_state()
                    except Exception as exc:
                        # Preserve the action result; use normal full capture.
                        metrics.log("receipt_state_error", seq=seq, error=str(exc))
                        response["preview"] = True
                    else:
                        response["result"] = {**result, "_endpoint_state": measured}
                else:
                    response["preview"] = True
            codec = (
                wire.LIVE
                if method == "env.get_live_frames" and not planner_frame
                else wire.FULL
            )
            payload = (
                pack(seq, method, codec, response)
                if method == "env.get_live_frames"
                else codec.encode(seq, response)
            )
        except Exception as exc:
            metrics.log(
                "rpc_error",
                seq=seq,
                method=method,
                received_ns=received,
                start_ns=started,
                error=type(exc).__name__,
            )
            error = make_error_response(exc)
            send(wire.FULL.encode(seq, error))
            return
        send(payload, seq if method in {"env.get_live_frames", "edge.depth"} else None)
        # Start capturing at the confirmed endpoint while the worker processes
        # the receipt. Never wait for a second round trip to request this view.
        if response.get("preview") and not failed.is_set() and not closing.is_set():
            send(observation(-seq), -seq)

    eof = False
    buf = b""
    with (
        ThreadPoolExecutor(1) as images,
        ThreadPoolExecutor(1) as actions,
        ThreadPoolExecutor(1) as frames,
        ThreadPoolExecutor(1) as stops,
        ThreadPoolExecutor(1) as extensions,
    ):
        try:
            while (
                worker.poll() is None and not failed.is_set() and not closing.is_set()
            ):
                if image_channel is not None and image_channel.poll() is not None:
                    if image_channel.returncode:
                        failed.set()
                    break
                if not select.select([channel.stdout], [], [], 0.2)[0]:
                    continue
                data = os.read(channel.stdout.fileno(), 65536)
                if not data:
                    eof = True
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    seq, method, args, kwargs = json.loads(line)
                    received = time.monotonic_ns()
                    if method == "relay.closed" and seq == 0:
                        closing.set()
                        break
                    if (
                        method == "video.start"
                        and video_hz
                        and image_channel is not None
                    ):
                        send(
                            wire.FULL.encode(
                                seq, {"ok": True, "result": {"edge_ns": received}}
                            )
                        )
                        if video_thread is None:
                            video_thread = threading.Thread(
                                target=video, name="planner-video", daemon=True
                            )
                            video_thread.start()
                        continue
                    if method == "bench.ack" and seq == 0:
                        if video_hz:
                            with video_lock:
                                window.ack(args[0], received)
                        metrics.log("ack", seq=args[0], received_ns=received)
                        continue
                    pool = {
                        "env.abort_motion": stops,
                        "edge.extend_translation": extensions,
                        "env.get_live_frames": frames,
                        "edge.track_project": frames,
                    }.get(method, actions)
                    pool.submit(reply, seq, method, args, kwargs, received)
                if len(buf) > 65536:
                    raise ValueError("Oversized Franka request")
        finally:
            closing.set()
            facade._backend.abort_motion()
            if video_thread is not None:
                video_thread.join()
            facade._backend.shutdown()
            if not eof and channel.poll() is None:
                try:
                    channel.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    pass
            if eof and channel.wait(timeout=5) != 0:
                failed.set()
            if image_channel is not None and image_channel.poll() is None:
                image_channel.terminate()
            if channel.poll() is None:
                channel.terminate()
    if failed.is_set():
        raise ConnectionError("Lost Franka RPC channel")
    return worker.wait(timeout=10)


def parse_args(argv=None):
    """Parse robot-side options and the worker's inference settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, help="SSH host or configured alias")
    parser.add_argument(
        "--worker-root",
        default="RPent",
        help="Remote checkout relative to SSH home or absolute",
    )
    parser.add_argument("--worker-config", default="~/franka-native.yaml")
    parser.add_argument(
        "--robot-config", type=Path, default=Path.home() / "franka-native.yaml"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs") / datetime.now().strftime("%Y%m%d-%H%M%S_franka_native"),
    )
    parser.add_argument("--ruainfer-url", default="http://127.0.0.1:8080")
    parser.add_argument(
        "--ablation",
        choices=tuple(PROFILES),
        help="Select a fixed experiment profile instead of manual planner flags",
    )
    parser.add_argument("--continuous-planner", action="store_true")
    parser.add_argument("--franka-task", required=True)
    parser.add_argument("--franka-record-femto", action="store_true")
    parser.add_argument("--franka-pen-calibration", type=Path)
    parser.add_argument("--franka-board-z-m", type=float)
    parser.add_argument(
        "--franka-reference-image", help="Reference image on the worker"
    )
    parser.add_argument(
        "--async-observer", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--observer-mid-act", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--observer-mid-act-poll-interval-s", type=float, default=0.1)
    parser.add_argument("--observer-mid-act-min-steps", type=int, default=1)
    parser.add_argument(
        "--franka-observation-overlap",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.ablation:
        profile = PROFILES[args.ablation]
        if any(
            flag in argv
            for flag in (
                "--continuous-planner",
                "--async-observer",
                "--no-async-observer",
                "--observer-mid-act",
                "--no-observer-mid-act",
            )
        ):
            parser.error("--ablation controls planner and observer settings")
        if (
            not args.franka_observation_overlap
            or args.observer_mid_act_poll_interval_s != 0.1
            or args.observer_mid_act_min_steps != 1
        ):
            parser.error("--ablation requires default overlap and polling settings")
        args.continuous_planner = profile.continuous
        args.async_observer = profile.observer
    if args.continuous_planner and args.async_observer:
        parser.error("Continuous planning requires --no-async-observer")
    if not args.worker or args.worker.startswith("-") or not args.franka_task.strip():
        parser.error("Provide an SSH host and a nonempty task")
    interval = args.observer_mid_act_poll_interval_s
    if (
        not math.isfinite(interval)
        or interval < 0
        or args.observer_mid_act_min_steps < 1
    ):
        parser.error("Invalid observer interval or minimum step count")
    return args


def _relay_path(hello: str) -> str:
    if not hello:
        raise ConnectionError(
            f"Expected worker relay {wire.VERSION!r}, got EOF. Check SSH and the remote Python environment."
        )
    if not hello.startswith(wire.VERSION + " "):
        raise ConnectionError(
            f"Expected worker relay {wire.VERSION!r}, got {hello!r}. Check RPent versions on both hosts."
        )
    path = hello.split(" ", 1)[1]
    if not path.startswith("/") or not path.endswith("/env.sock"):
        raise ConnectionError("Expected a private worker socket")
    return path


def main():
    """Keep operator input on the worker TTY and data on a separate pipe."""
    args = parse_args()
    metrics.log(
        "config",
        ablation=args.ablation,
        conditions=asdict(PROFILES[args.ablation]) if args.ablation else None,
        continuous_planner=args.continuous_planner,
        async_observer=args.async_observer,
        mid_act=args.async_observer and args.observer_mid_act,
        poll_s=args.observer_mid_act_poll_interval_s,
        overlap=args.franka_observation_overlap,
    )
    if not sys.stdin.isatty():
        raise SystemExit("Run from an operator terminal")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with ExitStack() as stack:

        def relay():
            proc = stack.enter_context(
                ssh(
                    args,
                    [
                        ".venv-franka-real/bin/python",
                        "-m",
                        "robots.franka.native.stream",
                    ],
                    terminal=False,
                )
            )
            if not select.select([proc.stdout], [], [], 30)[0]:
                raise TimeoutError("Worker relay did not start")
            return proc, _relay_path(
                proc.stdout.readline(512).decode(errors="replace").strip()
            )

        channel, path = relay()
        command = worker_command(args, path)
        image_channel = edge = None
        if args.continuous_planner:
            from robots.franka.perception import load_calibration_bundle
            from robots.franka.runtime_config import set_robot_config_path

            set_robot_config_path(args.robot_config)
            load_calibration_bundle(require_wrist=False)
            image_channel, image_path = relay()
            command = ["env", "RPENT_IMAGE_SOCKET=" + image_path, *command]
            mode = os.environ.get(
                "RPENT_TRACKING", "prefetch" if args.continuous_planner else "off"
            )
            if args.ablation:
                mode = "prefetch" if PROFILES[args.ablation].prefetch else "off"
            if mode not in {"off", "shadow", "prefetch"}:
                raise ValueError("RPENT_TRACKING must be off, shadow or prefetch")
            command = ["env", "RPENT_TRACKING=" + mode, *command]
            edge = EdgeFrames(
                args.output_dir / "edge_depth",
                reuse=not args.ablation and os.getenv("RPENT_ENDPOINT_REUSE") == "1",
            )
            metrics.log("experiment", tracking=mode, endpoint_reuse=edge.allow_reuse)
        anchor_mode = args.ablation and PROFILES[args.ablation].anchors
        if anchor_mode:
            from .anchors import Anchors, Segmenter, server_command

            segment = Segmenter(
                stack.enter_context(ssh(args, server_command(), terminal=False))
            )
            stack.callback(segment.close)
        print(f"Franka hardware logs: {args.output_dir.resolve()}")
        facade = stack.enter_context(open_native(args))
        if args.ablation and PROFILES[args.ablation].live_edits:
            facade._backend.waypoint_queue = True
            facade._backend.config["gripper_speed_register"] = PROFILES[
                args.ablation
            ].gripper_speed
        if anchor_mode:
            anchors = Anchors(
                segment, facade._backend.cameras, PROFILES[args.ablation].local_roi
            )
            edge.anchors = facade._backend.anchors = anchors
            stack.callback(anchors.close)
            anchors.start()
        worker = stack.enter_context(ssh(args, command, terminal=True))
        facade._backend.otg_enabled = bool(
            args.ablation and PROFILES[args.ablation].otg
        )
        return serve(
            channel,
            worker,
            facade,
            overlap=args.franka_observation_overlap,
            image_channel=image_channel,
            edge=edge,
            otg=bool(args.ablation and PROFILES[args.ablation].otg),
            motion_context=bool(args.ablation and PROFILES[args.ablation].motion_context),
            video_hz=PROFILES[args.ablation].video_hz if args.ablation else 0,
            state_receipts=bool(args.ablation and PROFILES[args.ablation].state_receipts),
        )


if __name__ == "__main__":
    raise SystemExit(main())
