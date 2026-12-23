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

"""Offline checks for the robot-initiated Lento worker."""

import io
import json
import shlex
import struct
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from robots.franka.native import cloud, wire
from robots.franka.native.cloud import parse_args, serve, ssh, worker_command
from robots.franka.native.server import NativeFacade
from robots.franka.native.stream import WorkerClient
from rpent.utils.rpc.rpc_client import RpcError


def test_worker_flags(monkeypatch):
    """Only the worker receives the planner settings. Task text is a single argument."""
    task = "玉米 '$(echo test)'\nnext line"
    args = parse_args(
        [
            "--worker",
            "gpu",
            "--franka-task",
            task,
            "--franka-record-femto",
        ]
    )
    cmd = worker_command(args, "/env.sock")
    assert "--no-async-observer" in cmd
    assert "--franka-record-femto" not in cmd
    args.async_observer = True
    cmd = worker_command(args, "/env.sock")
    assert cmd[cmd.index("--observer-mid-act-poll-interval-s") + 1] == "0.1"
    assert cmd[cmd.index("--observer-mid-act-min-steps") + 1] == "1"
    args.observer_mid_act = False
    assert "--no-observer-mid-act" in worker_command(args, "/env.sock")
    popen = Mock()
    monkeypatch.setattr(subprocess, "Popen", popen)
    with ssh(args, cmd, terminal=True):
        argv = popen.call_args.args[0]
        assert "-t" in argv and "-R" not in argv and "-L" not in argv
        assert shlex.split(argv[-1].split("&& exec ", 1)[1]) == cmd
        assert "--franka-task=" + task in cmd


@pytest.mark.parametrize("disconnect", [False, True])
def test_live_channel(disconnect):
    """Exercise real pipes and Unix sockets without connecting to an arm."""
    arm = Mock()
    moving, stop = threading.Event(), threading.Event()
    arm.abort_motion.side_effect = stop.set
    arm.move_delta.side_effect = lambda **kw: moving.set() or stop.wait(5)
    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    arm.cameras.live_frames.return_value = {"rgb": frame}
    arm.get_robot_state.side_effect = ValueError("bad pose")
    worker = Mock()
    worker.poll.return_value = None
    worker.wait.return_value = 0
    with subprocess.Popen(
        [sys.executable, "-m", "robots.franka.native.stream"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as channel:
        path = channel.stdout.readline().decode().strip().split(" ", 1)[1]
        rpc = WorkerClient(path)
        with ThreadPoolExecutor(2) as pool:
            running = pool.submit(serve, channel, worker, NativeFacade(arm))
            try:
                assert rpc.call("healthz", timeout_s=3)["status"] == "ok"
                with pytest.raises(RpcError, match="bad pose"):
                    rpc.call("env.get_robot_state", timeout_s=3)
                move = pool.submit(
                    rpc.call,
                    "env.move_delta",
                    kwargs={"delta_xyz": np.zeros(3)},
                    timeout_s=6,
                )
                assert moving.wait(2)
                np.testing.assert_array_equal(
                    rpc.call("env.get_live_frames", timeout_s=3)["rgb"], frame
                )
                arm.get_robot_state.side_effect = None
                arm.get_robot_state.return_value = {
                    "raw_base_state": {"tcp_pose": [0.4, 0.0, 0.3, 1, 0, 0, 0]}
                }
                arm.cameras.live_frames.return_value = {
                    "main_images": frame,
                    "extra_view_images": frame[None],
                }
                live = rpc.call(
                    "env.get_live_frames", kwargs={"planner_frame": True}, timeout_s=3
                )
                assert live["planner_state"] == arm.get_robot_state.return_value
                assert live["extra_view_images"].shape == (1, 512, 512, 3)
                assert live["main_images"].shape == frame.shape
                assert not move.done()
                if disconnect:
                    channel.terminate()
                    with pytest.raises(ConnectionError):
                        move.result(timeout=3)
                else:
                    assert rpc.call("env.abort_motion", timeout_s=3)["ok"]
                    assert move.result(timeout=3)
            finally:
                rpc.close()
            if disconnect:
                with pytest.raises(ConnectionError, match="Lost Franka"):
                    running.result(timeout=5)
            else:
                assert running.result(timeout=5) == 0
            assert stop.is_set()
            arm.shutdown.assert_called_once()


def test_worker_client_close_ignores_enotconn_and_call_handles_future_timeout():
    import errno
    from concurrent.futures import TimeoutError as FutureTimeoutError
    from unittest.mock import MagicMock, patch

    class StubSock:
        def __init__(self):
            self.closed = False

        def shutdown(self, how):
            raise OSError(errno.ENOTCONN, "not connected")

        def close(self):
            self.closed = True

        def sendall(self, data):
            pass

    client = WorkerClient.__new__(WorkerClient)
    from rpent.utils.rpc.rpc_client import RpcClient

    RpcClient.__init__(client)
    client.sock = StubSock()
    client.lock = threading.Lock()
    client.pending = {}
    client.seq = 0
    client.generation = 0
    client.preview = None
    client.calibration = None

    with patch("robots.franka.native.stream.Future") as mock_future_cls:
        mock_future = MagicMock()
        mock_future.result.side_effect = FutureTimeoutError()
        mock_future.done.return_value = False
        mock_future_cls.return_value = mock_future
        with pytest.raises(FutureTimeoutError):
            client.call("healthz", timeout_s=0.01)

    assert client.sock.closed is True
    assert client.pending == {}
    mock_future.set_exception.assert_called_once()


def test_rgbd_wire():
    """Depth stays bit-exact, including invalid values. Only live RGB shrinks."""

    rgb = np.full((512, 512, 3), [213, 80, 41], np.uint8)
    depth = np.arange(640 * 480, dtype=np.float32).reshape(480, 640)
    depth[0, :4] = [np.nan, np.inf, -np.inf, -0.0]
    obs = {
        "main_images": rgb,
        "extra_view_images": rgb[None],
        "main_depths": depth,
        "extra_view_depths": depth[None],
    }
    frame = wire.FULL.encode(7, {"ok": True, "result": obs})
    assert b"__ndarray__" not in frame
    assert len(frame) < depth.nbytes
    seq, response = wire.FULL.receive(io.BytesIO(frame))
    assert seq == 7
    for name, original in obs.items():
        value = response["result"][name]
        assert value.shape == original.shape and value.dtype == original.dtype
        if "depth" in name:
            assert value.tobytes() == original.tobytes()
        else:
            np.testing.assert_allclose(value, original, atol=3)
    _, live = wire.FULL.receive(
        io.BytesIO(wire.LIVE.encode(8, {"result": {"extra_view_images": rgb[None]}}))
    )
    assert live["result"]["extra_view_images"].shape == (1, 336, 336, 3)
    with pytest.raises(EOFError):
        wire.FULL.receive(io.BytesIO(frame[:-1]))


@pytest.mark.parametrize(
    "overlap,success,compact",
    [(True, True, False), (False, True, False), (True, False, False),
     (True, True, True), (True, False, True)]
)
def test_endpoint_preview(overlap, success, compact):
    """Prefetch once per confirmed action and refresh calibration on change."""
    ready = threading.Event()
    arm = Mock()
    arm.move_delta.return_value = {
        "ok": True,
        "command_completed": True,
        "target_reached": success,
    }
    arm.get_robot_state.return_value = {"raw_base_state": {"gripper_open": True}}
    arm.get_camera_meta.return_value = {"fx": 503}

    def capture():
        ready.set()
        return {"main_depths": np.ones((4, 5), np.float32)}

    arm.get_observation.side_effect = capture
    worker = Mock()
    worker.poll.return_value = None
    worker.wait.return_value = 0
    with subprocess.Popen(
        [sys.executable, "-m", "robots.franka.native.stream"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as channel:
        path = channel.stdout.readline().decode().strip().split(" ", 1)[1]
        rpc = WorkerClient(path)
        with ThreadPoolExecutor(1) as executor:
            job = executor.submit(
                serve, channel, worker, NativeFacade(arm), overlap=overlap,
                state_receipts=compact,
            )
            try:
                receipt = rpc.call("env.move_delta", kwargs={"delta_xyz": [0, 0, 0]}, timeout_s=3)
                if compact and success:
                    assert receipt["_endpoint_state"] == arm.get_robot_state.return_value
                else:
                    assert "_endpoint_state" not in receipt
                if overlap and success and not compact:
                    assert ready.wait(2)
                else:
                    assert not ready.is_set()
                assert rpc.call("env.get_observation", timeout_s=3)[
                    "main_depths"
                ].shape == (4, 5)
                assert arm.get_observation.call_count == 1
                assert rpc.call("env.get_camera_meta") == {"fx": 503}
                assert arm.get_camera_meta.call_count == 1
                rpc.call("env.get_observation")
                assert rpc.call("env.get_camera_meta") == {"fx": 503}
                arm.get_camera_meta.return_value = {"fx": 511}
                rpc.call("env.get_observation")
                assert rpc.call("env.get_camera_meta") == {"fx": 511}
                assert arm.get_observation.call_count == 3
                assert arm.get_camera_meta.call_count == 3
                if overlap and success:
                    if compact:
                        arm.get_robot_state.side_effect = RuntimeError("sample failed")
                    ready.clear()
                    rpc.call(
                        "env.move_delta", kwargs={"delta_xyz": [0, 0, 0]}, timeout_s=3
                    )
                    assert ready.wait(2)
                    rpc.call("env.abort_motion", timeout_s=3)
                    rpc.call("env.get_observation", timeout_s=3)
                    assert arm.get_observation.call_count == 5
            finally:
                rpc.close()
            assert job.result(timeout=5) == 0


def test_close_during_prefetch():
    """A completed action may leave an unread preview when the worker exits."""
    started, release, stopping = threading.Event(), threading.Event(), threading.Event()

    def capture():
        started.set()
        release.wait(5)
        return {"main_depths": np.ones((4, 5), np.float32)}

    arm = Mock()
    arm.move_delta.return_value = {"ok": True, "command_completed": True}
    arm.get_camera_meta.return_value = {}
    arm.get_observation.side_effect = capture
    arm.shutdown.side_effect = stopping.set
    worker = Mock()
    worker.poll.return_value = None
    worker.wait.return_value = 0
    with (
        subprocess.Popen(
            [sys.executable, "-m", "robots.franka.native.stream"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as channel,
        ThreadPoolExecutor(1) as executor,
    ):
        path = channel.stdout.readline().decode().strip().split(" ", 1)[1]
        rpc = WorkerClient(path)
        job = executor.submit(serve, channel, worker, NativeFacade(arm), overlap=True)
        try:
            rpc.call("env.move_delta", kwargs={"delta_xyz": [0, 0, 0]}, timeout_s=3)
            assert started.wait(2)
            rpc.close()
            assert stopping.wait(2)
            assert channel.wait(timeout=2) == 0
        finally:
            release.set()
            rpc.close()
        assert job.result(timeout=5) == 0


def test_invalid_camera_attachments():
    with pytest.raises(ValueError, match="RGB"):
        wire.FULL.encode(1, {"result": {"main_images": np.zeros((4, 3), np.uint8)}})

    for key, shape, error in [
        ("main_images", [4, 3], "RGB"),
        ("main_images", [4, 5, 1], "RGB"),
        ("main_depths", [4, 5], "Invalid compressed array"),
    ]:
        header = json.dumps([1, {"result": {}}, [[key, shape, "uint8", 3]]]).encode()
        frame = struct.pack(">I", len(header)) + header + b"bad"
        with pytest.raises(ValueError, match=error):
            wire.FULL.receive(io.BytesIO(frame))


@pytest.mark.parametrize("hello", ["", "old-version /tmp/env.sock"])
def test_relay_handshake_error(hello):
    with pytest.raises(ConnectionError) as exc:
        cloud._relay_path(hello)
    assert wire.VERSION in str(exc.value)
    assert (hello or "EOF") in str(exc.value)


def test_split_lanes_and_edge_projection(tmp_path, monkeypatch):
    """Exercise both sockets, paired capture, pixel projection and stale rejection."""
    from contextlib import ExitStack

    from robots.franka import perception
    from robots.franka.env_client import FrankaEnvClient
    from robots.franka.tools import dump_state
    from rpent.session import EnvState

    monkeypatch.setattr(
        perception,
        "load_calibration_bundle",
        lambda **kw: {k: {"matrix": np.eye(4)} for k in ("external", "wrist")},
    )
    arm = Mock()
    rgb = np.zeros((512, 512, 3), np.uint8)
    depth = np.full((512, 512), 0.8, np.float32)
    rgb_pair = {"main_images": rgb, "extra_view_images": rgb[None]}
    arm.get_observation.return_value = {
        **rgb_pair,
        "main_depths": depth,
        "extra_view_depths": depth[None],
    }
    arm.cameras.live_frames.return_value = rgb_pair
    pose = [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0]
    arm.get_robot_state.return_value = {
        "raw_base_state": {"tcp_pose": pose, "gripper": {}}
    }
    camera = {
        "intrinsic_K": [[500, 0, 256], [0, 500, 256], [0, 0, 1]],
        "rgb_size": [512, 512],
    }
    arm.get_camera_meta.return_value = {
        "observation_camera_map": {"main": "wrist", "extra_0": "external"},
        "cameras": {"external": camera, "wrist": camera},
    }
    arm.move_delta.return_value = {"ok": True, "command_completed": True}
    worker = Mock()
    worker.poll.return_value = None
    worker.wait.return_value = 0
    edge = cloud.EdgeFrames(tmp_path / "edge", reuse=True)
    with ExitStack() as stack:

        def relay():
            proc = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, "-m", "robots.franka.native.stream"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            )
            return proc, proc.stdout.readline().decode().strip().split(" ", 1)[1]

        ctrl, path = relay()
        image, image_path = relay()
        monkeypatch.setenv("RPENT_IMAGE_SOCKET", image_path)
        rpc = WorkerClient(path)
        pool = stack.enter_context(ThreadPoolExecutor(1))
        run = pool.submit(
            serve, ctrl, worker, NativeFacade(arm), edge=edge, image_channel=image
        )
        env = FrankaEnvClient.__new__(FrankaEnvClient)
        env._client = rpc
        env._last_obs_lock = threading.Lock()
        env._last_states = None
        state = EnvState(tmp_path / "cloud")

        def step(action):
            return dump_state(
                Mock(env=env),
                state,
                command={"action": action},
                result=None,
                elapsed_s=None,
            )

        try:
            rpc.call("env.move_delta", kwargs={"delta_xyz": [0, 0, 0]})
            record = step("move_delta")
            assert arm.get_robot_state.call_count == 1
            assert "main_depths" not in env.last_obs
            assert step("locate_move_target").step_idx == record.step_idx
            idx = record.state["edge_frame"]
            live = env.planner_frame(tracking=True)
            assert "main_depths" not in live
            for view, z in (("third_person", 0.8), ("wrist", 0.9)):
                shadow = env.edge_call(
                    "edge.track_project",
                    live["tracking_id"],
                    camera=view,
                    row=256,
                    col=256,
                )
                assert shadow["point_base"] == pytest.approx([0, 0, z])
                point = env.edge_call(
                    "edge.project", idx, camera=view, row=256, col=256
                )
                assert point.get("point_base") == pytest.approx([0, 0, z]), point
            assert np.array_equal(
                env.edge_call("edge.depth", idx, name="camera_depth.npy")[
                    "main_depths"
                ],
                depth,
            )
            rpc.call("env.move_delta", kwargs={"delta_xyz": [0, 0, 0]})
            record = step("move_delta")
            arm.cameras.live_frames.return_value = {
                **rgb_pair,
                "main_images": 255 - rgb,
            }
            assert step("locate_move_target").step_idx > record.step_idx
            with pytest.raises(RpcError, match="Expired"):
                env.edge_call("edge.project", idx, camera="wrist", row=0, col=0)
        finally:
            rpc.close()
        assert run.result(timeout=5) == 0


def test_shadow_target_handoff_and_late_response():
    from robots.franka.stateless import ShadowGrounding, _visual_key

    first = "r = robo.move_pose(target={'query':'corn'})"
    second = "r = robo.move_pose(target={'query':'plate'})"
    running, release = threading.Event(), threading.Event()

    def ground(*args, **kwargs):
        running.set()
        assert release.wait(3)
        return Mock(found=True, point_xy=(3, 4))

    env = Mock()
    tracker = ShadowGrounding(env, Mock(ground=ground))
    try:
        tracker.update("replace", None, [first, second], False)
        ticket = tracker.ticket()
        tracker.update("claim", first, [second], False)
        tracker.offer(
            ticket,
            {"extra_view_images": np.zeros((1, 8, 8, 3), np.uint8), "tracking_id": 4},
        )
        assert running.wait(2)
        tracker.update("replace", first, [second], False)
        assert tracker.key == _visual_key(first)
        tracker.consume(_visual_key(first), [0, 0, 1], 0, tracker.begin_read())
        assert tracker.key == _visual_key(second)
        release.set()
        tracker.pool.submit(lambda: None).result(2)
        assert tracker.sample is None and not env.edge_call.called
        assert _visual_key("robo.move_pose(target=x)") is None
    finally:
        release.set()
        tracker.close()


def test_ground_prefetch_validates_execution_image_and_depth(monkeypatch):
    from robots.franka.stateless import ShadowGrounding, _visual_key

    monkeypatch.setenv("RPENT_TRACKING", "prefetch")
    env = Mock()
    env.edge_call.return_value = {"point_base": [0.5, 0.1, 0.3]}
    tracker = ShadowGrounding(
        env, Mock(ground=Mock(return_value=Mock(found=True, point_xy=(50, 50))))
    )
    code = "robo.move_pose(target={'query':'corn'})"
    key = _visual_key(code)
    rgb = np.zeros((100, 100, 3), np.uint8)
    try:
        tracker.update("replace", None, [code], False)
        tracker.offer(tracker.ticket(), {"tracking_id": 1, "extra_view_images": [rgb]})
        tracker.pool.submit(lambda: None).result(2)
        tracker.update("claim", code, [], False)
        sample = tracker.begin_read()
        project = Mock(return_value={"point_base": [0.5, 0.1, 0.302]})

        def check():
            return tracker.validate_pixel(key, sample, lambda: rgb, project)

        xyz, reason = check()
        assert reason == "hit" and xyz[2] == 0.302
        project.assert_called_once_with(camera="third_person", row=50, col=50)
        rgb[48:56, 48:56] = 255
        assert check()[1] == "changed"
        rgb.fill(0)
        project.return_value = {"point_base": [0.5, 0.1, 0.32]}
        assert check()[1] == "drift"
        project.return_value = {"error": "missing_depth"}
        assert check()[1] == "depth"
        assert (
            tracker.validate_pixel(
                ("plate", "agentview", "locate"), sample, lambda: rgb, project
            )[0]
            is None
        )
        tracker.sample = sample = (1, 0, [0.5, 0.1, 0.3])
        assert check()[1] == "expired"
    finally:
        tracker.close()


@pytest.mark.parametrize("group", list("ABCDEFGHIJKLMNOPQRSTUVWX"))
def test_ablation_worker(group, monkeypatch):
    monkeypatch.setattr(cloud.metrics, "path", "/tmp/episode/edge.jsonl")
    monkeypatch.setenv("FRANKA_COLD_TRIAL", "1")
    args = parse_args(
        ["--worker", "gpu", "--franka-task", "trial", "--ablation", group]
    )
    cmd = worker_command(args, "/env.sock")
    assert ("--async-observer" in cmd) == (group == "B")
    assert ("--observer-mid-act-poll-interval-s" in cmd) == (group == "B")
    assert args.continuous_planner == (group not in "AB")
    assert f"RPENT_ABLATION={group}" in cmd
    assert cmd.count(f"RPENT_CONTINUOUS_PLANNER={int(group not in 'AB')}") == 1
    assert cmd[cmd.index("--max-tokens") + 1] == "144"
    assert "rpent.cold_trial" in cmd


@pytest.mark.parametrize(
    "flag",
    [
        "--async-observer",
        "--no-async-observer",
        "--continuous-planner",
        "--no-observer-mid-act",
    ],
)
def test_ablation_conflict(flag):
    with pytest.raises(SystemExit):
        parse_args(
            ["--worker", "gpu", "--franka-task", "trial", "--ablation", "B", flag]
        )


@pytest.mark.parametrize("group", ["T", "U", "V", "W", "X"])
def test_t_stream_latest_receipt_and_disconnect(monkeypatch, group):
    import time
    from contextlib import ExitStack

    from robots.franka.prompt_bundle import code_system_prompt
    from rpent.stateless.ablation import PROFILES

    monkeypatch.setenv("RPENT_ABLATION", group)
    monkeypatch.setenv("RPENT_VIDEO_HZ", "8")
    profile = PROFILES[group]
    assert profile.video_hz == 8 and not any(
        (
            profile.specialized,
            profile.parallel_capture,
            profile.idle_capture,
            profile.prefetch,
        )
    )
    ground = Mock()
    ground.name = "ground"
    prompt = code_system_prompt(
        {"planner": "stateless", "_stateless_robot_tools": [ground]}
    )
    assert "before lifting" not in str(prompt.sections)
    assert "VISUAL TARGETS" in prompt.sections
    assert "pregrasp" not in str(prompt.sections)
    arm, worker = Mock(), Mock()
    worker.poll.return_value = None
    worker.wait.return_value = 0
    count = 0

    def read():
        nonlocal count
        count += 1
        rgb = np.full((32, 32, 3), count, np.uint8)
        return {"main_images": rgb, "extra_view_images": rgb[None]}

    arm.cameras.live_frames.side_effect = read
    arm.get_robot_state.side_effect = lambda **kw: {
        "sample": count,
        "raw_base_state": {"motion_id": 1, "tcp_pose": [count, 0, 0]},
    }
    arm.move_delta.return_value = {"ok": True}
    with ExitStack() as stack:

        def relay():
            proc = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, "-m", "robots.franka.native.stream"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            )
            return proc, proc.stdout.readline().decode().strip().split(" ", 1)[1]

        ctrl, path = relay()
        image, images = relay()
        monkeypatch.setenv("RPENT_IMAGE_SOCKET", images)
        rpc = WorkerClient(path)
        pool = stack.enter_context(ThreadPoolExecutor(1))
        future = pool.submit(
            serve,
            ctrl,
            worker,
            NativeFacade(arm),
            image_channel=image,
            video_hz=8,
            motion_context=profile.motion_context,
        )

        def frame():
            r = rpc.call(
                "env.get_live_frames",
                kwargs={"planner_frame": True, "tracking": False},
                timeout_s=2,
            )
            idx = r["planner_state"]["sample"]
            if profile.motion_context:
                samples = r["planner_state"]["raw_base_state"]["tcp_samples"]
                assert samples[-1][1][0] == idx
                assert len(samples) == min(idx, 5)
            assert (
                r["main_images"][0, 0, 0] == idx == r["extra_view_images"][0, 0, 0, 0]
            )
            return idx

        try:
            first = frame()
            time.sleep(0.42)
            buffered = rpc.video_latest[0]
            assert buffered > rpc.video_floor
            rpc.call("env.move_delta", kwargs={"delta_xyz": [0, 0, 0]})
            assert rpc.video_floor < buffered
            latest = frame()
            assert latest >= first + 2
            assert arm.move_delta.call_count == 1
            assert frame() > latest
        finally:
            rpc.close()
        assert future.result(timeout=5) == 0


def test_video_window_recovers_after_slow_ack():
    window = cloud._VideoWindow()
    window.pending[1] = 0
    assert window.ready(125_000_000)
    assert not window.ready(250_000_000)
    window.ack(1, 1_230_000_000)
    assert window.ready(1_250_000_000)
    for seq in range(2, 5):
        start = seq * 1_000_000_000
        window.pending[seq] = start
        assert not window.ready(start + 10)
        window.ack(seq, start + 140_000_000)
    window.pending[5] = 5_000_000_000
    assert window.ready(5_125_000_000)


def test_video_age_is_telemetry_only_and_no_duplicate_reads(monkeypatch):
    rpc = WorkerClient.__new__(WorkerClient)
    rpc.video_origin = rpc.video_floor = 0
    rpc._closed = False
    rpc.video_ready = threading.Condition()
    rpc.video_latest = (1, 1, {"ok": True, "result": {"idx": 1}})
    from robots.franka.native import stream

    clock = Mock(monotonic_ns=Mock(return_value=3_500_000_000))
    monkeypatch.setattr(stream, "time", clock)
    assert rpc._latest_video(10) == {"idx": 1}

    def no_data(timeout):
        clock.monotonic_ns.return_value += int(timeout * 1e9)

    monkeypatch.setattr(rpc.video_ready, "wait", no_data)
    with pytest.raises(TimeoutError, match="No new RGB"):
        rpc._latest_video(10)
