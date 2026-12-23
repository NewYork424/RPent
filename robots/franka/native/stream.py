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

"""Carry concurrent Franka RPCs over a private SSH stdio channel."""

import json
import os
import select
import signal
import socket
import tempfile
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from copy import deepcopy
from pathlib import Path

from robots.franka.native import wire
from rpent import experiment_metrics as metrics
from rpent.utils.rpc.http_rpc import _from_json, _NumpyEncoder
from rpent.utils.rpc.rpc_client import RpcClient, check_response


class WorkerClient(RpcClient):
    """Match replies by ID so observations and stops can overtake a move."""

    def __init__(self, path: str):
        super().__init__()
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(path)
        self.lock = threading.Lock()
        self.video_enabled = os.getenv("RPENT_VIDEO_HZ") == "8"
        self.video_ready = threading.Condition(self.lock)
        self.video_latest = None
        self.video_floor = 0
        self.video_origin = None
        self.pending = {}
        self.seq = 0
        self.preview = None
        self.calibration = None
        self.generation = 0
        self.early = {}
        self.sockets = [self.sock]
        image_path = os.environ.get("RPENT_IMAGE_SOCKET")
        if image_path:
            images = socket.socket(socket.AF_UNIX)
            self.sockets.append(images)
            try:
                images.connect(image_path)
            except OSError:
                self.close()
                raise
        for sock in self.sockets:
            threading.Thread(target=self._receive, args=(sock,), daemon=True).start()

    def _receive(self, sock):
        try:
            with sock.makefile("rb") as reader:
                while True:
                    seq, response = wire.FULL.receive(reader)
                    if "_video_ns" in response:
                        stamp = response.pop("_video_ns")
                        with self.video_ready:
                            if self._closed:
                                return
                            self.sock.sendall(
                                json.dumps([0, "bench.ack", [seq], {}]).encode() + b"\n"
                            )
                            if (
                                self.video_latest is None
                                or stamp > self.video_latest[0]
                            ):
                                self.video_latest = (stamp, seq, response)
                                self.video_ready.notify_all()
                        continue
                    if metrics.path:
                        response["_bench_seq"] = seq
                        if response.pop("_bench_ack", False):
                            with self.lock:
                                self.sock.sendall(
                                    json.dumps([0, "bench.ack", [seq], {}]).encode()
                                    + b"\n"
                                )
                    with self.lock:
                        if self._closed:
                            return
                        if seq < 0 and -seq in self.pending:
                            self.early[-seq] = response
                            continue
                        if "calibration" in response:
                            self.calibration = response["calibration"]
                        if response.get("preview"):
                            next_frame = Future()
                            early = self.early.pop(seq, None)
                            if early is None:
                                self.pending[-seq] = next_frame
                            else:
                                if "calibration" in early:
                                    self.calibration = early["calibration"]
                                next_frame.set_result(early)
                            response["preview"] = (time.monotonic(), next_frame)
                        future = self.pending.pop(seq, None)
                    if future is not None and not future.done():
                        future.set_result(response)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            self.close()

    def close(self):
        """Disconnect without retrying any command."""
        with self.lock:
            if self._closed:
                return
            super().close()
            for sock in getattr(self, "sockets", [self.sock]):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                sock.close()
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(ConnectionError("Franka channel closed"))
            self.pending.clear()
            if hasattr(self, "video_ready"):
                self.video_ready.notify_all()

    def _latest_video(self, timeout_s):
        """One consumer. Read the newest unseen pair independently of action receipts."""
        started = time.monotonic_ns()
        # Allow a congested stream to drain within the caller's RPC budget.
        # Age is telemetry only. The timeout applies to absence of new frames.
        deadline = started + int((timeout_s or 10.0) * 1e9)
        if self.video_origin is None:
            # Clock offset lower bound: the edge received this after we sent it.
            hello = self.call("video.start", timeout_s=2)
            self.video_origin = started - hello["edge_ns"]
        with self.video_ready:
            while not self._closed:
                now = time.monotonic_ns()
                if self.video_latest is not None:
                    stamp, seq, response = self.video_latest
                    age = now - (self.video_origin + stamp)
                    if stamp > self.video_floor:
                        self.video_floor = stamp
                        break
                remaining = deadline - now
                if remaining <= 0:
                    raise TimeoutError("No new RGB/state pair received from 8 Hz video")
                self.video_ready.wait(remaining / 1e9)
            else:
                raise ConnectionError("Franka video disconnected")
        metrics.local.frame = metrics.planner_frame = seq
        metrics.log(
            "video_read", seq=seq, age_upper_s=age / 1e9, wait_s=(now - started) / 1e9
        )
        return _from_json(check_response(response, "env.get_live_frames"))

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        """Submit one RPC. An ambiguous timeout ends the session."""
        if (
            method == "env.get_live_frames"
            and (kwargs or {}).get("planner_frame")
            and not kwargs.get("tracking")
            and self.video_enabled
        ):
            return self._latest_video(timeout_s)
        future = None
        start = time.monotonic_ns()
        preview_used = False
        try:
            with self.lock:
                if self._closed:
                    raise ConnectionError("Franka channel closed")
                if method == "env.get_camera_meta" and self.calibration is not None:
                    return _from_json(deepcopy(self.calibration))
                if method not in {
                    "env.get_live_frames",
                    "env.get_robot_state",
                    "env.get_camera_meta",
                    "healthz",
                    "edge.project",
                    "edge.track_project",
                    "edge.depth",
                }:
                    self.generation += 1
                    preview, self.preview = self.preview, None
                    if (
                        method == "env.get_observation"
                        and preview
                        and time.monotonic() - preview[0] < 1
                    ):
                        future = preview[1]
                        preview_used = True
                generation = self.generation
                self.seq += 1
                if future is None:
                    future = Future()
                    data = json.dumps(
                        [self.seq, method, args, kwargs or {}], cls=_NumpyEncoder
                    )
                    self.pending[self.seq] = future
                    self.sock.sendall(data.encode() + b"\n")
            response = future.result(timeout=timeout_s or 30)
        except (OSError, TimeoutError, FutureTimeoutError):
            self.close()
            raise
        if metrics.path:
            seq = response.pop("_bench_seq", None)
            metrics.log(
                "rpc",
                seq=seq,
                method=method,
                preview=preview_used,
                plan_turn=getattr(metrics, "executing_turn", None),
                start_ns=start,
                elapsed_s=(time.monotonic_ns() - start) / 1e9,
                ok=response.get("ok"),
            )
            if method in (
                "env.get_observation",
                "env.get_live_frames",
            ) and response.get("ok"):
                metrics.local.frame = seq
                if (kwargs or {}).get("planner_frame"):
                    if not getattr(metrics.local, "speculative", False):
                        metrics.planner_frame = seq
                elif method == "env.get_observation":
                    metrics.last_full = seq
        if response.get("preview"):
            with self.lock:
                if generation == self.generation:
                    self.preview = response["preview"]
        return _from_json(check_response(response, method))


def main():
    """Relay one same-user worker connection to the robot over ssh -T."""

    def exit_relay(*_):
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, exit_relay)
    signal.signal(signal.SIGHUP, exit_relay)
    with (
        tempfile.TemporaryDirectory(prefix="rpent-") as folder,
        socket.socket(socket.AF_UNIX) as listener,
    ):
        path = str(Path(folder) / "env.sock")
        listener.bind(path)
        listener.listen(1)
        print(wire.VERSION, path, flush=True)
        if listener not in select.select([0, listener], [], [], 120)[0]:
            return
        conn, _ = listener.accept()
        with conn:
            while True:
                for source in select.select([0, conn], [], [])[0]:
                    data = os.read(0, 65536) if source == 0 else conn.recv(65536)
                    if not data:
                        if source is conn:
                            # A gateway can keep the SSH pipe open after process exit.
                            os.write(1, b'[0,"relay.closed",[],{}]\n')
                        return
                    if source == 0:
                        conn.sendall(data)
                    else:
                        view = memoryview(data)
                        while view:
                            view = view[os.write(1, view) :]


if __name__ == "__main__":
    main()
