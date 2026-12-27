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

"""Dashboard HTTP transport and incremental session state."""

from __future__ import annotations

import json
import tempfile
import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx


class Client:
    """Monitor one Dashboard over HTTP and SSE.

    The server owns all command validation and execution. ``self.http`` serves
    main-thread reads and writes, while SSE streaming (``_watch``) and
    background video downloads (``movie``) use dedicated ``httpx.Client``
    instances so worker threads never share a transport with the UI loop.
    """

    def __init__(self, url: str, *, interactive: bool = False) -> None:
        self.interactive = interactive
        self._base_url = url.rstrip("/")
        self.http = self._make_http(timeout=3)
        self._stream_lock = threading.Lock()
        self._stream_http: httpx.Client | None = None
        self.changed = threading.Event()
        # SSE delivers complete state projections. Coalesce bursts without losing
        # transcript or timeline entries, which have their own server cursors.
        self.snapshots: deque[dict[str, Any]] = deque(maxlen=1)
        self.closed = threading.Event()
        self.timeline: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.state: dict[str, Any] = {}
        self.error = ""
        self.rev = 0
        self.last_poll = 0.0
        self.last_config = 0.0
        self.config: dict[str, Any] = {}
        self.worker: threading.Thread | None = None
        try:
            self.spec: dict[str, Any] = self.get("/api/commands")
            self.refresh()
        except Exception:
            self.http.close()
            raise

    def _make_http(self, *, timeout: float) -> httpx.Client:
        """Create an ``httpx.Client`` bound to this Dashboard base URL."""
        return httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            trust_env=False,
        )

    def get(self, path: str, **params: Any) -> dict[str, Any]:
        """Read a JSON resource from the Dashboard server."""
        return self.http.get(path, params=params).raise_for_status().json()

    def listen(self) -> None:
        """Start the background SSE watcher thread with polling fallback."""
        if self.worker is None:
            self.worker = threading.Thread(target=self._watch, daemon=True)
            self.worker.start()

    def _watch(self) -> None:
        stream_http = self._make_http(timeout=22)
        with self._stream_lock:
            if self.closed.is_set():
                if stream_http is not self.http:
                    stream_http.close()
                return
            self._stream_http = stream_http
        try:
            while not self.closed.is_set():
                try:
                    with stream_http.stream(
                        "GET", "/api/session/stream", timeout=22
                    ) as response:
                        response.raise_for_status()
                        for line in response.iter_lines():
                            if self.closed.is_set():
                                return
                            if line.startswith("data:"):
                                self.snapshots.append(json.loads(line[5:]))
                except (httpx.HTTPError, RuntimeError, ValueError):
                    if self.closed.is_set():
                        return
                    self.changed.set()
                self.closed.wait(1)
        finally:
            should_close = False
            with self._stream_lock:
                if self._stream_http is stream_http:
                    self._stream_http = None
                    should_close = True
            if should_close and stream_http is not self.http:
                stream_http.close()

    def refresh(self, snapshot: dict[str, Any] | None = None) -> None:
        """Apply an incremental update, resetting both cursors on task changes."""
        self.last_poll = time.monotonic()
        if snapshot is None:
            self.changed.clear()
            self.snapshots.clear()
            state = self.get("/api/session/state", timeline_since=len(self.timeline))
        elif snapshot["task_generation"] != self.state["task_generation"] or snapshot[
            "n_steps"
        ] != len(self.timeline):
            state = self.get("/api/session/state", timeline_since=len(self.timeline))
        else:
            state = snapshot
        reset = bool(self.state) and (
            state["task_generation"] != self.state["task_generation"]
            or state["n_steps"] < len(self.timeline)
            or state["n_events"] < len(self.events)
        )
        if reset:
            state = self.get("/api/session/state")
        events = [] if reset else self.events
        timeline = [] if reset else self.timeline
        count = state["n_events"] - len(events)
        batch = (
            self.get("/api/session/transcript", since=len(events))["events"][:count]
            if count
            else []
        )
        if len(batch) != count:
            if not self.state:
                raise ValueError("Task changed during initial connection")
            self.changed.set()
            return
        if (
            not self.config
            or reset
            or self.error
            or time.monotonic() - self.last_config > 3
        ):
            self.config = self.get("/api/session/config")
            self.last_config = time.monotonic()
        events.extend(batch)
        timeline.extend(state.pop("timeline", []))
        self.events = events
        self.timeline = timeline
        self.state = state
        self.rev += 1
        self.error = ""

    def tick(self) -> None:
        """Reconnect after a failed read without resending writes."""
        try:
            if self.changed.is_set() or time.monotonic() - self.last_poll > 3:
                self.refresh()
            elif self.snapshots:
                self.refresh(self.snapshots.pop())
        except (httpx.HTTPError, ValueError) as exc:
            self.error = str(exc)
            self.rev += 1

    @property
    def camera_sources(self) -> dict[str, str]:
        """Group Dashboard frame variants by view, preferring high resolution."""
        available = self.state["frame_available"]
        sources: dict[str, str] = {}
        for kind, ready in available.items():
            if ready:
                view = kind.removesuffix("_high").removesuffix("_policy")
                if available.get(view + "_high"):
                    sources[view] = view + "_high"
                elif available.get(view):
                    sources[view] = view
                else:
                    sources[view] = kind
        return sources

    @property
    def cameras(self) -> list[str]:
        """Logical camera views in backend order, shared by tabs and ``/camera``."""
        return list(self.camera_sources)

    @property
    def primary_camera(self) -> str:
        """Return the primary camera name for automatic action-clip replay."""
        explicit = self.spec.get("primary_camera")
        if isinstance(explicit, str) and explicit in self.camera_sources:
            return explicit
        return next(iter(self.camera_sources), "")

    def frame(self, cam: str) -> Any:
        """Decode a camera PNG, returning ``None`` if the frame disappeared."""
        return self._frame(self.camera_sources[cam])

    def _frame(self, kind: str) -> Any:
        import cv2
        import numpy as np

        response = self.http.get("/api/session/frame", params={"kind": kind})
        if response.status_code == 404:
            return None
        return cv2.imdecode(
            np.frombuffer(response.raise_for_status().content, np.uint8),
            cv2.IMREAD_COLOR,
        )

    def movie(self, step: int | None) -> Movie:
        """Stream one episode or action video into a private temporary file.

        Args:
            step: Action step number, or ``None`` for the full episode video.

        Returns:
            An open :class:`Movie` decoder that owns its temporary directory.
        """
        path = "/api/session/video" if step is None else "/api/session/action-video"
        tmp = tempfile.TemporaryDirectory()
        client = self._make_http(timeout=20)
        try:
            target = Path(tmp.name) / "video.mp4"
            with client.stream(
                "GET", path, params={} if step is None else {"step": step}, timeout=20
            ) as response:
                response.raise_for_status()
                with target.open("wb") as handle:
                    for block in response.iter_bytes():
                        handle.write(block)
            return Movie(tmp, target)
        except Exception:
            tmp.cleanup()
            raise
        finally:
            if client is not self.http:
                client.close()

    def write(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        method: str = "POST",
    ) -> dict[str, Any]:
        """Submit once, propagating server error messages without automatic retries."""
        if not self.interactive or self.error:
            raise ValueError("Read only or disconnected · nothing sent")
        response = self.http.request(
            method,
            path,
            json=payload,
            timeout=120 if path.endswith(("/primitive", "/check")) else 5,
        )
        self.changed.set()
        if not response.is_success:
            message = response.reason_phrase or f"HTTP {response.status_code}"
            try:
                body = response.json()
            except ValueError:
                body = None
            if isinstance(body, dict) and body.get("error"):
                message = str(body["error"])
            raise ValueError(message)
        try:
            data = response.json()
        except ValueError as exc:
            raise ValueError(
                f"Invalid JSON response from server (HTTP {response.status_code})"
            ) from exc
        return data

    @property
    def context(self) -> dict[str, Any]:
        """Generation and operator prompt that the user is responding to."""
        pending = self.state["operator"]["pending"] or {}
        return {
            "generation": self.state["task_generation"],
            "request_id": pending.get("id"),
        }

    def send(self, text: str) -> dict[str, Any]:
        """Send a task command, an operator reply, or a steering message."""
        return self.write(
            "/api/session/messages", {"text": text, "operator_context": self.context}
        )

    def withdraw(self, message_id: str) -> None:
        """Withdraw a queued message by its immutable backend identifier."""
        self.write(
            "/api/session/messages/" + quote(message_id, safe=""), method="DELETE"
        )

    def close(self) -> None:
        """Stop the SSE watcher thread and release client HTTP transports."""
        self.closed.set()
        with self._stream_lock:
            stream_http = self._stream_http
            self._stream_http = None
        if stream_http is not None and stream_http is not self.http:
            stream_http.close()
        worker = self.worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        self.worker = None
        self.http.close()


class Movie:
    """Clock-driven MP4 playback that never steps the connected environment."""

    def __init__(self, tmp: tempfile.TemporaryDirectory[str], target: Path) -> None:
        import cv2

        self.tmp = tmp
        self.capture = cv2.VideoCapture(str(target))
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.capture.isOpened() or self.fps <= 0 or self.count <= 0:
            self.capture.release()
            raise ValueError("Cannot decode this video")
        self.start = time.monotonic()
        self.index = -1
        self.last: Any = None

    def frame(self) -> Any:
        """Return the current frame, or ``None`` once playback finishes."""
        import cv2

        n = int((time.monotonic() - self.start) * self.fps)
        if n >= self.count:
            return None
        if n != self.index:
            if n > self.index + 10:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, n)
            else:
                for _ in range(n - self.index - 1):
                    self.capture.grab()
            ok, self.last = self.capture.read()
            if not ok:
                return None
            self.index = n
        return self.last

    def close(self) -> None:
        """Release the decoder and remove the downloaded file."""
        self.capture.release()
        self.tmp.cleanup()


def pretty(value: Any) -> str:
    """Format an arbitrary JSON-like value on one line."""
    return json.dumps(value, ensure_ascii=False, default=str)


def call_states(
    events: Sequence[dict[str, Any]],
    pending: str = "running",
) -> list[str]:
    """Compute per-tool-call status badges from transcript events.

    Uses explicit call IDs where available, otherwise pairs results with
    pending calls by tool name in event order.
    """
    waiting: defaultdict[tuple[str, Any], deque[int]] = defaultdict(deque)
    states: dict[int, str] = {}
    for i, event in enumerate(events):
        kind = event.get("type")
        if kind not in ("tool_call", "tool_result"):
            continue
        call_id = event.get("tool_call_id") or event.get("call_id")
        key = ("id", call_id) if call_id else ("tool", event.get("tool"))
        if kind == "tool_call":
            waiting[key].append(i)
            states[i] = pending
        elif waiting[key]:
            index = waiting[key].popleft()
            result = event.get("result")
            result_dict = result if isinstance(result, dict) else {}
            reason = result_dict.get("stop_reason") or result_dict.get("status")
            if (
                event.get("is_error")
                or event.get("error")
                or result_dict.get("is_error")
                or result_dict.get("exception")
                or result_dict.get("error")
                or result_dict.get("ok") is False
                or reason
                in (
                    "failed",
                    "failure",
                    "error",
                    "timeout",
                    "execution_state_unknown",
                    "host_error",
                )
            ):
                states[index] = "failed"
            elif reason in ("cancelled", "interrupted", "aborted"):
                states[index] = "cancelled"
            else:
                states[index] = "succeeded"
    return list(states.values())


def trace(events: Sequence[dict[str, Any]]) -> Iterator[tuple[str, str]]:
    """Yield ``(kind, text)`` display rows for the agent transcript pane."""
    for event in events:
        kind = event.get("type")
        if kind == "initial_prompt":
            continue
        if kind == "tool_call":
            args = event.get("args") or {}
            yield "cell", "● " + str(event.get("tool", ""))
            if isinstance(args, dict) and "code" in args:
                yield "python", str(args["code"])
            else:
                yield "text", pretty(args)
        elif kind == "tool_result":
            result = event.get("result")
            if isinstance(result, dict) and "cell_id" in result:
                yield (
                    "receipt",
                    "↳ "
                    + "  ".join(
                        str(result[k])
                        for k in ("cell_id", "stop_reason", "exception")
                        if result.get(k)
                    ),
                )
            else:
                yield "receipt", "↳ " + pretty(result)
        else:
            yield "text", str(event.get("text", pretty(event)))
