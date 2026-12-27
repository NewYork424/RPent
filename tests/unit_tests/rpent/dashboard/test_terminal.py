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

"""Terminal contracts against the actual Dashboard routes without robot services."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from rpent.dashboard.events import RunStartedEvent, TranscriptEvent
from rpent.dashboard.server import DashboardServer
from rpent.dashboard.state import DashboardState
from rpent.dashboard.terminal.client import Client, call_states
from rpent.dashboard.terminal.controls import Controls
from rpent.session.base import StepRecord


@pytest.fixture
def backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    spec = {
        "task": {
            "command": "/start",
            "usage": "/start <seed>",
            "display": "seed {seed}",
            "output_slug": "s{seed}",
            "fields": [{"name": "seed", "kind": "integer", "suggestions": [1, 2]}],
        },
        "runtime_components": [],
        "primitives": [],
    }
    state = DashboardState(output_dir=tmp_path, dashboard_spec=spec)
    state.shared_services_ready()
    server = DashboardServer(state=state, planner="api", model="initial")
    with TestClient(server._app) as transport:
        monkeypatch.setattr(httpx, "Client", lambda **kw: transport)
        yield state, Client("http://testserver", interactive=True)


def start(state: DashboardState, session: Client) -> None:
    session.send("/start 1")
    assert state.wait_for_task(timeout=0).request["seed"] == 1
    state.emit(RunStartedEvent())
    state.set_planner_activity("busy", accepting_input=True)
    session.refresh()


def test_read_only(backend) -> None:
    state, session = backend
    session.interactive = False
    ui = Controls(session)
    for cmd in [
        "/start 1",
        "/model changed",
        "/check",
        "/primitive test {}",
        "/interrupt",
    ]:
        ui.submit(cmd)
        assert "Read only" in ui.note
    assert state.wait_for_task(timeout=0) is None
    assert session.get("/api/session/config")["model"] == "initial"
    ui.close()


def test_messages_model_and_interrupt(backend) -> None:
    state, session = backend
    ui = Controls(session)
    ui.submit("/model next")
    assert session.config["model"] == "next"
    start(state, session)
    ui.tick()
    ui.submit("look again")
    ui.tick()
    message = session.state["interaction"]["messages"][0]
    assert message["text"] == "look again"
    assert message["message_id"] in ui.info("messages")[0]
    ui.submit("/withdraw " + message["message_id"])
    assert state.claim_next_pending_message() is None
    ui.submit("/interrupt")
    assert state.snapshot()["interaction"]["interrupt_requested"]
    ui.close()


def test_incremental_trace_and_action(backend) -> None:
    state, session = backend
    start(state, session)
    state.emit(
        TranscriptEvent(
            {"type": "tool_call", "tool": "python", "args": {"code": "x = 1"}}
        )
    )
    state.on_step(StepRecord(1, {}, command={"action": "inspect", "count": 3}))
    session.refresh()
    assert call_states(session.events) == ["running"]
    state.emit(
        TranscriptEvent(
            {"type": "tool_result", "tool": "python", "result": {"ok": False}}
        )
    )
    session.refresh()
    assert call_states(session.events) == ["failed"]
    assert len(session.timeline) == 1
    ui = Controls(session)
    ui.submit("/step 1")
    assert "inspect" in " ".join(ui.info("step"))
    ui.close()


def test_request_change_and_exploration_success_reply(backend) -> None:
    _, session = backend
    ui = Controls(session)
    ui.buf = "/done"
    session.state["operator"]["pending"] = {
        "id": "new",
        "kind": "reset",
        "prompt": "Ready?",
    }
    ui.tick()
    assert not ui.buf and ui.draft == "/done"
    assert "Ready?" in ui.hint and "done" in ui.commands
    assert "success" not in ui.commands
    assert session.context["request_id"] == "new"

    # Active exploration without a reset prompt allows /success, /failure, /abort.
    session.state["operator"] = {
        "active": True,
        "exploration": True,
        "pending": None,
    }
    assert {"success", "failure", "abort"}.issubset(ui.commands)
    ui.close()


def test_manual_action_and_check(backend, monkeypatch: pytest.MonkeyPatch) -> None:
    _, session = backend
    ui = Controls(session)
    calls = []
    monkeypatch.setattr(
        session, "write", lambda *args: calls.append(args) or {"ok": False}
    )
    ui.submit("/primitive inspect {}")
    assert not calls
    session.state["primitives_available"] = True
    ui.submit("/primitive inspect []")
    assert not calls
    ui.submit('/primitive inspect {"count":3}')
    ui.job.result(timeout=1)
    ui.tick()
    assert calls == [
        ("/api/session/primitive", {"name": "inspect", "arguments": {"count": 3}})
    ]
    ui.submit("/check")
    ui.job.result(timeout=1)
    ui.tick()
    assert "failed" in ui.note
    ui.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX terminal")
def test_render_resize_keyboard_and_native_result_badge(backend) -> None:
    from rpent.dashboard.terminal import view

    state, session = backend
    theme = view.TerminalTheme.detect(mode="ascii", color=True)
    ui = view.Dashboard(session, theme=theme)
    assert "RPent" in ui.draw(120, 40)
    ui.buf = "/start "
    assert ui.matches() == ["start 1", "start 2"]
    ui.key("\t")
    assert ui.buf == "/start 1"
    ui.key("\033")
    start(state, session)
    state.emit(
        TranscriptEvent(
            {"type": "tool_call", "tool": "python", "args": {"code": "x=1"}}
        )
    )
    session.refresh()
    assert "python" in ui.draw(90, 26)
    assert ui.pulsing_rows
    assert "Expand" in ui.draw(25, 10)
    ui.key("\033")
    assert state.snapshot()["interaction"]["interrupt_requested"]

    # Clean TaskRun completion without native `terminated` renders explicit `not solved`.
    state.complete_task(state="succeeded")
    session.refresh()
    unsolved_frame = ui.draw(120, 40)
    assert "succeeded" in unsolved_frame
    assert "not solved" in unsolved_frame

    # Native `terminated=True` renders `solved`.
    session.state["terminated"] = True
    session.rev += 1
    solved_frame = ui.draw(120, 40)
    assert "solved" in solved_frame
    assert "not solved" not in solved_frame
    ui.close()


def test_new_task_resets_both_cursors(backend) -> None:
    state, session = backend
    start(state, session)
    state.emit(TranscriptEvent({"type": "text", "text": "old"}))
    state.on_step(StepRecord(1, {}, command={"action": "old"}))
    session.refresh()
    state.complete_task(state="succeeded")
    session.send("/start 2")
    state.wait_for_task(timeout=0)
    state.emit(TranscriptEvent({"type": "text", "text": "new"}))
    state.on_step(StepRecord(1, {}, command={"action": "new"}))
    session.refresh()
    assert session.events == [{"type": "text", "text": "new"}]
    assert [x["action"] for x in session.timeline] == ["new"]


def test_episode_and_action_video_cleanup(backend, tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    state, session = backend
    start(state, session)
    target = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    if not writer.isOpened():
        pytest.skip("MP4 encoder unavailable")
    for _ in range(5):
        writer.write(np.full((48, 64, 3), 120, dtype=np.uint8))
    writer.release()
    state.video_path = target
    state._action_video_paths[1] = target
    state.complete_task(state="succeeded")
    session.refresh()
    for step in (None, 1):
        movie = session.movie(step)
        path = Path(movie.tmp.name)
        try:
            assert movie.frame().shape == (48, 64, 3)
            movie.start -= 2
            assert movie.frame() is None
        finally:
            movie.close()
        assert not path.exists()


def test_launch_scopes_shutdown_to_child_and_escalates_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rpent.cli import terminal

    child = Mock()
    child.pid = 424242
    child.poll.return_value = None
    child.wait.return_value = 0

    def spawn(cmd, **kw):
        assert cmd[-2:] == ["--dashboard-host", "127.0.0.1"]
        assert "--dashboard" in cmd
        kw["stdout"].write(b"Dashboard: http://127.0.0.1:8888\n")
        kw["stdout"].flush()
        return child

    monkeypatch.setattr(terminal.subprocess, "Popen", spawn)
    with terminal.backend(["--robot", "test"]) as url:
        assert url == "http://127.0.0.1:8888"
    child.send_signal.assert_called_once_with(signal.SIGINT)
    child.wait.assert_called_once_with(timeout=10.0)

    # Hung child escalates SIGINT -> SIGTERM (process group) -> SIGKILL (process group).
    hung = Mock()
    hung.pid = 515151
    hung.poll.return_value = None
    hung.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="rpent", timeout=0.1),
        subprocess.TimeoutExpired(cmd="rpent", timeout=5.0),
        -9,
    ]
    killed_groups: list[tuple[int, int]] = []
    monkeypatch.setattr(
        terminal.os,
        "killpg",
        lambda pid, sig: killed_groups.append((pid, sig)),
        raising=False,
    )
    monkeypatch.setattr(
        terminal.subprocess,
        "Popen",
        lambda cmd, **kw: (
            kw["stdout"].write(b"Dashboard: http://127.0.0.1:9999\n"),
            kw["stdout"].flush(),
            hung,
        )[-1],
    )
    with terminal.backend(["--robot", "test"], shutdown_timeout_s=0.1) as url:
        assert url == "http://127.0.0.1:9999"
    hung.send_signal.assert_called_once_with(signal.SIGINT)
    if os.name == "posix":
        assert killed_groups == [
            (515151, signal.SIGTERM),
            (515151, signal.SIGKILL),
        ]

    # Unexpected post-startup crash prints the tail of dashboard.log.
    crashed = Mock()
    crashed.pid = 616161
    crashed.returncode = 7
    crashed.poll.return_value = 7

    def spawn_crash(cmd, **kw):
        kw["stdout"].write(
            b"Dashboard: http://127.0.0.1:7777\nTraceback: boom in init_runtime\n"
        )
        kw["stdout"].flush()
        return crashed

    monkeypatch.setattr(terminal.subprocess, "Popen", spawn_crash)
    with pytest.raises(RuntimeError, match="Dashboard exited unexpectedly"):
        with terminal.backend(["--robot", "test"]):
            pass
    assert "boom in init_runtime" in capsys.readouterr().err


def test_commands_reject_disconnected_writes_and_non_json_errors(
    backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, session = backend
    session.error = "disconnected"
    with pytest.raises(ValueError, match="disconnected"):
        session.send("/start 1")

    # Non-JSON 5xx body falls back cleanly to status/reason_phrase in write() and
    # is caught in tick() without crashing.
    session.error = ""
    bad_response = httpx.Response(502, text="Bad Gateway HTML")
    monkeypatch.setattr(session.http, "request", lambda *a, **kw: bad_response)
    with pytest.raises(ValueError, match="Bad Gateway"):
        session.write("/api/session/interrupt")

    monkeypatch.setattr(
        session,
        "refresh",
        lambda *a, **kw: (_ for _ in ()).throw(ValueError("not json")),
    )
    session.changed.set()
    session.tick()
    assert "not json" in session.error


def test_client_close_stops_dedicated_stream_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    closed_clients: list[object] = []
    stream_entered = threading.Event()
    stream_unblocked = threading.Event()

    class _FakeStream:
        def __enter__(self):
            stream_entered.set()
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self) -> None:
            pass

        def iter_lines(self):
            stream_unblocked.wait(timeout=2.0)
            raise httpx.ReadError("closed")
            yield ""

    class _FakeHttp:
        def __init__(self, *, idx: int) -> None:
            self.idx = idx

        def get(self, path: str, **kw):
            payload = {
                "/api/commands": {
                    "task": {"command": "/start", "usage": "/start", "fields": []},
                    "runtime_components": [],
                    "primitives": [],
                },
                "/api/session/state": {
                    "task_generation": 1,
                    "n_steps": 0,
                    "n_events": 0,
                    "state": "idle",
                    "session_state": "ready",
                    "error": None,
                    "frame_available": {},
                    "has_video": False,
                    "primitives_available": False,
                    "runtime": {},
                    "control_feedback": [],
                    "operator": {
                        "active": False,
                        "exploration": False,
                        "pending": None,
                    },
                    "interaction": {
                        "planner_activity": "idle",
                        "input_mode": "command_only",
                        "interrupt_requested": False,
                        "messages": [],
                    },
                },
                "/api/session/config": {"planner": "api", "model": "test"},
            }[path]
            return httpx.Response(
                200, json=payload, request=httpx.Request("GET", "http://test" + path)
            )

        def stream(self, method: str, path: str, **kw):
            return _FakeStream()

        def close(self) -> None:
            closed_clients.append(self.idx)
            if self.idx == 1:
                stream_unblocked.set()

    created: list[_FakeHttp] = []

    def make_client(**kw):
        client = _FakeHttp(idx=len(created))
        created.append(client)
        return client

    monkeypatch.setattr(httpx, "Client", make_client)
    session = Client("http://test", interactive=False)
    session.listen()
    assert stream_entered.wait(timeout=2.0)
    session.close()
    assert len(created) == 2
    assert closed_clients == [1, 0]
    assert session.worker is None


def test_stream_uses_backend_snapshot_without_repolling(
    backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, session = backend
    start(state, session)
    requests = []
    get = session.get

    def logged(path, **params):
        requests.append(path)
        return get(path, **params)

    monkeypatch.setattr(session, "get", logged)
    state.set_planner_activity("idle")
    session.snapshots.append(state.snapshot())
    session.tick()
    assert session.state["interaction"]["planner_activity"] == "idle"
    assert not requests
    state.emit(TranscriptEvent({"type": "text", "text": "new"}))
    session.snapshots.append(state.snapshot())
    session.tick()
    assert requests == ["/api/session/transcript"]
    state.on_step(StepRecord(1, {}, command={"action": "inspect"}))
    session.snapshots.append(state.snapshot())
    session.tick()
    assert requests[-1] == "/api/session/state"
    assert len(session.timeline) == 1


def test_camera_tabs_prefer_high_resolution(backend) -> None:
    _, session = backend
    frames = {
        "agentview": True,
        "agentview_high": True,
        "agentview_policy": True,
        "wrist": True,
        "wrist_high": True,
    }
    session.state["frame_available"] = frames
    ui = Controls(session)
    assert session.cameras == ["agentview", "wrist"]
    assert session.camera_sources[ui.cam] == "agentview_high"
    ui.submit("/camera")
    assert session.camera_sources[ui.cam] == "wrist_high"
    frames["wrist_high"] = False
    assert session.camera_sources[ui.cam] == "wrist"
    frames["side"] = True
    assert session.cameras == ["agentview", "wrist", "side"]
    ui.close()


def test_logo_tracks_service_readiness_and_stops(backend) -> None:
    from rpent.dashboard.terminal import view

    _, session = backend
    theme = view.TerminalTheme.detect(mode="kitty", color=True)
    session.spec["runtime_components"] = [
        {"name": "env", "scope": "unique", "label": "ENV"},
        {"name": "model", "scope": "shared", "label": "Model"},
    ]
    session.state["runtime"] = {
        "env": {"status": "pending"},
        "model": {"status": "ready"},
    }
    assert view.logo_readiness(session) == (1, False)
    session.state["session_state"] = "task_starting"
    assert view.logo_readiness(session) == (0.5, True)
    ui = view.Dashboard(session, theme=theme)
    ui.draw(120, 40)
    first = ui.badge_frame
    assert first[0] == "loading"
    ui.loading_since -= 0.5
    ui.draw(120, 40)
    assert ui.badge_frame != first
    session.state["runtime"]["env"]["status"] = "ready"
    session.state["session_state"] = "running"
    ui.draw(120, 40)
    assert ui.badge_frame == ("steady", 1)
    assert ui.draw(120, 40) == ""
    session.error = "offline"
    assert view.logo_readiness(session) == (0, False)
    ui.close()


def test_follow_actions_uses_primary_camera_and_separate_clip_pool(
    backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from rpent.dashboard.terminal import view

    _, session = backend
    theme = view.TerminalTheme.detect(mode="kitty", color=True)
    monkeypatch.setattr(session, "tick", lambda: None)
    # Non-LIBERO camera names: auto-replay follows the primary camera ("cam_head").
    session.state["frame_available"] = {"cam_head_high": True, "wrist_high": True}
    session.timeline = [{"step": 1, "action": "old", "has_action_video": True}]
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    session.frame = Mock(return_value=image)
    clips = [Mock(index=0), Mock(index=0)]
    for clip in clips:
        clip.frame.side_effect = [image, None]
    session.movie = Mock(side_effect=[*clips, cv2.error("bad clip")])
    ui = view.Dashboard(session, theme=theme)
    assert ui.clip_pool is not ui.pool
    ui.draw(120, 40)
    session.movie.assert_not_called()
    session.timeline.extend(
        {"step": step, "action": "move", "has_action_video": True} for step in (2, 3)
    )
    session.state["frame_idx"] = 3
    for step, clip in enumerate(clips, 2):
        assert f"Clip {step:02d}" in ui.draw(120, 40)
        ui.action_job.result(timeout=2)
        ui.draw(120, 40)
        session.movie.assert_called_with(step)
        ui.draw(120, 40)
        clip.close.assert_called_once()
    ui.draw(120, 40)
    assert session.frame.call_count == 2
    ui.submit("/camera wrist")
    session.timeline.append({"step": 4, "action": "move", "has_action_video": True})
    ui.draw(120, 40)
    assert session.movie.call_count == 2
    session.frame.assert_called_with("wrist")
    ui.submit("/camera cam_head")
    session.timeline.append({"step": 5, "action": "move", "has_action_video": True})
    ui.draw(120, 40)
    ui.action_job.exception(timeout=2)
    ui.draw(120, 40)
    assert ui.clip_step is None
    session.frame.assert_called_with("cam_head")
    ui.close()


@pytest.mark.parametrize("pending", [True, False])
def test_esc_interrupts_during_automatic_playback(backend, pending: bool) -> None:
    from rpent.dashboard.terminal.view import Dashboard

    state, session = backend
    start(state, session)
    ui = Dashboard(session)
    if pending:
        ui.action_job = Future()
    else:
        ui.clip = Mock()
    assert "Esc to interrupt" in ui.hint
    ui.key("\x1b")
    assert state.snapshot()["interaction"]["interrupt_requested"]
    assert ui.action_job is None and ui.clip is None
    ui.close()


def test_esc_cancels_inflight_manual_video_without_interrupting(backend) -> None:
    from rpent.dashboard.terminal.client import Movie
    from rpent.dashboard.terminal.view import Dashboard

    state, session = backend
    start(state, session)
    ui = Dashboard(session)
    in_flight: Future[Movie] = Future()
    assert in_flight.set_running_or_notify_cancel()
    ui.job = in_flight
    ui.job_name = "video"

    ui.key("\x1b")

    assert not state.snapshot()["interaction"]["interrupt_requested"]
    assert ui.job is None
    assert ui.movie is None

    # Completing the cancelled download later closes the movie and does not play it.
    late_movie = Mock(spec=Movie)
    in_flight.set_result(late_movie)
    late_movie.close.assert_called_once()
    ui.tick()
    assert ui.movie is None
    ui.close()


def test_ss3_and_split_escape_sequences_do_not_trigger_interrupt(backend) -> None:
    from rpent.dashboard.terminal import view

    state, session = backend
    start(state, session)
    ui = view.Dashboard(session)

    # Split SS3 sequence across two reads must not emit bare ESC.
    tokens, pending = view.parse_terminal_keys("", "\x1bO")
    assert tokens == []
    assert pending == "\x1bO"
    tokens, pending = view.parse_terminal_keys(pending, "H")
    assert tokens == ["\x1bOH"]
    assert pending == ""
    for seq in ("\x1bOH", "\x1bOF", "\x1bOP"):
        ui.key(seq)
    assert not state.snapshot()["interaction"]["interrupt_requested"]
    ui.close()


def test_send_and_manual_replay_controls_and_derived_hitboxes(backend) -> None:
    from rpent.dashboard.terminal import view

    state, session = backend
    session.spec["runtime_components"] = [
        {"name": "vla", "role": "action_model", "label": "Pi0.5", "scope": "shared"}
    ]
    start(state, session)
    ui = view.Dashboard(session, theme=view.TerminalTheme.detect(mode="off"))
    ui.movie = Mock()
    ui.key("\x1b")
    assert ui.movie is None
    assert not state.snapshot()["interaction"]["interrupt_requested"]
    ui.buf = "check scene"
    ui.draw(138, 43)

    # Status-bar hitboxes derive dynamically from model and AM label widths.
    planner_hits = [h for h in ui.hits if h[3] == "/planner"]
    am_hits = [h for h in ui.hits if h[3] == "/am"]
    assert planner_hits and am_hits
    assert am_hits[0][1] == planner_hits[0][2] + 3

    ui.mouse(0, 6, 42)
    ui.mouse(0, 6, 42, released=True)
    assert ui.buf == ""
    messages = state.snapshot()["interaction"]["messages"]
    assert [m["text"] for m in messages] == ["check scene"]
    ui.close()


def test_cell_ratio_handles_ioctl_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    from rpent.dashboard.terminal import media

    monkeypatch.setattr(media.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(
        media.fcntl, "ioctl", lambda *a, **kw: (_ for _ in ()).throw(OSError("not tty"))
    )
    assert media.cell_ratio() == 2.43


def test_terminal_view_imports_without_cv2_or_pil() -> None:
    code = (
        "import sys; "
        "import rpent.dashboard.terminal.view; "
        "import rpent.dashboard.terminal.media; "
        "import rpent.dashboard.terminal.kitty_view; "
        "assert 'cv2' not in sys.modules; "
        "assert 'PIL' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_drag_dividers_restore_and_reset(
    backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    import numpy as np

    from rpent.dashboard.terminal import view
    from rpent.dashboard.terminal.layout import Layout

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    _, session = backend
    monkeypatch.setattr(session, "tick", lambda: None)
    session.state["frame_available"] = {"agentview": True}
    session.frame = Mock(return_value=np.zeros((32, 32, 3), dtype=np.uint8))
    ui = view.Dashboard(session, theme=view.TerminalTheme.detect(mode="kitty"))
    ui.draw(138, 43)
    defaults = ui.layout.bounds
    line = defaults[2]
    ui.mouse(0, line, 12)
    ui.mouse(32, 59, 12)
    ui.draw(138, 43)
    assert ui.layout.bounds[2] == 59
    assert not ui.layout.path.exists()
    ui.mouse(0, 59, 12, released=True)
    ui.mouse(0, 105, ui.layout.bounds[3])
    ui.mouse(32, 105, 22)
    ui.mouse(0, 105, 22, released=True)
    ui.draw(138, 43)
    assert ui.layout.bounds[2:] == (59, 22)
    assert session.frame.call_count == 1
    saved = Layout()
    assert saved.panes(137, 37, 2) == (58, 17)
    assert saved.panes(274, 69, 2) == (116, 34)
    ui.draw(60, 24)
    assert ui.layout.bounds is None
    ui.draw(138, 43)
    for _ in range(2):
        ui.mouse(0, 105, 22)
        ui.mouse(0, 105, 22, released=True)
    ui.draw(138, 43)
    assert ui.layout.bounds == defaults
    assert Layout().width is None and Layout().height is None
    ui.close()


def test_layout_invalid_state_and_clamping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.dashboard.terminal.layout import Layout

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    path = Layout().path
    path.parent.mkdir()
    path.write_text("{")
    layout = Layout()
    assert layout.panes(100, 30, 2) == (53, 20)
    layout.pointer(0, 54, 8, False)
    layout.pointer(0, 150, 8, True)
    assert layout.panes(100, 30, 2)[0] == 65
    assert layout.panes(75, 13, 2) == (40, 4)
