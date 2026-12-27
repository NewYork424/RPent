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

"""POSIX terminal renderer and keyboard/mouse input loop."""

from __future__ import annotations

import codecs
import io
import keyword
import math
import os
import re
import select
import sys
import termios
import time
import tokenize
import tty
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import httpx

from . import client as api
from . import kitty_view
from . import terminal_format as run
from .controls import Controls, _discard_movie_future
from .layout import Layout
from .media import cell_ratio, picture
from .terminal_format import cw as width
from .terminal_format import fit

E = "\033"

_SPLASH_ART: tuple[str, ...] = (
    "  ╭╮  ",
    "╭─╯╰─╮",
    "╰╮∞ ╭╯",
    " ╰──╯ ",
)
_SS3_ARROWS: dict[str, str] = {
    E + "OA": E + "[A",
    E + "OB": E + "[B",
    E + "OC": E + "[C",
    E + "OD": E + "[D",
}
_KEY_TOKEN_RE = re.compile(r"\x1b\[<?[0-9;]*[A-Za-z~]|\x1bO[A-Za-z]|.", re.DOTALL)
_PARTIAL_ESCAPE_RE = re.compile(r"(?:\x1b\[<?[0-9;]*|\x1bO)$")


@dataclass(frozen=True)
class TerminalTheme:
    """Immutable terminal capabilities and ANSI color palette for one session."""

    mode: str
    color: bool
    truecolor: bool
    indexed: bool
    bg: str
    card: str
    composer: str
    focus: str
    fg: str
    dim: str
    rule: str
    blue: str
    purple: str
    mint: str
    accent: str
    chip: str
    active: str
    reset: str
    sand: str
    sage: str
    rose: str
    soft: str

    def ink(self, rgb: str, idx: int, basic: int, bg: bool = False) -> str:
        """Build an ANSI foreground or background color escape for this terminal."""
        if not self.color:
            return ""
        if self.truecolor:
            return run.col(rgb, bg)
        if self.indexed:
            return f"{E}[{48 if bg else 38};5;{idx}m"
        return f"{E}[{basic}m"

    def status_color(self, state: str) -> str:
        """Return the foreground color for a run or tool-call status label."""
        if state in ("failed", "fatal", "offline"):
            return self.rose
        if state in ("running", "succeeded"):
            return self.mint
        return (
            self.sand
            if state in ("starting", "cancelled", "switch_pending")
            else self.dim
        )

    def dot_color(self, state: str, seconds: float) -> str:
        """Return a gently pulsing green color for an active tool call."""
        if state != "running" or not self.color:
            return self.status_color(state)
        phase = 0.5 + 0.5 * math.cos(math.tau * seconds / 1.8)
        rgb = bytes(
            round(a + (b - a) * phase) for a, b in zip((17, 80, 50), (112, 255, 164))
        ).hex()
        palette = (22, 28, 35, 41, 42, 48, 84, 120)
        return self.ink(rgb, palette[round(phase * (len(palette) - 1))], 32)

    def spectrum(
        self,
        text: str,
        shift: float = -2.0,
        brightness: float = 1.0,
    ) -> str:
        """Apply a violet-to-blue gradient sweep across ``text``."""
        if not self.color:
            return text
        ends = (
            (175, 113, 255),
            (114, 155, 255),
            (65, 143, 242),
            (142, 157, 255),
            (151, 94, 245),
        )
        chunks: list[str] = []
        last: str | None = None
        for i, ch in enumerate(text):
            frac = i / max(1, len(text) - 1)
            scaled = frac * 3.999
            idx = int(scaled)
            glow = max(0.0, 1.0 - abs(frac - shift) * 8.0)
            rgb = [
                min(
                    255,
                    round(brightness * (a + (b - a) * (scaled - idx)) + glow * 35.0),
                )
                for a, b in zip(ends[idx], ends[idx + 1], strict=True)
            ]
            tone = self.ink(
                bytes(rgb).hex(),
                16
                + sum(round(v / 51) * m for v, m in zip(rgb, (36, 6, 1), strict=True)),
                (35, 34, 36, 35)[idx],
            )
            if tone != last:
                chunks.append(tone)
                last = tone
            chunks.append(ch)
        return "".join(chunks)

    @classmethod
    def detect(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        mode: str | None = None,
        color: bool | None = None,
    ) -> TerminalTheme:
        """Detect terminal color and image capabilities from environment variables."""
        environ = os.environ if env is None else env
        term = environ.get("TERM", "")
        use_color = ("NO_COLOR" not in environ) if color is None else color
        native_iterm = (
            environ.get("TERM_PROGRAM") == "iTerm.app"
            and not any(environ.get(s) for s in ("TMUX", "STY", "SSH_CONNECTION"))
            and not term.startswith(("screen", "tmux"))
        )
        truecolor = native_iterm or environ.get("COLORTERM", "") in (
            "truecolor",
            "24bit",
        )
        indexed = "256" in term
        resolved_mode = environ.get("RPENT_IMAGES", "auto") if mode is None else mode
        if (
            resolved_mode == "auto"
            and term == "xterm-kitty"
            and not (environ.get("TMUX") or environ.get("STY"))
        ):
            resolved_mode = "kitty"
        if resolved_mode == "auto":
            resolved_mode = (
                "iterm"
                if native_iterm
                else ("blocks" if use_color and (truecolor or indexed) else "ascii")
            )
        if resolved_mode == "blocks" and not (use_color and (truecolor or indexed)):
            resolved_mode = "ascii"

        def _ink(rgb: str, idx: int, basic: int, is_bg: bool = False) -> str:
            if not use_color:
                return ""
            if truecolor:
                return run.col(rgb, is_bg)
            if indexed:
                return f"{E}[{48 if is_bg else 38};5;{idx}m"
            return f"{E}[{basic}m"

        return cls(
            mode=resolved_mode,
            color=use_color,
            truecolor=truecolor,
            indexed=indexed,
            bg=_ink("0b0b0b", 232, 40, True),
            card=_ink("161616", 234, 40, True),
            composer=_ink("1e1e1e", 235, 40, True),
            focus=_ink("213044", 24, 44, True),
            fg=_ink("e4e4e4", 254, 37),
            dim=_ink("999999", 246, 37),
            rule=_ink("343434", 237, 37),
            blue=_ink("80bdff", 75, 36),
            purple=_ink("b4a1ff", 147, 35),
            mint=_ink("69ddbb", 79, 32),
            accent=_ink("263c57", 24, 44, True),
            chip=_ink("24252a", 235, 40, True),
            active=_ink("193931", 23, 40, True),
            reset=E + "[0m",
            sand=_ink("e8b78a", 180, 33),
            sage=_ink("a9d0b3", 151, 32),
            rose=_ink("f09497", 210, 31),
            soft=_ink("b6bec9", 250, 37),
        )


def parse_terminal_keys(pending: str, chunk: str) -> tuple[list[str], str]:
    """Tokenize terminal input into complete keys plus any trailing partial sequence.

    Handles both CSI (``ESC [ ...``) and SS3 (``ESC O ...``) escape sequences so
    application-mode keys such as Home/End/F1 never split into bare ``ESC``.
    """
    data = pending + chunk
    new_pending = ""
    partial = _PARTIAL_ESCAPE_RE.search(data)
    if partial:
        new_pending = data[partial.start() :]
        data = data[: partial.start()]
    tokens = _KEY_TOKEN_RE.findall(data)
    return tokens, new_pending


def splash(w: int, h: int, phase: float, theme: TerminalTheme) -> str:
    """Render the procedural Unicode/ANSI opening splash centered in ``(w, h)``."""
    out = [theme.bg, run.pos(1, 1)]
    y = (h - len(_SPLASH_ART)) // 2 + 1
    for j, line in enumerate(_SPLASH_ART):
        out.extend(
            [
                run.pos(y + j, (w - len(line)) // 2 + 1),
                theme.spectrum(line, phase * 1.4 - 0.2 - j * 0.018),
            ]
        )
    return "".join(out) + theme.reset


def python_styles(text: str, theme: TerminalTheme) -> Iterator[tuple[str, list[str]]]:
    """Color Python source by token before wrapping, without executing it."""
    lines = text.splitlines()
    colors = [[theme.fg] * len(line) for line in lines]
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            row, start = tok.start
            last, stop = tok.end
            if not 1 <= row <= len(lines):
                continue
            tone: str | None = None
            if tok.type == tokenize.NAME:
                if keyword.iskeyword(tok.string):
                    tone = theme.purple
                elif tok.line[stop:].lstrip().startswith("("):
                    tone = theme.blue
            elif tok.type == tokenize.STRING:
                tone = (
                    theme.soft
                    if tok.line[stop:].lstrip().startswith((":", "]"))
                    else theme.sage
                )
            elif tok.type == tokenize.NUMBER:
                tone = theme.sand
            elif tok.type == tokenize.COMMENT:
                tone = theme.dim
            elif tok.type == tokenize.OP:
                tone = theme.soft
            if tone is not None:
                for i in range(row - 1, min(last, len(lines))):
                    left = start if i == row - 1 else 0
                    right = stop if i == last - 1 else len(lines[i])
                    colors[i][left:right] = [tone] * (right - left)
    except (tokenize.TokenError, IndentationError):
        pass
    yield from zip(lines, colors, strict=True)


def styled_rows(
    kind: str,
    text: str,
    w: int,
    theme: TerminalTheme,
) -> Iterator[tuple[str, str]]:
    """Wrap and syntax-highlight one logical transcript or inspector row."""
    padding = "  " if kind in ("python", "receipt") else ""
    if kind == "python":
        source: Iterator[tuple[str, list[str]]] | list[tuple[str, list[str]]] = (
            python_styles(text, theme)
        )
    else:
        main = {
            "receipt": theme.dim,
            "cell": theme.purple,
            "status": theme.soft,
        }.get(kind, theme.fg)
        source = [(line, [main] * len(line)) for line in text.splitlines() or [""]]
    for line, colors in source:
        if kind in ("receipt", "status", "help"):
            for match in re.finditer(
                r"↳|/\w+|\b(?:True|False|success|finish|error|failed|\d+(?:\.\d+)?s?)\b",
                line,
            ):
                token = match.group()
                tone = theme.sand
                if token in ("True", "success", "↳", "finish"):
                    tone = theme.mint
                elif token in ("error", "failed"):
                    tone = theme.rose
                elif token == "False":
                    tone = theme.soft
                elif token.startswith("/"):
                    tone = theme.blue
                colors[match.start() : match.end()] = [tone] * len(token)
        elif kind in ("calls", "observer"):
            for match in re.finditer(
                r'"(?:tool|tool_name|status|event|anomaly|summary)"|\b(?:true|false|null)\b',
                line,
            ):
                tone = theme.blue if match.group().startswith('"') else theme.purple
                colors[match.start() : match.end()] = [tone] * len(match.group())
        offset = 0
        for part in run.wrap(line, w - len(padding)) if line else [""]:
            tones = colors[offset : offset + len(part)]
            offset += len(part)
            if not theme.color:
                yield "", padding + part
                continue
            chunks = [padding]
            prior: str | None = None
            for ch, tone in zip(part, tones, strict=True):
                if prior != tone:
                    chunks.append(tone)
                    prior = tone
                chunks.append(ch)
            yield theme.fg, "".join(chunks)


def logo_readiness(session: api.Client) -> tuple[float, bool]:
    """Return ``(ready_fraction, is_loading)`` for active runtime services."""
    state = session.state
    runtime = state["runtime"]
    phase = state["session_state"]
    if (
        session.error
        or state["error"]
        or phase == "fatal"
        or any(item["status"] == "failed" for item in runtime.values())
    ):
        return 0.0, False
    active = phase in ("task_starting", "running", "switch_pending")
    statuses = [
        runtime[c["name"]]["status"]
        for c in session.spec["runtime_components"]
        if c["name"] in runtime and (active or c.get("scope") != "unique")
    ]
    loading = (
        phase in ("starting_shared_services", "task_starting", "switch_pending")
        or "starting" in statuses
    )
    if not statuses:
        return float(not loading), loading
    return statuses.count("ready") / len(statuses), loading


class Dashboard(Controls):
    """Full-screen terminal Dashboard renderer with mouse and keyboard controls."""

    supports_video = True

    def __init__(
        self,
        session: api.Client,
        *,
        theme: TerminalTheme | None = None,
    ) -> None:
        super().__init__(session)
        self.theme = TerminalTheme.detect() if theme is None else theme
        self.camera_pane = kitty_view.KittyPane(101)
        self.layout = Layout()
        self.clip_pool = ThreadPoolExecutor(max_workers=1)
        self.cached_frame: tuple[Any, Any] | None = None
        # Never replay historical actions on attachment.
        self.action_cursor = len(session.timeline)
        self.loading_since: float | None = None
        self.action_generation: int = session.state["task_generation"]
        self.action_job: Future[api.Movie] | None = None
        self.clip: api.Movie | None = None
        self.clip_step: int | None = None
        self.call_rows: dict[int, str] = {}
        self.caret_x = 5
        self.caret_dirty = False

    def live(self) -> None:
        """Stop manual and automatic video playback and return to live camera view."""
        super().live()
        self.action_cursor = len(self.session.timeline)
        if self.action_job is not None:
            pending_clip = self.action_job
            self.action_job = None
            pending_clip.add_done_callback(_discard_movie_future)
            pending_clip.cancel()
        if self.clip is not None:
            self.clip.close()
            self.clip = None
            self.imagekey = None
        self.clip_step = None

    def close(self) -> None:
        """Release foreground and background clip executors and active videos."""
        super().close()
        self.clip_pool.shutdown(wait=True)

    def follow_actions(self, visible: bool) -> None:
        """Play new primary-camera action clips in timeline order without blocking."""
        session = self.session
        if self.action_generation != session.state["task_generation"]:
            self.live()
            self.action_generation = session.state["task_generation"]
            self.action_cursor = 0
        primary_cam = session.primary_camera
        if (
            not visible
            or not primary_cam
            or self.cam != primary_cam
            or self.manual_video_active
            or session.error
        ):
            if not self.manual_video_active:
                self.live()
            else:
                self.action_cursor = len(session.timeline)
            return
        if self.clip is not None:
            return
        if self.action_job is not None:
            if not self.action_job.done():
                return
            job, self.action_job = self.action_job, None
            try:
                self.clip = job.result()
                self.clip.start = time.monotonic()
                return
            except Exception:
                self.clip_step = None
        while self.action_cursor < len(session.timeline):
            item = session.timeline[self.action_cursor]
            self.action_cursor += 1
            if item.get("has_action_video"):
                self.clip_step = item["step"]
                self.action_job = self.clip_pool.submit(session.movie, self.clip_step)
                return

    def mouse(self, button: int, x: int, y: int, released: bool = False) -> None:
        """Process SGR mouse press, drag, wheel, and release events."""
        if self.intro is not None:
            self.key(" ")
            return
        try:
            if self.layout.pointer(button, x, y, released):
                return
        except OSError:
            self.note = "Layout changed, but could not save preferences"
            return
        if released:
            return
        if button in (64, 65):
            self.key(E + ("[A" if button == 64 else "[B"))
            return
        if button != 0:
            return
        for row, lo, hi, action in reversed(self.hits):
            if y == row and lo <= x <= hi:
                if action == "@edit":
                    self.cursor = self.text_start
                    px = lo
                    while self.cursor < len(self.buf) and px < x:
                        px += width(self.buf[self.cursor])
                        self.cursor += 1
                elif action == "@send":
                    if self.buf.strip():
                        self.key("\r")
                elif action == "@commands":
                    self.key("\r" if self.buf else "/")
                elif action.startswith("@pick:"):
                    self.select(action[6:])
                else:
                    self.submit(action)
                return

    def key(self, k: str) -> None:
        """Process one decoded terminal key or escape sequence."""
        k = _SS3_ARROWS.get(k, k)
        if k.startswith(E + "O"):
            # Ignore non-arrow SS3 sequences (Home/End/F1-F4) rather than treating
            # their leading ESC as an interrupt.
            return
        task_spec = self.task_spec
        if self.intro is not None:
            self.intro = None
            self.last = None
            self.started = time.monotonic()
            if k in ("\r", "\n", " ", E):
                return
        m = self.matches()
        self.choice %= max(1, len(m))
        if k == E:
            manual = self.manual_video_active
            if manual or self.clip or self.action_job:
                self.live()
            if (
                not manual
                and not self.buf
                and self.view == "trace"
                and self.session.interactive
                and self.session.state["interaction"]["planner_activity"] == "busy"
            ):
                self.submit("/interrupt")
                return
            self.view = "trace"
            self.note = ""
            self.offset = 0
            self.buf = ""
            self.cursor = self.choice = 0
        elif k in ("\x03", "\x04"):
            self.done = True
        elif k in (E + "[A", E + "[B"):
            delta = 1 if k[-1] == "B" else -1
            if m:
                self.choice = (self.choice + delta) % len(m)
            else:
                self.offset = max(
                    0, self.offset + (delta if self.view != "trace" else -delta) * 3
                )
        elif k in (E + "[C", E + "[D"):
            self.cursor = max(
                0, min(len(self.buf), self.cursor + (1 if k[-1] == "C" else -1))
            )
        elif k == "\t" and m:
            self.buf = "/" + m[self.choice]
            if self.buf == task_spec["command"] and task_spec["fields"]:
                self.buf += " "
            self.cursor = len(self.buf)
            self.choice = 0
        elif k in ("\n", "\r"):
            if m and (
                self.buf.strip() != "/" + m[self.choice]
                or (self.buf == task_spec["command"] and task_spec["fields"])
            ):
                self.select("/" + m[self.choice])
                return
            self.submit(self.buf.strip())
            self.buf = ""
            self.cursor = self.choice = 0
        elif k in ("\x7f", "\b"):
            if self.cursor:
                self.buf = self.buf[: self.cursor - 1] + self.buf[self.cursor :]
                self.cursor -= 1
            self.choice = 0
        elif k == "\x15":
            self.buf = ""
            self.cursor = self.choice = 0
        elif len(k) == 1 and k.isprintable() and len(self.buf) < 2000:
            self.buf = self.buf[: self.cursor] + k + self.buf[self.cursor :]
            self.cursor += 1
            self.choice = 0
            self.note = ""

    def lines(self, w: int) -> list[tuple[str, str]]:
        """Render the active left-pane view into styled, wrapped lines."""
        session = self.session
        if self.view == "trace":
            items = list(api.trace(session.events))
        else:
            rows = (
                [self.draft or "No draft yet."]
                if self.view == "draft"
                else self.info(self.view)
            )
            items = [(self.view, row) for row in rows]
        self.call_rows = {}
        rendered: list[tuple[str, str]] = []
        statuses: Iterator[str] = iter(())
        if self.view == "trace":
            state = session.state["state"]
            pending = (
                "offline"
                if session.error
                else state
                if state in ("running", "failed", "fatal", "cancelled")
                else "idle"
            )
            statuses = iter(api.call_states(session.events, pending))
        for kind, text in items:
            if kind == "cell":
                self.call_rows[len(rendered)] = next(statuses)
            rendered.extend(styled_rows(kind, text, w, self.theme))
        return rendered

    def _txt(
        self,
        out: list[str],
        cols: int,
        rows: int,
        y: int,
        x: int,
        size: int,
        text: str = "",
        tone: str | None = None,
        base: str | None = None,
    ) -> None:
        if size > 0 and 1 <= y <= rows and x <= cols:
            out.append(
                run.pos(y, x)
                + (self.theme.bg if base is None else base)
                + (self.theme.fg if tone is None else tone)
                + fit(text, min(cols - x + 1, size))
            )

    def _button(
        self,
        out: list[str],
        cols: int,
        rows: int,
        y: int,
        x: int,
        label: str,
        action: str,
        selected: bool = False,
    ) -> int:
        theme = self.theme
        name = f"[{label}]" if selected and not theme.color else f" {label} "
        self._txt(
            out,
            cols,
            rows,
            y,
            x,
            len(name),
            name,
            theme.blue if selected else theme.fg,
            theme.accent if selected else theme.chip,
        )
        self.hits.append((y, x, x + len(name) - 1, action))
        return x + len(name) + 1

    def _draw_header(self, out: list[str], cols: int, rows: int) -> None:
        session = self.session
        theme = self.theme
        self.hits.extend([(1, 2, 6, "/logo"), (2, 2, 6, "/logo")])
        title = " · ".join(c["label"] for c in self.components(False)) or "RPent"
        self._txt(out, cols, rows, 1, 8, cols - 8, title, theme.fg)
        if cols > 59:
            self._txt(
                out,
                cols,
                rows,
                1,
                22,
                cols - 44,
                str(session.config.get("planner") or ""),
                theme.dim,
            )
        tag = "Interactive" if session.interactive else "Live · read only"
        if cols > 48:
            self._txt(
                out,
                cols,
                rows,
                1,
                cols - 22,
                21,
                tag,
                theme.mint if session.interactive else theme.dim,
            )
        else:
            self._txt(
                out,
                cols,
                rows,
                1,
                cols - 11,
                10,
                "Control" if session.interactive else "Read only",
                theme.dim,
            )

    def _draw_agent_pane(
        self,
        out: list[str],
        cols: int,
        rows: int,
        w: int,
        lastrow: int,
        side: bool,
    ) -> None:
        session = self.session
        theme = self.theme
        commands = self.commands
        task_spec = self.task_spec
        for y in range(3, lastrow + 1):
            self._txt(out, cols, rows, y, 1, w)
            if side:
                self._txt(
                    out,
                    cols,
                    rows,
                    y,
                    w + 1,
                    1,
                    "│",
                    theme.blue
                    if self.layout.drag and self.layout.drag[0] == "width"
                    else theme.rule,
                )
        bx = 3
        for name, label in (
            ("trace", "Agent"),
            ("calls", "Calls"),
            ("observer", "Observer"),
            ("status", "Status"),
        ):
            if bx + len(label) + 2 < w:
                bx = self._button(
                    out, cols, rows, 3, bx, label, "/" + name, self.view == name
                )

        # Render run state plus an explicit native-result badge (`solved` vs `not solved`)
        # whenever the TaskRun finished cleanly or the environment reported `terminated`.
        status = "offline" if session.error else session.state["state"]
        terminated = bool(session.state.get("terminated"))
        show_result_badge = not session.error and (status == "succeeded" or terminated)
        badge_text = "solved" if terminated else "not solved"
        badge_tone = theme.mint if terminated else theme.rose
        combined_width = len(status) + (len(badge_text) + 3 if show_result_badge else 0)
        status_x: int | None = None
        if w >= bx + combined_width + 1:
            status_x = w - combined_width
            self._txt(
                out,
                cols,
                rows,
                3,
                status_x,
                len(status),
                status,
                theme.status_color(status),
            )
            if show_result_badge:
                sep_x = status_x + len(status)
                self._txt(out, cols, rows, 3, sep_x, 3, " · ", theme.dim)
                self._txt(
                    out,
                    cols,
                    rows,
                    3,
                    sep_x + 3,
                    len(badge_text),
                    badge_text,
                    badge_tone,
                )
        else:
            compact_text = badge_text if show_result_badge else status
            compact_tone = (
                badge_tone if show_result_badge else theme.status_color(status)
            )
            if w >= bx + len(compact_text) + 1:
                status_x = w - len(compact_text)
                self._txt(
                    out,
                    cols,
                    rows,
                    3,
                    status_x,
                    len(compact_text),
                    compact_text,
                    compact_tone,
                )

        if self.view not in ("trace", "calls", "observer", "status") and bx + len(
            self.view
        ) + 3 < (status_x or w):
            self._button(out, cols, rows, 3, bx, "/" + self.view, "/" + self.view, True)

        top = 5
        if self.view == "trace":
            for s in run.wrap(self.task_text(), w - 6):
                if top >= lastrow - 2:
                    break
                self._txt(
                    out, cols, rows, top, 2, w - 2, "  " + s, theme.fg, theme.card
                )
                self._txt(out, cols, rows, top, 2, 1, "│", theme.blue, theme.card)
                top += 1
            top += 1
        matches = self.matches()
        menuheight = min(len(matches), 6, max(1, lastrow - 4))
        capacity = max(0, lastrow - top + 1 - menuheight)
        self.pulsing_rows = []
        if capacity:
            lines = self.lines(w - 5)
            self.offset = min(self.offset, max(0, len(lines) - capacity))
            start_idx = (
                max(0, len(lines) - capacity - self.offset)
                if self.view == "trace"
                else self.offset
            )
            for j, (tone, s) in enumerate(lines[start_idx : start_idx + capacity]):
                # styled_rows strips control characters before adding our ANSI codes.
                out.append(run.pos(top + j, 3) + theme.bg + tone + s + theme.reset)
                result = self.call_rows.get(start_idx + j)
                if result == "running":
                    self.pulsing_rows.append(top + j)
                elif result:
                    self._txt(
                        out,
                        cols,
                        rows,
                        top + j,
                        3,
                        1,
                        "●",
                        theme.status_color(result),
                    )
        if matches:
            base = min(max(0, self.choice - menuheight + 2), len(matches) - menuheight)
            for j, name in enumerate(matches[base : base + menuheight]):
                row_y = lastrow - menuheight + 1 + j
                self.hits.append((row_y, 2, w - 1, "@pick:/" + name))
                sel = j + base == self.choice
                self._txt(
                    out,
                    cols,
                    rows,
                    row_y,
                    2,
                    w - 2,
                    (" › " if sel else "   ")
                    + ("/" + name).ljust(19)
                    + "  "
                    + (
                        commands.get(name, "Dashboard")
                        .removeprefix(task_spec["command"])
                        .strip()
                        or "Dashboard"
                    ),
                    theme.blue if sel else theme.dim,
                    theme.focus if sel else theme.card,
                )

    def _draw_side_pane(
        self,
        out: list[str],
        cols: int,
        rows: int,
        x: int,
        right: int,
        h: int,
        lastrow: int,
    ) -> None:
        session = self.session
        theme = self.theme
        title = "Video" if self.movie else "Camera"
        if self.clip_step is not None:
            title = f"Clip {self.clip_step:02d}"
        self._txt(out, cols, rows, 3, x, right, title, theme.fg)
        bx = x + 9 if right >= 37 else x
        for cam in session.cameras:
            label = cam.title()
            if bx + len(label) + 2 > cols:
                break
            bx = self._button(
                out, cols, rows, 3, bx, label, "/camera " + cam, self.cam == cam
            )
        start = 5 + h
        for y in range(start, lastrow + 1):
            self._txt(out, cols, rows, y, x, right)
        self._txt(
            out,
            cols,
            rows,
            start,
            x,
            right,
            "─" * right,
            theme.blue
            if self.layout.drag and self.layout.drag[0] == "height"
            else theme.rule,
        )
        self._txt(out, cols, rows, start + 1, x, right, "Action timeline", theme.fg)
        if session.state["has_video"]:
            self._button(
                out,
                cols,
                rows,
                start + 1,
                cols - 10,
                "Episode",
                "/video",
                bool(self.movie),
            )
        limit = max(0, lastrow - start - 2)
        for j, entry in enumerate(session.timeline[-limit:] if limit else []):
            y = start + 3 + j
            self._txt(out, cols, rows, y, x, 4, f"{entry['step']:02d}", theme.dim)
            self.hits.append((y, x, x + right - 1, f"/step {entry['step']}"))
            if entry.get("has_action_video"):
                self._button(out, cols, rows, y, x + 4, "▶", f"/video {entry['step']}")
                self._txt(
                    out, cols, rows, y, x + 8, right - 20, entry["action"], theme.fg
                )
            else:
                self._txt(
                    out, cols, rows, y, x + 4, right - 16, entry["action"], theme.fg
                )
            result = entry.get("result")
            ok = result.get("ok") if isinstance(result, dict) else None
            elapsed = entry.get("elapsed_s")
            icon = "✓" if ok is True else "!" if ok is False else "·"
            self._txt(
                out,
                cols,
                rows,
                y,
                x + right - 11,
                11,
                icon + (f" {elapsed:.2f} s" if elapsed is not None else ""),
                theme.mint if ok is True else theme.sand if ok is False else theme.dim,
            )

    def _draw_composer(self, out: list[str], cols: int, rows: int) -> None:
        session = self.session
        theme = self.theme
        task_spec = self.task_spec
        self._txt(
            out,
            cols,
            rows,
            rows - 5,
            2,
            cols - 2,
            session.error
            or session.state.get("control_error")
            or self.note
            or self.hint,
            theme.dim,
        )
        for row in range(rows - 4, rows):
            self._txt(out, cols, rows, row, 2, cols - 2, "", theme.fg, theme.composer)
            self._txt(out, cols, rows, row, 2, 1, "│", theme.blue, theme.composer)

        send_label = "Send" if session.interactive else "Draft"
        self._txt(
            out, cols, rows, rows - 1, 5, 9, send_label, theme.blue, theme.composer
        )
        self.hits.append(
            (rows - 1, 4, 12, "@send" if session.interactive else "/draft")
        )

        # Derive status-bar hitboxes from the actual rendered spans rather than
        # hardcoded column offsets so clicks stay aligned at every width.
        status_right = cols - 34 if cols > 85 else cols - 2
        cursor_x = 14
        model_raw = self.model()
        model_budget = min(24, max(0, status_right - cursor_x))
        if model_budget > 0:
            model_text = (
                model_raw
                if len(model_raw) <= model_budget
                else model_raw[: max(1, model_budget - 1)] + "…"
            )
            model_span = min(model_budget, max(len(model_text), 1))
            self._txt(
                out,
                cols,
                rows,
                rows - 1,
                cursor_x,
                model_span,
                model_text,
                theme.dim,
                theme.composer,
            )
            self.hits.append(
                (rows - 1, cursor_x, cursor_x + model_span - 1, "/planner")
            )
            cursor_x += model_span + 2

        am_text = str(self.component("action_model").get("label", ""))
        am_budget = max(0, status_right - cursor_x)
        if am_text and am_budget > 0:
            am_span = min(am_budget, len(am_text))
            self._txt(
                out,
                cols,
                rows,
                rows - 1,
                cursor_x,
                am_span,
                am_text,
                theme.dim,
                theme.composer,
            )
            self.hits.append((rows - 1, cursor_x, cursor_x + am_span - 1, "/am"))

        if cols > 85:
            self._txt(
                out,
                cols,
                rows,
                rows - 1,
                cols - 33,
                32,
                session.state["session_state"],
                theme.dim,
                theme.composer,
            )

        before = self.buf[: self.cursor]
        span = cols - 21 if cols >= 60 else cols - 7
        while sum(map(width, before)) >= span - 1:
            before = before[1:]
        self.text_start = self.cursor - len(before)
        self.hits.append((rows - 3, 5, 4 + span, "@edit"))
        if cols >= 60:
            self._button(
                out,
                cols,
                rows,
                rows - 3,
                cols - 15,
                "Commands /"
                if not self.buf
                else (
                    "Select ↵"
                    if self.buf.startswith("/")
                    else "Send"
                    if session.interactive
                    else "Save draft"
                ),
                "@commands",
                bool(self.buf),
            )
        self._txt(
            out,
            cols,
            rows,
            rows - 3,
            5,
            span,
            self.buf[self.text_start :]
            if self.buf
            else (
                "  " + task_spec["usage"]
                if session.interactive
                and session.state["interaction"]["input_mode"] == "command_only"
                else "  Message or / for commands"
                if session.interactive
                else "  Draft a task or type / for commands"
            ),
            theme.fg if self.buf else theme.dim,
            theme.composer,
        )
        self.caret_x = 5 + sum(map(width, before))
        self.caret_dirty = True
        self._txt(
            out,
            cols,
            rows,
            rows,
            2,
            cols - 2,
            "↑↓ navigate   Tab complete   Esc return   Ctrl+C quit",
            theme.dim,
        )
        if cols > 80:
            self._txt(
                out, cols, rows, rows, cols - 20, 20, "/help for shortcuts", theme.dim
            )
            self.hits.append((rows, cols - 20, cols, "/help"))

    def _draw_badge(self, out: list[str], cols: int, rows: int) -> None:
        theme = self.theme
        level, loading = logo_readiness(self.session)
        if not loading:
            self.loading_since = None
        elif self.loading_since is None:
            self.loading_since = time.monotonic()

        if loading:
            step = int((time.monotonic() - self.loading_since) * 12) % 12
            badge_frame: Any = ("loading", step, round(level, 2))
        else:
            badge_frame = ("steady", int(level >= 1.0))

        if badge_frame == self.badge_frame:
            return
        if loading and theme.color:
            shift = ((badge_frame[1] / 12.0) * 1.4) - 0.2
            brightness = 0.55 + 0.45 * level
            styled = theme.spectrum("  ∞  ", shift=shift, brightness=brightness)
            out.append(run.pos(1, 2) + theme.bg + styled + theme.reset)
        else:
            tone = theme.purple if level >= 1.0 else theme.dim
            self._txt(out, cols, rows, 1, 2, 5, "  ∞  ", tone)
        self.badge_frame = badge_frame

    def _draw_media(
        self,
        out: list[str],
        side: bool,
        ix: int,
        iw: int,
        h: int,
    ) -> None:
        session = self.session
        theme = self.theme

        def render(frame: Any) -> str:
            return picture(
                frame,
                ix,
                5,
                iw,
                h,
                mode=theme.mode,
                true=theme.truecolor,
                bg=theme.bg,
                fg=theme.fg,
                kitty_pane=self.camera_pane,
            )

        if self.movie and not side:
            self.live()
            self.note = (
                "Video needs at least 76 columns and 19 rows with images enabled"
            )
        if side and self.movie:
            frame = self.movie.frame()
            if frame is None:
                self.live()
                self.note = ""
            elif self.imagekey != self.movie.index:
                self.imagekey = self.movie.index
                out.append(render(frame))
        elif side and self.clip:
            frame = self.clip.frame()
            if frame is None:
                self.clip.close()
                self.clip = None
                self.clip_step = None
                self.imagekey = None
            elif self.imagekey != (self.clip_step, self.clip.index):
                self.imagekey = (self.clip_step, self.clip.index)
                out.append(render(frame))
        elif side and self.cam and self.action_job is None:
            ik = (
                session.camera_sources[self.cam],
                session.state["task_generation"],
                session.state["frame_idx"],
            )
            if self.imagekey != ik and not session.error:
                try:
                    if self.cached_frame and self.cached_frame[0] == ik:
                        frame = self.cached_frame[1]
                    else:
                        frame = session.frame(self.cam)
                        if frame is not None:
                            self.cached_frame = (ik, frame)
                    if frame is not None:
                        self.imagekey = ik
                        out.append(render(frame))
                except ImportError:
                    self.imagekey = ik
                    self.note = (
                        "Install tool-tui (`./rpent-install.sh install tool-tui`) "
                        "for camera/video rendering"
                    )
                except httpx.HTTPError as exc:
                    session.error = str(exc)
                    session.rev += 1

    def draw(self, W: int, H: int) -> str:
        """Render changed panes for a ``(W, H)`` terminal and return ANSI output."""
        session = self.session
        theme = self.theme
        cols = W - 1
        rows = H
        if self.intro is not None:
            phase = (time.monotonic() - self.intro) / 2.25
            if phase < 1 and rows >= 13 and cols >= 33:
                wipe = ""
                if self.splash_size != (cols, rows):
                    self.splash_size = (cols, rows)
                    wipe = (
                        E
                        + "[2J"
                        + "".join(
                            run.pos(y, 1) + theme.bg + " " * cols
                            for y in range(1, rows + 1)
                        )
                    )
                return wipe + splash(cols, rows, phase, theme)
            self.last = None
            self.intro = None
            self.started = time.monotonic()

        self.tick()
        rev = session.rev
        if self.cam not in session.cameras:
            self.cam = next(iter(session.cameras), "")
        if cols < 75 or rows < 19 or theme.mode == "off":
            self.layout.bounds = self.layout.drag = self.layout.click = None
        if cols < 37 or rows < 12:
            self.last = None
            self.hits = []
            return (
                E
                + "[2J"
                + run.pos(1, 1)
                + theme.fg
                + fit("RPent", cols)
                + run.pos(2, 1)
                + fit("Expand window    Ctrl+C exit", cols)
            )

        out: list[str] = []
        side = cols >= 75 and rows >= 19 and theme.mode != "off"
        self.follow_actions(side)
        lastrow = rows - 6
        aspect = cell_ratio() * (16 / 9 if self.movie else 1)
        w, h = self.layout.panes(cols, lastrow, aspect) if side else (cols, 0)
        right = cols - w - 3
        x = w + 3
        iw = min(right, round(h * aspect))
        ix = x + (right - iw) // 2
        key = (
            cols,
            rows,
            rev,
            self.view,
            self.offset,
            self.cam,
            self.buf,
            self.cursor,
            self.note,
            self.choice,
            self.draft,
            self.clip_step,
            (w, h),
            bool(self.layout.drag),
        )
        repaint = self.last != key
        if repaint:
            full = (
                self.last is None
                or self.last[:2] != (cols, rows)
                or self.last[5] != self.cam
            )
            moved = not full and self.last[-2] != (w, h)
            self.last = key
            self.hits = []
            if full:
                self.imagekey = None
                self.badge_frame = None
                out.append(E + "[2J")
                for y in range(1, rows + 1):
                    self._txt(out, cols, rows, y, 1, cols)
            elif moved:
                self.imagekey = None
                for y in range(3, lastrow + 1):
                    self._txt(out, cols, rows, y, 1, cols)
            self._draw_header(out, cols, rows)
            self._draw_agent_pane(out, cols, rows, w, lastrow, side)
            if side:
                self._draw_side_pane(out, cols, rows, x, right, h, lastrow)
            self._draw_composer(out, cols, rows)

        # Only visible, outstanding tool calls pulse. Scrolling rebuilds their rows.
        if self.pulsing_rows:
            tone = theme.dot_color("running", time.monotonic() - self.started)
            if repaint or tone != self.dot_tone:
                for row in self.pulsing_rows:
                    self._txt(out, cols, rows, row, 3, 1, "●", tone)
                self.dot_tone = tone

        self._draw_badge(out, cols, rows)

        # A steady block stays at the insertion point during video updates.
        if self.caret_dirty:
            glyph = self.buf[self.cursor : self.cursor + 1] or " "
            out.append(
                run.pos(rows - 3, self.caret_x)
                + theme.composer
                + theme.blue
                + E
                + "[7m"
                + glyph
                + theme.reset
            )
            self.caret_dirty = False

        self._draw_media(out, side, ix, iw, h)
        if out:
            out.append(theme.reset + run.pos(rows - 3, 5))
        return "".join(out)


def display(session: api.Client, *, no_intro: bool = False) -> None:
    """Enter the alternate screen, restoring terminal settings even on failure."""
    theme = TerminalTheme.detect()
    dashboard = Dashboard(session, theme=theme)
    if theme.color and not no_intro and not os.getenv("RPENT_NO_INTRO"):
        dashboard.intro = time.monotonic()
    old = termios.tcgetattr(0)
    decode = codecs.getincrementaldecoder("utf8")("ignore")
    try:
        tty.setcbreak(0)
        sys.stdout.write(E + "[?1049h" + E + "[?25l" + E + "[?7l" + E + "[?2004h")
        mouse = not os.environ.get("RPENT_NO_MOUSE")
        if mouse:
            sys.stdout.write(E + "[?1002h" + E + "[?1006h")
        pending = ""
        while not dashboard.done:
            tick_start = time.monotonic()
            update = dashboard.draw(*os.get_terminal_size())
            if update:
                if theme.mode == "kitty" and E + "[2J" in update:
                    sys.stdout.write(dashboard.camera_pane.clear())
                sys.stdout.write(update)
                sys.stdout.flush()
            frame_budget = (1 / 30 if dashboard.intro is not None else None) or (
                1 / 60
                if theme.mode == "kitty"
                and (
                    dashboard.movie
                    or dashboard.clip
                    or dashboard.loading_since is not None
                )
                else 0.033
                if theme.mode == "kitty"
                else 0.08
                if dashboard.loading_since is not None
                else 0.1
                if theme.mode == "iterm"
                else 0.2
            )
            if select.select(
                [0],
                [],
                [],
                max(0.01, frame_budget - (time.monotonic() - tick_start)),
            )[0]:
                raw = os.read(0, 8192)
                if not raw:
                    break
                chunk = decode.decode(raw)
                # Coalesce split escape sequences (e.g. ESC followed immediately
                # by `[A` or `OH`) without delaying a standalone Esc keypress.
                if (pending + chunk).endswith(E) and select.select([0], [], [], 0.025)[
                    0
                ]:
                    extra = os.read(0, 1024)
                    if extra:
                        chunk += decode.decode(extra)
                tokens, pending = parse_terminal_keys(pending, chunk)
                for key in tokens:
                    if key.startswith(E + "[<"):
                        if (
                            mouse
                            and not dashboard.pasting
                            and re.fullmatch(r"\x1b\[<\d{1,4};\d{1,5};\d{1,5}[Mm]", key)
                        ):
                            dashboard.mouse(
                                *map(int, key[3:-1].split(";")),
                                released=key.endswith("m"),
                            )
                        continue
                    if key == E + "[200~":
                        dashboard.pasting = True
                    elif key == E + "[201~":
                        dashboard.pasting = False
                    elif dashboard.pasting and not key.isprintable():
                        dashboard.key(" ")
                    else:
                        dashboard.key(key)
    except KeyboardInterrupt:
        pass
    finally:
        if not os.environ.get("RPENT_NO_MOUSE"):
            sys.stdout.write(E + "[?1006l" + E + "[?1002l")
        if theme.mode == "kitty":
            sys.stdout.write(dashboard.camera_pane.clear())
        termios.tcsetattr(0, termios.TCSADRAIN, old)
        sys.stdout.write(
            theme.reset + E + "[?2004l" + E + "[?7h" + E + "[?25h" + E + "[?1049l"
        )
        sys.stdout.flush()
        dashboard.close()
