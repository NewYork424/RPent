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

"""CLI entrypoint for ``rpent tui`` (interactive terminal Dashboard client)."""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path

_LOG_TAIL_LINES = 30
_SIGTERM_TIMEOUT_S = 5.0
_SIGKILL_TIMEOUT_S = 5.0


def _read_log_tail(log_path: Path, max_lines: int = _LOG_TAIL_LINES) -> str:
    """Return the last ``max_lines`` non-empty lines of ``log_path``."""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    tail = [line.rstrip() for line in lines[-max_lines:] if line.strip()]
    return "\n".join(tail)


def _signal_child(child: subprocess.Popen[bytes], sig: int, *, group: bool) -> None:
    """Send ``sig`` to the child process or its POSIX process group."""
    if group and os.name == "posix":
        try:
            os.killpg(child.pid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        child.send_signal(sig)
    except (ProcessLookupError, OSError):
        pass


def _stop_child(
    child: subprocess.Popen[bytes],
    *,
    shutdown_timeout_s: float = 10.0,
) -> None:
    """Stop a spawned Dashboard process with bounded SIGINT -> SIGTERM -> SIGKILL."""
    if child.poll() is not None:
        return

    stages: tuple[tuple[int, float, bool], ...] = (
        (signal.SIGINT, shutdown_timeout_s, False),
        (signal.SIGTERM, _SIGTERM_TIMEOUT_S, True),
    )
    for sig, timeout_s, use_group in stages:
        if child.poll() is not None:
            return
        _signal_child(child, sig, group=use_group)
        try:
            child.wait(timeout=timeout_s)
            return
        except subprocess.TimeoutExpired:
            continue
        except KeyboardInterrupt:
            # Escalate immediately if the operator hits Ctrl+C a second time
            # so owned simulator/VLA/SAM3 daemons are never orphaned.
            break

    if child.poll() is None:
        kill_sig = signal.SIGKILL if os.name == "posix" else signal.SIGTERM
        _signal_child(child, kill_sig, group=True)
        try:
            child.wait(timeout=_SIGKILL_TIMEOUT_S)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass


@contextmanager
def backend(
    args: Sequence[str],
    *,
    startup_timeout_s: float = 120.0,
    shutdown_timeout_s: float = 10.0,
) -> Iterator[str]:
    """Start a local loopback Dashboard child and stop only this child on exit.

    Args:
        args: Arguments forwarded to ``rpent.cli.main --dashboard``.
        startup_timeout_s: Maximum seconds to wait for ``Dashboard: <url>``.
        shutdown_timeout_s: Maximum seconds to wait after ``SIGINT`` before
            escalating to ``SIGTERM`` and ``SIGKILL``.

    Yields:
        The loopback HTTP URL printed by the Dashboard server.
    """
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "rpent.cli.main",
        "--dashboard",
        *args,
        "--dashboard-host",
        "127.0.0.1",
    ]
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / "dashboard.log"
        with (
            log.open("wb") as output,
            log.open(encoding="utf-8", errors="replace") as reader,
        ):
            child = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=output,
                start_new_session=True,
            )
            try:
                deadline = time.monotonic() + startup_timeout_s
                while time.monotonic() < deadline:
                    line = reader.readline()
                    if line:
                        match = re.fullmatch(
                            r"Dashboard: (http://127\.0\.0\.1:\d+)", line.strip()
                        )
                        if match:
                            yield match[1]
                            if child.poll() not in (None, 0):
                                tail = _read_log_tail(log)
                                if tail:
                                    print(tail, file=sys.stderr)
                                raise RuntimeError(
                                    f"Dashboard exited unexpectedly ({child.returncode})"
                                )
                            return
                        print(line.rstrip(), file=sys.stderr)
                    elif child.poll() is not None:
                        tail = _read_log_tail(log)
                        if tail:
                            print(tail, file=sys.stderr)
                        raise RuntimeError(f"Dashboard exited ({child.returncode})")
                    else:
                        time.sleep(0.05)
                tail = _read_log_tail(log)
                if tail:
                    print(tail, file=sys.stderr)
                raise RuntimeError("Dashboard startup timed out")
            finally:
                _stop_child(child, shutdown_timeout_s=shutdown_timeout_s)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rpent tui",
        allow_abbrev=False,
        description=(
            "Attach with --connect URL or pass --robot NAME and standard "
            "Dashboard options."
        ),
    )
    parser.add_argument(
        "--connect",
        metavar="URL",
        help="Attach to a trusted Dashboard (read only by default)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Allow commands on an attached Dashboard",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print a snapshot and exit",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Use a line prompt without graphics",
    )
    parser.add_argument(
        "--no-intro",
        action="store_true",
        help="Skip the opening logo",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the terminal Dashboard client without altering legacy ``--tui``.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on clean exit, 1 on runtime/connection error).
    """
    parser = _build_parser()
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    if args.connect and rest:
        parser.error("Backend arguments require local launch")
    if not args.connect and not any(
        token.split("=", 1)[0] in ("--robot", "--env") for token in rest
    ):
        parser.error("Specify --connect URL or --robot NAME")
    if not args.connect and (
        args.status or not sys.stdin.isatty() or not sys.stdout.isatty()
    ):
        parser.error("Local launch needs a terminal. Use --connect for snapshots.")
    plain = (
        args.plain
        or os.name != "posix"
        or os.getenv("TERM", "") in ("", "dumb", "unknown")
        or "utf" not in (sys.stdout.encoding or "").lower()
    )
    try:
        import httpx

        from rpent.dashboard.terminal.client import Client
        from rpent.dashboard.terminal.controls import Controls
        from rpent.dashboard.terminal.terminal_format import clean

        if not plain and not args.status:
            from rpent.dashboard.terminal.view import display
    except ImportError as exc:
        parser.error(
            f"{exc}. Install a planner environment (or `./rpent-install.sh install tool-tui`)."
        )
    try:
        with nullcontext(args.connect) if args.connect else backend(rest) as url:
            session = Client(url, interactive=args.interactive or not args.connect)
            try:
                if args.status or not sys.stdin.isatty() or not sys.stdout.isatty():
                    print(clean(session.state))
                elif plain:
                    ui = Controls(session)
                    try:
                        while not ui.done:
                            print(clean(ui.hint))
                            ui.submit(input("> ").strip())
                            while ui.job:
                                time.sleep(0.1)
                                ui.tick()
                            ui.tick()
                            for row in ui.info(ui.view):
                                print(clean(row))
                            print(clean(ui.note))
                    finally:
                        ui.close()
                else:
                    session.listen()
                    display(session, no_intro=args.no_intro)
            finally:
                session.close()
    except (KeyboardInterrupt, EOFError):
        return 0
    except (httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
        print(clean(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
