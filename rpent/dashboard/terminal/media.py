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

"""Render Dashboard images in terminal cells or with inline graphics."""

from __future__ import annotations

import fcntl
import struct
import sys
import termios
from typing import Any

from . import kitty_view
from . import terminal_format as run


def cell_ratio() -> float:
    """Read the pixel aspect ratio of a single terminal cell."""
    if not sys.stdout.isatty():
        return 2.0
    try:
        rows, cols, px, py = struct.unpack(
            "HHHH", fcntl.ioctl(1, termios.TIOCGWINSZ, bytes(8))
        )
    except OSError:
        return 2.43
    if rows and px and py and cols:
        ratio = py * cols / (rows * px)
        if 1.2 <= ratio <= 3.5:
            return ratio
    return 2.43


def picture(
    frame: Any,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    mode: str,
    true: bool,
    bg: str,
    fg: str,
    kitty_pane: kitty_view.KittyPane | None = None,
) -> str:
    """Fit ``frame`` inside the target cell area without stretching.

    Args:
        frame: OpenCV BGR image array.
        x: 1-based starting column.
        y: 1-based starting row.
        w: Width in terminal columns.
        h: Height in terminal rows.
        mode: Image rendering mode (``kitty``, ``iterm``, ``blocks``, ``ascii``, ``off``).
        true: Whether 24-bit truecolor ANSI escapes are supported.
        bg: Background ANSI escape sequence.
        fg: Foreground ANSI escape sequence.
        kitty_pane: Instance-owned :class:`KittyPane` for double-buffered Kitty slots.

    Returns:
        Terminal escape sequence string rendering the frame.
    """
    if mode == "off" or w <= 0 or h <= 0:
        return ""
    import cv2

    # Letterbox instead of stretching cameras of different aspect ratios.
    fh, fw = frame.shape[:2]
    target = w / (h * cell_ratio())
    dy = max(0, round((fw / target - fh) / 2))
    dx = max(0, round((fh * target - fw) / 2))
    if dy or dx:
        frame = cv2.copyMakeBorder(
            frame, dy, dy, dx, dx, cv2.BORDER_CONSTANT, value=(11, 11, 11)
        )
    if mode == "kitty":
        pane = kitty_pane if kitty_pane is not None else kitty_view.KittyPane(101)
        return pane.render(frame, x, y, w, h)
    if mode == "iterm":
        return run.image(y, x, w, h, run.encode(frame))
    pix = cv2.resize(frame, (w, h * 2), interpolation=cv2.INTER_AREA)
    if mode == "ascii":
        levels = "  .:;-=+*#%@"
        mono = cv2.cvtColor(pix, cv2.COLOR_BGR2GRAY).reshape(h, 2, w).mean(1)
        return "".join(
            run.pos(y + i, x)
            + bg
            + fg
            + "".join(levels[int(p) * len(levels) // 256] for p in line)
            for i, line in enumerate(mono)
        )
    rgb = pix[:, :, ::-1].tolist()

    def tone(pixel: list[int], base: int) -> str:
        r, g, b = pixel
        if true:
            return f"{run.E}[{base};2;{r};{g};{b}m"
        value = 16 + 36 * round(r / 51) + 6 * round(g / 51) + round(b / 51)
        return f"{run.E}[{base};5;{value}m"

    return (
        "".join(
            run.pos(y + i, x)
            + "".join(
                tone(top, 38) + tone(bottom, 48) + "▀"
                for top, bottom in zip(rgb[i * 2], rgb[i * 2 + 1], strict=True)
            )
            for i in range(h)
        )
        + run.E
        + "[0m"
    )
