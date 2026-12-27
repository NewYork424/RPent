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

"""Terminal ANSI escape formatting, Unicode width calculation, and wrapping."""

from __future__ import annotations

import base64
import unicodedata
from collections.abc import Iterator
from typing import Any

E = "\x1b"


def col(hexcode: str, bg: bool = False) -> str:
    """Return a 24-bit ANSI foreground or background color sequence."""
    return (
        E
        + "["
        + ("48" if bg else "38")
        + ";2;"
        + ";".join(str(x) for x in bytes.fromhex(hexcode))
        + "m"
    )


def pos(row: int, column: int) -> str:
    """Return an ANSI cursor positioning sequence (1-based)."""
    return f"{E}[{row};{column}H"


def cw(ch: str) -> int:
    """Return display column width (0, 1, or 2) of a single Unicode character."""
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def clean(value: Any) -> str:
    """Replace non-printable control characters in ``value`` with spaces."""
    return "".join(ch if ch.isprintable() else " " for ch in str(value))


def wrap(value: Any, width_cols: int) -> Iterator[str]:
    """Wrap sanitized text lines to at most ``width_cols`` terminal columns."""
    limit = max(1, width_cols)
    for line in str(value).splitlines():
        cur = ""
        n = 0
        for ch in clean(line):
            ch_w = cw(ch)
            if n + ch_w > limit:
                yield cur
                cur = ""
                n = 0
            cur += ch
            n += ch_w
        yield cur


def fit(value: Any, width_cols: int) -> str:
    """Clip and right-pad ``value`` to exactly ``width_cols`` terminal columns."""
    if width_cols <= 0:
        return ""
    clipped = next(wrap(value, width_cols), "")
    return clipped + " " * max(0, width_cols - sum(map(cw, clipped)))


def encode(img: Any) -> str:
    """Encode a BGR image as base64 JPEG for iTerm2 inline graphics."""
    import cv2

    buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 83])[1]
    return base64.b64encode(buf).decode()


def image(
    row: int,
    column: int,
    width_cols: int,
    height_rows: int,
    data: str,
    *,
    preserve: bool = True,
) -> str:
    """Return an iTerm2 inline image escape sequence at ``(row, column)``."""
    return (
        pos(row, column)
        + f"{E}]1337;File=inline=1;width={width_cols};height={height_rows};"
        f"preserveAspectRatio={int(preserve)}:" + data + "\a"
    )
