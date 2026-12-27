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

"""Inline Kitty graphics helpers for the terminal dashboard."""

from __future__ import annotations

import base64
from typing import Any


def command(options: str, data: str = "") -> str:
    """Wrap a Kitty graphics APC command sequence."""
    return "\033_G" + options + ";" + data + "\033\\"


def clear(first_id: int = 101, count: int = 4) -> str:
    """Return escape sequences clearing Kitty image placements in a slot range."""
    return "".join(
        command(f"a=d,d=I,i={image_id},q=2")
        for image_id in range(first_id, first_id + count)
    )


class KittyPane:
    """Double-buffered Kitty graphics placement slot pair."""

    def __init__(self, first: int = 101) -> None:
        self.first = first
        self.slot = 0

    def render(self, frame: Any, x: int, y: int, w: int, h: int) -> str:
        """Upload ``frame`` into the hidden slot and swap placements atomically."""
        import cv2

        old = self.first + self.slot
        self.slot ^= 1
        new = self.first + self.slot
        png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
        payload = base64.b64encode(png).decode("ascii")
        parts: list[str] = []
        for start in range(0, len(payload), 4096):
            more = int(start + 4096 < len(payload))
            opts = f"a=t,f=100,i={new}," if not start else ""
            parts.append(command(opts + f"q=2,m={more}", payload[start : start + 4096]))
        parts.append(
            f"\033[?2026h\033[{y};{x}H"
            + command(f"a=p,i={new},p=1,c={w},r={h},C=1,q=2")
            + command(f"a=d,d=I,i={old},q=2")
            + "\033[?2026l"
        )
        return "".join(parts)

    def clear(self) -> str:
        """Clear both Kitty image slots owned by this pane."""
        return clear(self.first, 2)
