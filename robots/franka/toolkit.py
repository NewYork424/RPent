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

"""Franka toolkit integrated with RPent's centralized environment state."""

from __future__ import annotations

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from robots.franka import perception as franka_perception
from robots.franka import tools as franka_tools
from robots.franka.flash.common import fingerprint
from rpent import experiment_metrics as metrics
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import ToolResult, iter_tools
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger, get_output_dir

logger = get_logger("franka_toolkit")


def _encode_rgb_png(frame: Any) -> bytes:
    from PIL import Image

    arr = np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager


class ContinuousFrameState(EnvState):
    """Keep the current RGB pair in memory and publish complete PNG files atomically."""

    def __init__(self, directory):
        self._frames = {}
        self._pool = None
        super().__init__(directory)

    def start_frames(self):
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="franka-png")

    def _write_rgb(self, name, step, rgb):
        started = time.monotonic()
        target = self._artifact_file(name, step)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = self._temporary_file(target)
        try:
            data = _encode_rgb_png(rgb)
            temp.write_bytes(data)
            os.replace(temp, target)
            metrics.log(
                "png_saved",
                step=step,
                name=name,
                bytes=len(data),
                elapsed_s=time.monotonic() - started,
            )
            return data
        finally:
            temp.unlink(missing_ok=True)

    def _drain(self, before=None):
        for key, (_, future) in list(self._frames.items()):
            if before is None or key[0] < before:
                future.result()
                self._frames.pop(key)

    def close_frames(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self._drain()

    def reset(self):
        self._drain()
        super().reset()

    def save(self, name, value, *, step=-1, **options):
        if step is None or name not in ("camera.png", "wrist.png"):
            return super().save(name, value, step=step, **options)
        with self._artifact_lock:
            step = self._resolve_read_step(step)
            record = self._record_for(step)
            # Bound memory and surface any earlier write failure. Workers never
            # take the state lock, including when unwinding an aborted step.
            self._drain(before=step)
            key = (step, name)
            if key in self._frames:
                self._frames.pop(key)[1].result()
            rgb = np.array(value, dtype=np.uint8, order="C", copy=True)
            if self._pool is None:
                self._write_rgb(name, step, rgb)
            else:
                self._frames[key] = (
                    rgb,
                    self._pool.submit(self._write_rgb, name, step, rgb),
                )
            record.artifacts.add(name)
            if not self._step_open:
                self._write_manifest()
            return name

    def _discard_step(self, record):
        for key in list(self._frames):
            if key[0] == record.step_idx:
                future = self._frames.pop(key)[1]
                if not future.cancel():
                    future.exception()
        super()._discard_step(record)

    def _frame(self, name, step):
        return self._frames.get((self._resolve_read_step(step), name))

    def load(self, name, *, step=-1):
        frame = self._frame(name, step)
        if frame is not None:
            return frame[0].copy()
        return super().load(name, step=step)

    def load_bytes(self, name, *, step=-1):
        frame = self._frame(name, step)
        if frame is not None:
            return frame[1].result()
        return super().load_bytes(name, step=step)

    def exists(self, name, *, step=-1):
        try:
            if self._frame(name, step) is not None:
                return True
        except LookupError:
            return False
        return super().exists(name, step=step)

    def artifact_path(self, name, *, step=-1):
        frame = self._frame(name, step)
        if frame is not None:
            frame[1].result()
        return super().artifact_path(name, step=step)

    def receipt(self, record):
        # Continuous planning captures its own live views. The execution receipt
        # needs only stable references, never the encoded bytes.
        data = record.to_blob()
        data["images"] = []
        for camera, name, key in (
            ("agentview", "camera.png", "image_cam_path"),
            ("wrist", "wrist.png", "image_wrist_path"),
        ):
            if name in record.artifacts:
                data[key] = str(self._artifact_file(name, record.step_idx))
                data["images"].append(
                    {"camera": camera, "observation_id": str(record.step_idx)}
                )
        return ToolResult(data=data)


class FrankaToolkit(Toolkit):
    """Common RPent tools plus safe single-Franka planner primitives."""

    _tools_module = franka_tools
    _primitives_cls = franka_tools.FrankaPrimitives

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager | None,
        state_output_dir: Path | str | None = None,
    ) -> None:
        runtime_kwargs = dict(runtime_kwargs)
        self.flash_options = runtime_kwargs.pop("flash_options", None)
        self._flash_solved = False
        recording_fingerprint = fingerprint()
        state_type = (
            ContinuousFrameState
            if os.getenv("RPENT_CONTINUOUS_PLANNER") == "1"
            else EnvState
        )
        state = state_type(Path(state_output_dir or get_output_dir()))
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=memory,
            action_model_available=runtime_kwargs.get("model") is not None,
        )
        self._primitives = self._primitives_cls(
            check_cancelled=self.raise_if_cancelled,
            **runtime_kwargs,
        )
        self._register_tools()
        self._state.reset()
        self._state.save("recording_fingerprint.json", recording_fingerprint, step=None)
        record = self._tools_module.dump_state(
            self._primitives,
            self._state,
            command=None,
            result=None,
            elapsed_s=None,
        )
        self._publish_step(record)

    def _register_tools(self) -> None:
        self.add_tools(iter_tools(self._primitives))
        for definition in iter_tools(self._tools_module, franka_perception):
            self.add_tool(
                definition.with_handler(partial(definition, state=self._state))
            )

    def solved(self) -> bool:
        """Return the operator-confirmed Flash replay outcome."""
        return self._flash_solved

    def capture_live_observation_images(
        self,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Return live [agentview, wrist] PNGs without triggering Franka horizontal flip."""
        env = self._primitives.env
        get_live = getattr(env, "get_live_frames", None)
        obs = get_live() if callable(get_live) else env.get_observation()
        if not isinstance(obs, dict):
            return [], []
        metas: list[dict[str, Any]] = []
        pngs: list[bytes] = []
        extra = obs.get("extra_view_images")
        if extra is not None:
            extra_arr = np.asarray(extra)
            if extra_arr.ndim == 4:
                extra_arr = extra_arr[0]
            metas.append({"camera": "agentview"})
            pngs.append(_encode_rgb_png(extra_arr))
        main = obs.get("main_images")
        if main is not None:
            metas.append({"camera": "wrist"})
            pngs.append(_encode_rgb_png(np.asarray(main)))
        if metrics.path:
            for meta in metas:
                meta["_bench_frame"] = getattr(metrics.local, "frame", None)
        return metas, pngs

    def cancel_active_and_wait(self) -> None:
        """Issue out-of-band soft abort before draining active Franka tool calls."""
        abort = getattr(self._primitives.env, "abort_motion", None)
        if callable(abort):
            try:
                abort()
            except Exception as exc:
                logger.warning("Franka soft abort RPC failed: %s", exc)
        super().cancel_active_and_wait()

    def refresh_flash_state(self) -> None:
        """Capture current cameras and TCP without a reset or motion."""
        record = self._tools_module.dump_state(
            self._primitives,
            self._state,
            command={"action": "flash_observe"},
            result={"ok": True},
            elapsed_s=0.0,
        )
        self._publish_step(record)

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        record = self._tools_module.dump_state(
            self._primitives,
            self._state,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        )
        if (
            isinstance(self._state, ContinuousFrameState)
            and self._state._pool is not None
            and command.get("action")
            in {
                "move_pose",
                "move_delta",
                "rotate_delta",
                "set_gripper",
                "open_gripper",
                "close_gripper",
            }
        ):
            output = self._state.receipt(record)
        else:
            output = self._tools_module.view_env_state(
                record.step_idx, state=self._state
            )
        output.data["agent_elapsed_s"] = elapsed_s
        return output
