# Copyright 2026 RPent Contributors
"""JSONL trace writer for scheduler-driven runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class SchedulerTraceWriter:
    """Append scheduler events to a JSONL file without embedding large artifacts."""

    def __init__(
        self,
        path: str | Path,
        *,
        scheduler_type: str,
        scheduler_version: str,
        episode_id: str,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.scheduler_type = scheduler_type
        self.scheduler_version = scheduler_version
        self.episode_id = episode_id

    def write(self, event: dict[str, Any]) -> None:
        """Append one trace event."""
        record = {
            "episode_id": self.episode_id,
            "scheduler_type": self.scheduler_type,
            "scheduler_version": self.scheduler_version,
            "timestamp": utc_timestamp(),
            **event,
        }
        with self.path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def observation_refs(observation: dict[str, Any] | None) -> dict[str, str | None]:
    """Extract stable artifact paths from a view_driver_state-style observation."""
    if not observation:
        return {}
    return {
        "main": observation.get("image_cam_hi_path")
        or observation.get("image_cam_path")
        or observation.get("image_path"),
        "wrist": observation.get("image_wrist_hi_path")
        or observation.get("image_wrist_path"),
        "world_map": observation.get("world_map_hi") or observation.get("world_map"),
        "wrist_world_map": observation.get("wrist_world_map_hi")
        or observation.get("wrist_world_map"),
    }
