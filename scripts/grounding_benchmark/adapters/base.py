"""Adapter protocol and built-in offline adapters."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from scripts.grounding_benchmark.common.schemas import GroundingSample, PixelCandidate


class SelectionAdapter(ABC):
    name: str

    @abstractmethod
    def select(
        self,
        sample: GroundingSample,
        *,
        repeat_idx: int,
        round_idx: int,
        feedback: list[dict[str, Any]],
    ) -> tuple[PixelCandidate, dict[str, float], dict[str, Any]]:
        """Return one candidate, timing fields, and adapter metadata."""


class CenterAdapter(SelectionAdapter):
    """Dry-run adapter that selects the image center."""

    name = "center_dry_run"

    def select(self, sample, *, repeat_idx, round_idx, feedback):
        with Image.open(sample.rgb_path) as image:
            width, height = image.size
        return (
            PixelCandidate(
                u=width // 2,
                v=height // 2,
                confidence=0.0,
                target_description="image center dry-run point",
                brief_basis="center dry run",
            ),
            {"adapter_time": 0.0},
            {"adapter": self.name},
        )


class PredictionJsonlAdapter(SelectionAdapter):
    """Replay externally generated Agent/VLM pixel predictions."""

    def __init__(self, name: str, path: str | Path) -> None:
        self.name = name
        self.path = Path(path)
        self._by_key: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
        if self.path.exists():
            with self.path.open() as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    key = (
                        str(row["sample_id"]),
                        int(row.get("repeat_idx", 0)),
                        int(row.get("round_idx", 1)),
                    )
                    self._by_key[key].append(row)

    def select(self, sample, *, repeat_idx, round_idx, feedback):
        key = (sample.sample_id, repeat_idx, round_idx)
        rows = self._by_key.get(key)
        if not rows:
            fallback = (sample.sample_id, 0, round_idx)
            rows = self._by_key.get(fallback)
        if not rows:
            raise KeyError(
                f"no prediction for sample={sample.sample_id} repeat={repeat_idx} round={round_idx} in {self.path}"
            )
        row = rows[0]
        timing = row.get("timing") or {}
        meta = {k: v for k, v in row.items() if k not in {"u", "v", "timing"}}
        return PixelCandidate.from_mapping(row), timing, meta

