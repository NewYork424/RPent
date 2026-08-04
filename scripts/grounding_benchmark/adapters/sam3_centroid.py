"""SAM3 text-prompt centroid adapter for offline feasibility runs."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scripts.grounding_benchmark.adapters.base import SelectionAdapter
from scripts.grounding_benchmark.common.schemas import GroundingSample, PixelCandidate


class Sam3CentroidAdapter(SelectionAdapter):
    """Use local SAM3 to segment a query and return the mask centroid.

    This is a feasibility adapter for method families C/D. Agent/VLM refinement can
    later consume the saved mask/overlay and produce a refined prediction JSONL.
    """

    name = "sam3_centroid"

    def __init__(
        self,
        *,
        checkpoint_path: str | None = None,
        output_dir: str | Path | None = None,
        min_score: float = 0.0,
    ) -> None:
        self.checkpoint_path = checkpoint_path or os.environ.get("SAM3_CHECKPOINT_PATH")
        self.output_dir = Path(output_dir) if output_dir else None
        self.min_score = min_score
        self._engine = None

    def _load_engine(self):
        if self._engine is not None:
            return self._engine, 0.0
        if not self.checkpoint_path:
            raise RuntimeError("SAM3_CHECKPOINT_PATH is not set")
        start = time.perf_counter()
        from robots.libero.sam3_server import Sam3Engine

        self._engine = Sam3Engine.load(self.checkpoint_path)
        return self._engine, time.perf_counter() - start

    @staticmethod
    def _decode_mask(resp: Any) -> np.ndarray | None:
        if not getattr(resp, "found", False) or not getattr(resp, "mask_png_base64", None):
            return None
        raw = base64.b64decode(resp.mask_png_base64)
        mask = np.asarray(Image.open(io.BytesIO(raw)))
        if mask.ndim == 3:
            mask = mask[..., 0]
        return mask > 0

    @staticmethod
    def _write_overlay(image_path: str, mask: np.ndarray, path: Path) -> None:
        image = Image.open(image_path).convert("RGBA")
        red = np.zeros((*mask.shape, 4), dtype=np.uint8)
        red[..., 0] = 255
        red[..., 3] = mask.astype(np.uint8) * 120
        Image.alpha_composite(image, Image.fromarray(red, "RGBA")).save(path)

    def select(self, sample, *, repeat_idx, round_idx, feedback):
        timings: dict[str, float] = {}
        engine, load_s = self._load_engine()
        timings["sam3_load_time"] = load_s
        query = sample.metadata.get("sam3_query") or sample.target_object or sample.task_instruction
        start = time.perf_counter()
        resp = engine.segment(
            Path(sample.rgb_path).read_bytes(),
            text_prompt=query,
            point=None,
            min_score=self.min_score,
        )
        timings["sam3_time"] = time.perf_counter() - start
        mask = self._decode_mask(resp)
        if mask is None or not mask.any():
            return (
                PixelCandidate(
                    u=0,
                    v=0,
                    confidence=float(getattr(resp, "score", 0.0) or 0.0),
                    status="RESEGMENT",
                    revised_query=query,
                    brief_basis=getattr(resp, "reason", "SAM3 found no mask"),
                ),
                timings,
                {"sam3_query": query, "sam3_found": False},
            )
        rows, cols = np.nonzero(mask)
        u = int(np.median(cols))
        v = int(np.median(rows))
        meta = {
            "sam3_query": query,
            "sam3_found": True,
            "sam3_score": float(getattr(resp, "score", 0.0) or 0.0),
            "sam3_box": getattr(resp, "box", None),
            "sam3_mask_pixels": int(mask.sum()),
        }
        if self.output_dir:
            out = self.output_dir / "overlays"
            out.mkdir(parents=True, exist_ok=True)
            overlay = out / f"{sample.sample_id}_{repeat_idx}_{round_idx}_sam3.png"
            self._write_overlay(sample.rgb_path, mask, overlay)
            meta["sam3_overlay_path"] = str(overlay)
        return (
            PixelCandidate(
                u=u,
                v=v,
                confidence=meta["sam3_score"],
                target_description=query,
                brief_basis="SAM3 mask median pixel",
            ),
            timings,
            meta,
        )

