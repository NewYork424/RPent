"""SAM3 geometry sanity baselines."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.grounding_benchmark.adapters.base import SelectionAdapter
from scripts.grounding_benchmark.common.schemas import GroundingSample, PixelCandidate


def _decode_mask(resp) -> np.ndarray | None:
    if not getattr(resp, "found", False) or not getattr(resp, "mask_png_base64", None):
        return None
    arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(resp.mask_png_base64))))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 0


def _distance_transform_point(mask: np.ndarray) -> tuple[int, int]:
    try:
        import cv2
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        return int(x), int(y)
    except Exception:
        rows, cols = np.nonzero(mask)
        return int(np.median(cols)), int(np.median(rows))


def _interior_extreme(mask: np.ndarray, side: str, shrink_px: int) -> tuple[int, int]:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return 0, 0
    cutoff = np.percentile(cols, 80 if side == "right" else 20)
    region = mask & (np.indices(mask.shape)[1] >= cutoff if side == "right" else np.indices(mask.shape)[1] <= cutoff)
    if not region.any():
        region = mask
    x, y = _distance_transform_point(region)
    if side == "right":
        x = max(0, x - shrink_px)
    else:
        x = min(mask.shape[1] - 1, x + shrink_px)
    if not mask[y, x]:
        x, y = _distance_transform_point(mask)
    return x, y


def _major_axis_endpoint(mask: np.ndarray, shrink_px: int) -> tuple[int, int]:
    rows, cols = np.nonzero(mask)
    pts = np.stack([cols, rows], axis=1).astype(float)
    if len(pts) < 3:
        return int(np.median(cols)), int(np.median(rows))
    center = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - center, full_matrices=False)
    axis = vh[0]
    proj = (pts - center) @ axis
    endpoint = pts[int(np.argmax(np.abs(proj)))]
    inward = center - endpoint
    norm = np.linalg.norm(inward) or 1.0
    p = endpoint + inward / norm * shrink_px
    x = int(np.clip(round(p[0]), 0, mask.shape[1] - 1))
    y = int(np.clip(round(p[1]), 0, mask.shape[0] - 1))
    if not mask[y, x]:
        x, y = _distance_transform_point(mask)
    return x, y


class Sam3GeometryAdapter(SelectionAdapter):
    def __init__(self, *, strategy: str = "auto", checkpoint_path: str | None = None, shrink_px: int = 6, min_score: float = 0.0, output_dir: str | Path | None = None) -> None:
        self.strategy = strategy
        self.name = f"sam3_geometry_{strategy}"
        self.checkpoint_path = checkpoint_path or os.environ.get("SAM3_CHECKPOINT_PATH")
        self.shrink_px = shrink_px
        self.min_score = min_score
        self.output_dir = Path(output_dir) if output_dir else None
        self._engine = None

    def _load_engine(self):
        if self._engine is not None:
            return self._engine, 0.0
        if not self.checkpoint_path:
            raise RuntimeError("SAM3_CHECKPOINT_PATH is not set")
        from robots.libero.sam3_server import Sam3Engine
        t = time.perf_counter()
        self._engine = Sam3Engine.load(self.checkpoint_path)
        return self._engine, time.perf_counter() - t

    def _strategy_for(self, sample: GroundingSample) -> str:
        if self.strategy != "auto":
            return self.strategy
        part = sample.target_part.upper()
        if part in ("CENTER", "INTERIOR_CENTER", "FREE_INTERIOR"):
            return "interior_distance_transform_max"
        if part in ("RIGHT_RIM", "RIGHT_EDGE"):
            return "rightmost_interior"
        if part in ("LEFT_RIM", "LEFT_EDGE"):
            return "leftmost_interior"
        if part in ("NEAR_ENDPOINT", "HANDLE_END"):
            return "major_axis_endpoint"
        return "centroid"

    def _point_for(self, mask: np.ndarray, strategy: str) -> tuple[int, int]:
        rows, cols = np.nonzero(mask)
        if strategy == "centroid":
            return int(np.median(cols)), int(np.median(rows))
        if strategy == "rightmost_interior":
            return _interior_extreme(mask, "right", self.shrink_px)
        if strategy == "leftmost_interior":
            return _interior_extreme(mask, "left", self.shrink_px)
        if strategy == "major_axis_endpoint":
            return _major_axis_endpoint(mask, self.shrink_px)
        if strategy == "interior_distance_transform_max":
            return _distance_transform_point(mask)
        raise ValueError(f"unknown SAM3 geometry strategy {strategy}")

    def select(self, sample: GroundingSample, *, repeat_idx: int, round_idx: int, feedback: list[dict]):
        engine, load_s = self._load_engine()
        query = sample.metadata.get("sam3_query") or sample.target_object or sample.target_query
        t = time.perf_counter()
        resp = engine.segment(Path(sample.rgb_path).read_bytes(), text_prompt=query, point=None, min_score=self.min_score)
        sam3_s = time.perf_counter() - t
        mask = _decode_mask(resp)
        if mask is None or not mask.any():
            return PixelCandidate(u=0, v=0, confidence=0.0, status="RESEGMENT", revised_query=query), {"sam3_load_time": load_s, "sam3_time": sam3_s}, {"sam3_found": False, "sam3_query": query, "sam3_reason": getattr(resp, "reason", None)}
        strategy = self._strategy_for(sample)
        u, v = self._point_for(mask, strategy)
        meta = {"sam3_found": True, "sam3_query": query, "sam3_score": float(getattr(resp, "score", 0.0) or 0.0), "sam3_box": getattr(resp, "box", None), "sam3_mask_pixels": int(mask.sum()), "geometry_strategy": strategy}
        return PixelCandidate(u=u, v=v, confidence=meta["sam3_score"], target_description=query, brief_basis=f"SAM3 geometry {strategy}"), {"sam3_load_time": load_s, "sam3_time": sam3_s}, meta
