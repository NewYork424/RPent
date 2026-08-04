"""Depth loading and robust neighborhood extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class DepthWindow:
    raw_center_depth: float | None
    final_depth: float | None
    repaired_pixel: list[int] | None
    repaired: bool
    valid_pixels: int
    total_pixels: int
    min_m: float | None
    max_m: float | None
    median_m: float | None
    mean_m: float | None
    std_m: float | None

    def to_dict(self) -> dict:
        return {
            "raw_center_depth": self.raw_center_depth,
            "final_depth": self.final_depth,
            "repaired_pixel": self.repaired_pixel,
            "repaired": self.repaired,
            "valid_pixels": self.valid_pixels,
            "total_pixels": self.total_pixels,
            "min_m": self.min_m,
            "max_m": self.max_m,
            "median_m": self.median_m,
            "mean_m": self.mean_m,
            "std_m": self.std_m,
        }


def load_depth(path: str | Path) -> np.ndarray:
    return np.load(Path(path))


def _finite_depth_mask(values: np.ndarray, min_depth_m: float, max_depth_m: float) -> np.ndarray:
    return np.isfinite(values) & (values > 0.0) & (values >= min_depth_m) & (values <= max_depth_m)


def robust_depth_at(
    depth: np.ndarray,
    *,
    u: int,
    v: int,
    radius: int = 4,
    min_depth_m: float = 0.05,
    max_depth_m: float = 3.0,
    target_mask: np.ndarray | None = None,
) -> DepthWindow:
    height, width = depth.shape[:2]
    raw = None
    if 0 <= v < height and 0 <= u < width:
        value = float(depth[v, u])
        raw = value if np.isfinite(value) else None
    r0 = max(0, v - radius)
    r1 = min(height, v + radius + 1)
    c0 = max(0, u - radius)
    c1 = min(width, u + radius + 1)
    window = depth[r0:r1, c0:c1]
    valid = _finite_depth_mask(window, min_depth_m, max_depth_m)
    if target_mask is not None and target_mask.shape[:2] == depth.shape[:2]:
        valid &= target_mask[r0:r1, c0:c1].astype(bool)
    values = window[valid]
    total = int(window.size)
    if values.size == 0:
        return DepthWindow(raw, None, None, False, 0, total, None, None, None, None, None)

    median = float(np.median(values))
    center_valid = raw is not None and min_depth_m <= raw <= max_depth_m and raw > 0.0
    final_depth = float(raw) if center_valid else median
    repaired = not center_valid
    repaired_pixel = None
    if repaired:
        rr, cc = np.nonzero(valid)
        distances = (rr + r0 - v) ** 2 + (cc + c0 - u) ** 2
        idx = int(np.argmin(distances))
        repaired_pixel = [int(cc[idx] + c0), int(rr[idx] + r0)]
    return DepthWindow(
        raw_center_depth=raw,
        final_depth=final_depth,
        repaired_pixel=repaired_pixel,
        repaired=repaired,
        valid_pixels=int(values.size),
        total_pixels=total,
        min_m=float(np.min(values)),
        max_m=float(np.max(values)),
        median_m=median,
        mean_m=float(np.mean(values)),
        std_m=float(np.std(values)),
    )

