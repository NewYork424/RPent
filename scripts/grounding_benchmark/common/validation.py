"""Unified pixel validation and back-projection."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from scripts.grounding_benchmark.common.backprojection import (
    camera_to_robot_xyz,
    pixel_to_camera_xyz,
)
from scripts.grounding_benchmark.common.depth import load_depth, robust_depth_at
from scripts.grounding_benchmark.common.schemas import (
    GroundingSample,
    PixelCandidate,
    ValidationResult,
)


DEFAULT_WORKSPACE_MIN = [-10.0, -10.0, -10.0]
DEFAULT_WORKSPACE_MAX = [10.0, 10.0, 10.0]


def load_mask(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    mask = imageio.imread(p)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask > 0


def _mask_hit(mask: np.ndarray | None, u: int, v: int) -> bool | None:
    if mask is None:
        return None
    if v < 0 or u < 0 or v >= mask.shape[0] or u >= mask.shape[1]:
        return False
    return bool(mask[v, u])


def validate_and_backproject(
    sample: GroundingSample,
    candidate: PixelCandidate,
    *,
    depth_radius: int = 4,
    depth_min_m: float = 0.05,
    depth_max_m: float = 3.0,
    depth_discontinuity_std_m: float = 0.08,
    workspace_min: list[float] | None = None,
    workspace_max: list[float] | None = None,
) -> ValidationResult:
    depth = load_depth(sample.depth_path)
    height, width = depth.shape[:2]
    u, v = int(candidate.u), int(candidate.v)
    raw_pixel = [u, v]
    if u < 0 or v < 0 or u >= width or v >= height:
        return ValidationResult(
            False,
            "OUT_OF_IMAGE",
            f"pixel {raw_pixel} outside depth shape {(height, width)}",
            raw_pixel,
            None,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            {},
        )
    valid_mask = load_mask(sample.ground_truth.valid_region_mask)
    object_mask = load_mask(sample.ground_truth.target_object_mask)
    depth_window = robust_depth_at(
        depth,
        u=u,
        v=v,
        radius=depth_radius,
        min_depth_m=depth_min_m,
        max_depth_m=depth_max_m,
        target_mask=valid_mask,
    )
    if depth_window.final_depth is None:
        return ValidationResult(
            False,
            "INVALID_DEPTH",
            "no valid depth in neighborhood",
            raw_pixel,
            depth_window.raw_center_depth,
            depth_window.repaired,
            depth_window.repaired_pixel,
            None,
            None,
            None,
            _mask_hit(valid_mask, u, v),
            _mask_hit(object_mask, u, v),
            depth_window.to_dict(),
        )
    if depth_window.std_m is not None and depth_window.std_m > depth_discontinuity_std_m:
        return ValidationResult(
            False,
            "DEPTH_DISCONTINUITY",
            f"depth std {depth_window.std_m:.4f}m exceeds {depth_discontinuity_std_m:.4f}m",
            raw_pixel,
            depth_window.raw_center_depth,
            depth_window.repaired,
            depth_window.repaired_pixel,
            depth_window.final_depth,
            None,
            None,
            _mask_hit(valid_mask, u, v),
            _mask_hit(object_mask, u, v),
            depth_window.to_dict(),
        )
    if sample.camera_intrinsics is None:
        return ValidationResult(
            False,
            "MISSING_INTRINSICS",
            "sample has no camera intrinsics",
            raw_pixel,
            depth_window.raw_center_depth,
            depth_window.repaired,
            depth_window.repaired_pixel,
            depth_window.final_depth,
            None,
            None,
            _mask_hit(valid_mask, u, v),
            _mask_hit(object_mask, u, v),
            depth_window.to_dict(),
        )
    point_camera = pixel_to_camera_xyz(u, v, depth_window.final_depth, sample.camera_intrinsics)
    point_robot = camera_to_robot_xyz(point_camera, sample.camera_extrinsics)
    lo = np.asarray(workspace_min or sample.metadata.get("workspace_min") or DEFAULT_WORKSPACE_MIN)
    hi = np.asarray(workspace_max or sample.metadata.get("workspace_max") or DEFAULT_WORKSPACE_MAX)
    if np.any(point_robot < lo) or np.any(point_robot > hi):
        return ValidationResult(
            False,
            "OUT_OF_WORKSPACE",
            f"robot xyz {point_robot.tolist()} outside [{lo.tolist()}, {hi.tolist()}]",
            raw_pixel,
            depth_window.raw_center_depth,
            depth_window.repaired,
            depth_window.repaired_pixel,
            depth_window.final_depth,
            point_camera.round(6).tolist(),
            point_robot.round(6).tolist(),
            _mask_hit(valid_mask, u, v),
            _mask_hit(object_mask, u, v),
            depth_window.to_dict(),
        )
    valid_hit = _mask_hit(valid_mask, u, v)
    object_hit = _mask_hit(object_mask, u, v)
    if valid_hit is False:
        return ValidationResult(
            False,
            "WRONG_OBJECT_PART",
            "pixel is outside valid region mask",
            raw_pixel,
            depth_window.raw_center_depth,
            depth_window.repaired,
            depth_window.repaired_pixel,
            depth_window.final_depth,
            point_camera.round(6).tolist(),
            point_robot.round(6).tolist(),
            valid_hit,
            object_hit,
            depth_window.to_dict(),
        )
    if valid_hit is None and object_hit is False:
        return ValidationResult(
            False,
            "WRONG_OBJECT",
            "pixel is outside target object mask",
            raw_pixel,
            depth_window.raw_center_depth,
            depth_window.repaired,
            depth_window.repaired_pixel,
            depth_window.final_depth,
            point_camera.round(6).tolist(),
            point_robot.round(6).tolist(),
            valid_hit,
            object_hit,
            depth_window.to_dict(),
        )
    return ValidationResult(
        True,
        None,
        None,
        raw_pixel,
        depth_window.raw_center_depth,
        depth_window.repaired,
        depth_window.repaired_pixel,
        depth_window.final_depth,
        point_camera.round(6).tolist(),
        point_robot.round(6).tolist(),
        valid_hit,
        object_hit,
        depth_window.to_dict(),
    )

