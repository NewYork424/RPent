"""Unified pixel validation and back-projection."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from scripts.grounding_benchmark.common.backprojection import (
    camera_to_robot_xyz,
    pixel_to_camera_xyz,
)
from scripts.grounding_benchmark.common.depth import load_depth, robust_depth_at
from scripts.grounding_benchmark.common.schemas import (
    CalibrationStatus,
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


def _first_available_mask(*masks: np.ndarray | None) -> np.ndarray | None:
    for mask in masks:
        if mask is not None:
            return mask
    return None


def _repair_mask_and_name(
    object_mask: np.ndarray | None,
    valid_mask: np.ndarray | None,
    preferred_mask: np.ndarray | None,
) -> tuple[np.ndarray | None, str | None]:
    if valid_mask is not None:
        return valid_mask, "valid_region_mask"
    if object_mask is not None:
        return object_mask, "object_mask"
    if preferred_mask is not None:
        return preferred_mask, "preferred_region_mask"
    return None, None


def _distance_to_mask(mask: np.ndarray | None, u: int, v: int, max_radius: int = 80) -> float | None:
    if mask is None:
        return None
    h, w = mask.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return None
    if mask[v, u]:
        return 0.0
    visited = np.zeros((h, w), dtype=bool)
    q = deque([(v, u)])
    visited[v, u] = True
    while q:
        r, c = q.popleft()
        d = ((r - v) ** 2 + (c - u) ** 2) ** 0.5
        if d > max_radius:
            continue
        if mask[r, c]:
            return float(d)
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc]:
                visited[nr, nc] = True
                q.append((nr, nc))
    return None


def _base_result(
    *,
    ok: bool,
    code: str | None,
    detail: str | None,
    raw_pixel: list[int],
    in_image: bool,
    object_hit: bool | None,
    valid_hit: bool | None,
    preferred_hit: bool | None,
    raw_depth_valid: bool,
    raw_depth_m: float | None,
    depth_repaired: bool,
    repair_radius: int,
    repaired_pixel: list[int] | None,
    repaired_object_hit: bool | None,
    repaired_valid_hit: bool | None,
    repaired_preferred_hit: bool | None,
    final_depth_m: float | None,
    camera_xyz: list[float] | None,
    robot_xyz: list[float] | None,
    camera_xyz_success: bool,
    robot_xyz_success: bool,
    workspace_valid: bool | None,
    depth_window: dict,
    dist_valid: float | None,
    dist_pref: float | None,
) -> ValidationResult:
    return ValidationResult(
        ok=ok,
        failure_code=code,
        failure_detail=detail,
        raw_pixel=raw_pixel,
        in_image=in_image,
        object_hit=object_hit,
        valid_region_hit=valid_hit,
        preferred_region_hit=preferred_hit,
        raw_depth_valid=raw_depth_valid,
        raw_depth_m=raw_depth_m,
        depth_repaired=depth_repaired,
        repair_radius=repair_radius,
        repaired_pixel=repaired_pixel,
        repaired_object_hit=repaired_object_hit,
        repaired_valid_region_hit=repaired_valid_hit,
        repaired_preferred_region_hit=repaired_preferred_hit,
        final_depth_m=final_depth_m,
        camera_xyz=camera_xyz,
        robot_xyz=robot_xyz,
        camera_xyz_success=camera_xyz_success,
        robot_xyz_success=robot_xyz_success,
        workspace_valid=workspace_valid,
        depth_window=depth_window,
        distance_to_valid_region_px=dist_valid,
        distance_to_preferred_region_px=dist_pref,
    )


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
    object_mask = load_mask(sample.ground_truth.target_object_mask)
    valid_mask = load_mask(sample.ground_truth.valid_region_mask)
    preferred_mask = load_mask(sample.ground_truth.preferred_region_mask)
    in_image = 0 <= u < width and 0 <= v < height
    object_hit = _mask_hit(object_mask, u, v)
    valid_hit = _mask_hit(valid_mask, u, v)
    preferred_hit = _mask_hit(preferred_mask, u, v)
    dist_valid = _distance_to_mask(valid_mask, u, v)
    dist_pref = _distance_to_mask(preferred_mask, u, v)
    repair_mask, repair_constraint = _repair_mask_and_name(object_mask, valid_mask, preferred_mask)
    if not in_image:
        return _base_result(
            ok=False, code="OUT_OF_IMAGE", detail=f"pixel {raw_pixel} outside depth shape {(height, width)}",
            raw_pixel=raw_pixel, in_image=False, object_hit=object_hit, valid_hit=valid_hit, preferred_hit=preferred_hit,
            raw_depth_valid=False, raw_depth_m=None, depth_repaired=False, repair_radius=depth_radius,
            repaired_pixel=None, repaired_object_hit=None, repaired_valid_hit=None, repaired_preferred_hit=None,
            final_depth_m=None, camera_xyz=None, robot_xyz=None, camera_xyz_success=False, robot_xyz_success=False,
            workspace_valid=None, depth_window={}, dist_valid=dist_valid, dist_pref=dist_pref)

    depth_window = robust_depth_at(
        depth,
        u=u,
        v=v,
        radius=depth_radius,
        min_depth_m=depth_min_m,
        max_depth_m=depth_max_m,
        target_mask=repair_mask,
    )
    raw_depth_m = depth_window.raw_center_depth
    raw_depth_valid = raw_depth_m is not None and raw_depth_m > 0 and depth_min_m <= raw_depth_m <= depth_max_m
    repaired_pixel = depth_window.repaired_pixel
    if repaired_pixel:
        ru, rv = repaired_pixel
        repaired_object_hit = _mask_hit(object_mask, ru, rv)
        repaired_valid_hit = _mask_hit(valid_mask, ru, rv)
        repaired_preferred_hit = _mask_hit(preferred_mask, ru, rv)
    else:
        repaired_object_hit = repaired_valid_hit = repaired_preferred_hit = None
    repair_distance_px = None
    if repaired_pixel:
        repair_distance_px = float(((repaired_pixel[0] - u) ** 2 + (repaired_pixel[1] - v) ** 2) ** 0.5)
    depth_window_dict = depth_window.to_dict()
    depth_window_dict.update(
        {
            "repaired_depth_m": depth_window.final_depth if depth_window.repaired else None,
            "repair_distance_px": repair_distance_px,
            "repair_constraint": repair_constraint,
            "repair_failure_code": None,
        }
    )

    common = dict(
        raw_pixel=raw_pixel, in_image=True, object_hit=object_hit, valid_hit=valid_hit,
        preferred_hit=preferred_hit, raw_depth_valid=raw_depth_valid, raw_depth_m=raw_depth_m,
        depth_repaired=depth_window.repaired, repair_radius=depth_radius, repaired_pixel=repaired_pixel,
        repaired_object_hit=repaired_object_hit, repaired_valid_hit=repaired_valid_hit,
        repaired_preferred_hit=repaired_preferred_hit, depth_window=depth_window_dict,
        dist_valid=dist_valid, dist_pref=dist_pref,
    )
    if depth_window.final_depth is None:
        common["depth_window"]["repair_failure_code"] = "NO_VALID_DEPTH_IN_REPAIR_WINDOW"
        return _base_result(ok=False, code="INVALID_DEPTH", detail="no valid depth in neighborhood",
            final_depth_m=None, camera_xyz=None, robot_xyz=None, camera_xyz_success=False,
            robot_xyz_success=False, workspace_valid=None, **common)
    if depth_window.repaired and object_mask is not None and repaired_object_hit is False:
        common["depth_window"]["repair_failure_code"] = "REPAIR_LEFT_OBJECT_MASK"
        return _base_result(ok=False, code="INVALID_DEPTH", detail="depth repair would leave target object mask",
            final_depth_m=depth_window.final_depth, camera_xyz=None, robot_xyz=None,
            camera_xyz_success=False, robot_xyz_success=False, workspace_valid=None, **common)
    if depth_window.repaired and valid_mask is not None and repaired_valid_hit is False:
        common["depth_window"]["repair_failure_code"] = "REPAIR_LEFT_VALID_REGION_MASK"
        return _base_result(ok=False, code="INVALID_DEPTH", detail="depth repair would leave valid region mask",
            final_depth_m=depth_window.final_depth, camera_xyz=None, robot_xyz=None,
            camera_xyz_success=False, robot_xyz_success=False, workspace_valid=None, **common)
    if depth_window.std_m is not None and depth_window.std_m > depth_discontinuity_std_m:
        return _base_result(ok=False, code="DEPTH_DISCONTINUITY",
            detail=f"depth std {depth_window.std_m:.4f}m exceeds {depth_discontinuity_std_m:.4f}m",
            final_depth_m=depth_window.final_depth, camera_xyz=None, robot_xyz=None,
            camera_xyz_success=False, robot_xyz_success=False, workspace_valid=None, **common)
    if object_hit is False:
        return _base_result(ok=False, code="WRONG_OBJECT", detail="pixel is outside target object mask",
            final_depth_m=depth_window.final_depth, camera_xyz=None, robot_xyz=None,
            camera_xyz_success=False, robot_xyz_success=False, workspace_valid=None, **common)
    if valid_hit is False:
        return _base_result(ok=False, code="WRONG_PART", detail="pixel is outside valid region mask",
            final_depth_m=depth_window.final_depth, camera_xyz=None, robot_xyz=None,
            camera_xyz_success=False, robot_xyz_success=False, workspace_valid=None, **common)
    if sample.camera_intrinsics is None or sample.calibration.intrinsics_status == CalibrationStatus.MISSING.value:
        return _base_result(ok=False, code="MISSING_INTRINSICS", detail="sample has no reliable camera intrinsics",
            final_depth_m=depth_window.final_depth, camera_xyz=None, robot_xyz=None,
            camera_xyz_success=False, robot_xyz_success=False, workspace_valid=None, **common)

    point_camera = pixel_to_camera_xyz(u, v, depth_window.final_depth, sample.camera_intrinsics)
    camera_xyz = point_camera.round(6).tolist()
    robot_xyz = None
    robot_success = False
    workspace_valid = None
    if sample.camera_extrinsics is not None and sample.calibration.extrinsics_status != CalibrationStatus.MISSING.value:
        point_robot = camera_to_robot_xyz(point_camera, sample.camera_extrinsics)
        robot_xyz = point_robot.round(6).tolist()
        lo = np.asarray(workspace_min or sample.metadata.get("workspace_min") or DEFAULT_WORKSPACE_MIN)
        hi = np.asarray(workspace_max or sample.metadata.get("workspace_max") or DEFAULT_WORKSPACE_MAX)
        workspace_valid = bool(not (np.any(point_robot < lo) or np.any(point_robot > hi)))
        robot_success = workspace_valid
        if not workspace_valid:
            return _base_result(ok=False, code="OUT_OF_WORKSPACE",
                detail=f"robot xyz {point_robot.tolist()} outside [{lo.tolist()}, {hi.tolist()}]",
                final_depth_m=depth_window.final_depth, camera_xyz=camera_xyz, robot_xyz=robot_xyz,
                camera_xyz_success=True, robot_xyz_success=False, workspace_valid=False, **common)

    return _base_result(ok=True, code=None, detail=None,
        final_depth_m=depth_window.final_depth, camera_xyz=camera_xyz, robot_xyz=robot_xyz,
        camera_xyz_success=True, robot_xyz_success=robot_success, workspace_valid=workspace_valid, **common)
