"""Camera back-projection helpers."""

from __future__ import annotations

import numpy as np

from scripts.grounding_benchmark.common.schemas import CameraExtrinsics, CameraIntrinsics


def pixel_to_camera_xyz(
    u: int,
    v: int,
    depth_m: float,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    x = (float(u) - intrinsics.ppx) / intrinsics.fx * float(depth_m)
    y = (float(v) - intrinsics.ppy) / intrinsics.fy * float(depth_m)
    z = float(depth_m)
    return np.asarray([x, y, z], dtype=np.float64)


def camera_to_robot_xyz(
    point_camera_xyz: np.ndarray,
    extrinsics: CameraExtrinsics | None,
) -> np.ndarray:
    if extrinsics is None:
        return point_camera_xyz.astype(np.float64)
    matrix = np.asarray(extrinsics.matrix, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"extrinsic matrix must be 4x4, got {matrix.shape}")
    point_h = np.ones(4, dtype=np.float64)
    point_h[:3] = point_camera_xyz
    if extrinsics.convention == "T_camera_robot":
        matrix = np.linalg.inv(matrix)
    out = matrix @ point_h
    return out[:3]

