#!/usr/bin/env python3
"""Check calibration direction against historical diagnostic backprojection points."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounding_benchmark.common.backprojection import camera_to_robot_xyz, pixel_to_camera_xyz  # noqa: E402
from scripts.grounding_benchmark.common.depth import load_depth  # noqa: E402
from scripts.grounding_benchmark.common.schemas import GroundingSample  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _diag_path(sample: GroundingSample) -> Path | None:
    source = sample.calibration.extrinsics_source or (sample.camera_extrinsics.source if sample.camera_extrinsics else None)
    if not source:
        return None
    return Path(source)


def _check_sample(row: dict[str, Any], base: Path) -> dict[str, Any]:
    sample = GroundingSample.from_mapping(row).resolve_paths(base)
    out: dict[str, Any] = {
        "sample_id": sample.sample_id,
        "extrinsics_status": sample.calibration.extrinsics_status,
        "extrinsics_source": sample.calibration.extrinsics_source,
        "calibration_id": sample.calibration.calibration_id,
        "matrix_convention": sample.camera_extrinsics.convention if sample.camera_extrinsics else None,
        "matrix_shape": list(np.asarray(sample.camera_extrinsics.matrix).shape) if sample.camera_extrinsics else None,
        "ok": False,
    }
    if sample.camera_intrinsics is None:
        out["reason"] = "missing intrinsics"
        return out
    if sample.camera_extrinsics is None:
        out["reason"] = "missing extrinsics"
        return out
    diag = _diag_path(sample)
    if diag is None or not diag.exists():
        out["reason"] = f"diagnostic missing: {diag}"
        return out
    data = json.loads(diag.read_text())
    projection = data.get("projection") or {}
    pixel = projection.get("pixel")
    if not pixel or len(pixel) != 2:
        out["reason"] = "diagnostic projection pixel missing"
        return out
    u, v = int(pixel[0]), int(pixel[1])
    try:
        depth = load_depth(sample.depth_path)
        depth_m = float(depth[v, u])
        if not np.isfinite(depth_m) or depth_m <= 0:
            depth_m = float(projection.get("depth_m"))
    except Exception:
        depth_m = float(projection.get("depth_m"))
    cam = pixel_to_camera_xyz(u, v, depth_m, sample.camera_intrinsics)
    robot = camera_to_robot_xyz(cam, sample.camera_extrinsics)
    hist_cam = np.asarray(projection.get("point_camera_xyz") or [], dtype=float)
    hist_robot = np.asarray(projection.get("point_xyz") or [], dtype=float)
    out.update(
        {
            "ok": True,
            "diagnostic_path": str(diag),
            "pixel": [u, v],
            "depth_m": depth_m,
            "computed_camera_xyz": cam.round(6).tolist(),
            "computed_robot_xyz": robot.round(6).tolist(),
            "historical_camera_xyz": hist_cam.round(6).tolist() if hist_cam.shape == (3,) else None,
            "historical_robot_xyz": hist_robot.round(6).tolist() if hist_robot.shape == (3,) else None,
            "camera_error_m": float(np.linalg.norm(cam - hist_cam)) if hist_cam.shape == (3,) else None,
            "robot_error_m": float(np.linalg.norm(robot - hist_robot)) if hist_robot.shape == (3,) else None,
        }
    )
    return out


def _write_md(path: Path, checks: list[dict[str, Any]]) -> None:
    lines = [
        "# Calibration Check",
        "",
        "Current implementation treats extrinsics convention as `T_robot_camera` unless a sample explicitly says `T_camera_robot`, in which case the matrix is inverted before robot-frame projection.",
        "",
        "| Sample | Convention | Pixel | Depth m | Camera err m | Robot err m | Status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in checks:
        status = "PASS" if row.get("ok") and (row.get("robot_error_m") is None or row.get("robot_error_m") < 1e-3) else row.get("reason", "CHECK")
        lines.append(
            f"| `{row['sample_id']}` | `{row.get('matrix_convention')}` | {row.get('pixel')} | {row.get('depth_m')} | "
            f"{row.get('camera_error_m')} | {row.get('robot_error_m')} | {status} |"
        )
    lines.extend(["", "## Details", ""])
    for row in checks:
        lines.append(f"```json\n{json.dumps(row, indent=2, ensure_ascii=False)}\n```")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--output-md", type=Path, default=Path("grounding_benchmark_outputs/annotated_v1/calibration_check.md"))
    parser.add_argument("--output-json", type=Path, default=Path("grounding_benchmark_outputs/annotated_v1/calibration_check.json"))
    args = parser.parse_args()

    rows = _read_jsonl(args.dataset)
    checks = []
    for row in rows:
        if len(checks) >= args.limit:
            break
        if row.get("camera_intrinsics") and row.get("camera_extrinsics"):
            checks.append(_check_sample(row, args.dataset.parent))
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps({"checks": checks}, indent=2, ensure_ascii=False))
    _write_md(args.output_md, checks)
    print(f"wrote {args.output_md}")
    print(f"wrote {args.output_json}")


if __name__ == "__main__":
    main()
