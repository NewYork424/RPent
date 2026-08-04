#!/usr/bin/env python3
"""Validate annotated offline grounding benchmark datasets."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounding_benchmark.common.schemas import (  # noqa: E402
    CalibrationStatus,
    GroundingSample,
    SelectionPurpose,
    TargetPart,
)


MASK_KEYS = ("target_object_mask", "valid_region_mask", "preferred_region_mask")
TARGET_PARTS = {p.value for p in TargetPart}
PURPOSES = {p.value for p in SelectionPurpose}
CALIBRATION_STATUSES = {s.value for s in CalibrationStatus}


@dataclass
class Issue:
    level: str
    sample_id: str
    code: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "sample_id": self.sample_id,
            "code": self.code,
            "detail": self.detail,
        }


@dataclass
class SampleStats:
    sample_id: str
    target_object: str | None = None
    target_part: str | None = None
    selection_purpose: str | None = None
    rgb_size: list[int] | None = None
    depth_shape: list[int] | None = None
    camera_xyz_evaluable: bool = False
    robot_xyz_evaluable: bool = False
    pixel_evaluable: bool = False
    depth_evaluable: bool = False
    mask_pixel_counts: dict[str, int] = field(default_factory=dict)
    mask_value_warnings: dict[str, list[int]] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "target_object": self.target_object,
            "target_part": self.target_part,
            "selection_purpose": self.selection_purpose,
            "rgb_size": self.rgb_size,
            "depth_shape": self.depth_shape,
            "pixel_evaluable": self.pixel_evaluable,
            "depth_evaluable": self.depth_evaluable,
            "camera_xyz_evaluable": self.camera_xyz_evaluable,
            "robot_xyz_evaluable": self.robot_xyz_evaluable,
            "mask_pixel_counts": self.mask_pixel_counts,
            "mask_value_warnings": self.mask_value_warnings,
            "calibration": self.calibration,
        }


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[Issue]]:
    rows: list[dict[str, Any]] = []
    issues: list[Issue] = []
    with path.open() as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                issues.append(Issue("ERROR", f"line:{line_no}", "JSON_PARSE_ERROR", str(exc)))
    return rows, issues


def _resolve(path: str | None, base: Path) -> Path | None:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else (base / p).resolve()


def _load_mask(path: Path) -> tuple[np.ndarray | None, list[int] | None, str | None]:
    try:
        arr = np.asarray(Image.open(path))
    except Exception as exc:
        return None, None, str(exc)
    if arr.ndim == 3:
        arr = arr[..., 0]
    unique = sorted(int(v) for v in np.unique(arr))
    return arr, unique, None


def _add(issues: list[Issue], level: str, sample_id: str, code: str, detail: str) -> None:
    issues.append(Issue(level, sample_id, code, detail))


def _validate_one(row: dict[str, Any], base: Path, seen: set[str], issues: list[Issue]) -> SampleStats:
    sample_id = str(row.get("sample_id") or "<missing_sample_id>")
    stats = SampleStats(sample_id=sample_id)
    if not row.get("sample_id"):
        _add(issues, "ERROR", sample_id, "MISSING_SAMPLE_ID", "sample_id is required")
    elif sample_id in seen:
        _add(issues, "ERROR", sample_id, "DUPLICATE_SAMPLE_ID", "sample_id must be unique")
    seen.add(sample_id)

    try:
        sample = GroundingSample.from_mapping(row).resolve_paths(base)
    except Exception as exc:
        _add(issues, "ERROR", sample_id, "SCHEMA_ERROR", str(exc))
        sample = None

    target_object = str(row.get("target_object") or "").strip()
    stats.target_object = target_object
    stats.target_part = row.get("target_part")
    stats.selection_purpose = row.get("selection_purpose")
    if not target_object or target_object.startswith("TODO"):
        _add(issues, "ERROR", sample_id, "INVALID_TARGET_OBJECT", "target_object must be filled with a real object name")
    if row.get("target_part") not in TARGET_PARTS:
        _add(issues, "ERROR", sample_id, "INVALID_TARGET_PART", f"target_part={row.get('target_part')!r}")
    if row.get("selection_purpose") not in PURPOSES:
        _add(issues, "ERROR", sample_id, "INVALID_SELECTION_PURPOSE", f"selection_purpose={row.get('selection_purpose')!r}")
    if not str(row.get("target_query") or "").strip():
        _add(issues, "ERROR", sample_id, "EMPTY_TARGET_QUERY", "target_query must be non-empty")
    if not str(row.get("task_instruction") or "").strip():
        _add(issues, "ERROR", sample_id, "EMPTY_TASK_INSTRUCTION", "task_instruction must be non-empty")

    rgb_path = _resolve(row.get("rgb_path"), base)
    depth_path = _resolve(row.get("depth_path"), base)
    rgb_size: tuple[int, int] | None = None
    depth_shape: tuple[int, int] | None = None
    if rgb_path is None or not rgb_path.exists():
        _add(issues, "ERROR", sample_id, "RGB_MISSING", f"rgb_path={row.get('rgb_path')!r}")
    else:
        try:
            with Image.open(rgb_path) as image:
                rgb_size = image.size
                stats.rgb_size = [rgb_size[0], rgb_size[1]]
                if rgb_size != (640, 480):
                    _add(issues, "WARNING", sample_id, "UNEXPECTED_RGB_SIZE", f"expected 640x480 D455 RGB, got {rgb_size}")
        except Exception as exc:
            _add(issues, "ERROR", sample_id, "RGB_LOAD_ERROR", str(exc))
    if depth_path is None or not depth_path.exists():
        _add(issues, "ERROR", sample_id, "DEPTH_MISSING", f"depth_path={row.get('depth_path')!r}")
    else:
        try:
            depth = np.load(depth_path)
            depth_shape = tuple(int(v) for v in depth.shape[:2])
            stats.depth_shape = list(depth.shape)
            if rgb_size is not None and depth_shape != (rgb_size[1], rgb_size[0]):
                _add(issues, "ERROR", sample_id, "DEPTH_RGB_SHAPE_MISMATCH", f"rgb={rgb_size}, depth_hw={depth_shape}")
            finite = depth[np.isfinite(depth)]
            if finite.size == 0:
                _add(issues, "ERROR", sample_id, "DEPTH_ALL_INVALID", "depth has no finite values")
            elif float(np.nanpercentile(finite, 95)) > 10.0:
                _add(issues, "WARNING", sample_id, "DEPTH_UNIT_SUSPECT", "depth p95 > 10; expected meters")
        except Exception as exc:
            _add(issues, "ERROR", sample_id, "DEPTH_LOAD_ERROR", str(exc))

    masks: dict[str, np.ndarray] = {}
    gt = row.get("ground_truth") or {}
    for key in MASK_KEYS:
        mask_path = _resolve(gt.get(key), base)
        if mask_path is None or not mask_path.exists():
            _add(issues, "ERROR", sample_id, f"{key.upper()}_MISSING", f"{key} path missing")
            continue
        arr, unique, err = _load_mask(mask_path)
        if err or arr is None or unique is None:
            _add(issues, "ERROR", sample_id, f"{key.upper()}_LOAD_ERROR", err or "unknown mask load error")
            continue
        if rgb_size is not None and arr.shape[:2] != (rgb_size[1], rgb_size[0]):
            _add(issues, "ERROR", sample_id, f"{key.upper()}_SHAPE_MISMATCH", f"rgb={rgb_size}, mask_hw={arr.shape[:2]}")
        non_binary = [v for v in unique if v not in (0, 255)]
        if non_binary:
            stats.mask_value_warnings[key] = non_binary[:16]
            _add(issues, "WARNING", sample_id, f"{key.upper()}_NON_BINARY_VALUES", f"values={non_binary[:16]}; validator binarizes with >0")
        mask = arr > 0
        if not mask.any():
            _add(issues, "ERROR", sample_id, f"{key.upper()}_ALL_BLACK", f"{key} has no foreground pixels")
        masks[key] = mask
        stats.mask_pixel_counts[key] = int(mask.sum())

    if "preferred_region_mask" in masks and "valid_region_mask" in masks:
        outside = masks["preferred_region_mask"] & ~masks["valid_region_mask"]
        if outside.any():
            _add(issues, "ERROR", sample_id, "PREFERRED_NOT_SUBSET_VALID", f"outside_pixels={int(outside.sum())}")
    if "valid_region_mask" in masks and "target_object_mask" in masks:
        outside = masks["valid_region_mask"] & ~masks["target_object_mask"]
        if outside.any():
            _add(issues, "ERROR", sample_id, "VALID_NOT_SUBSET_OBJECT", f"outside_pixels={int(outside.sum())}")

    calib = row.get("calibration") or {}
    intr = row.get("camera_intrinsics")
    extr = row.get("camera_extrinsics")
    intr_status = str(calib.get("intrinsics_status") or CalibrationStatus.MISSING.value)
    extr_status = str(calib.get("extrinsics_status") or CalibrationStatus.MISSING.value)
    stats.calibration = dict(calib)
    if intr_status not in CALIBRATION_STATUSES:
        _add(issues, "ERROR", sample_id, "INVALID_INTRINSICS_STATUS", intr_status)
    if extr_status not in CALIBRATION_STATUSES:
        _add(issues, "ERROR", sample_id, "INVALID_EXTRINSICS_STATUS", extr_status)
    if bool(intr) != (intr_status != CalibrationStatus.MISSING.value):
        _add(issues, "ERROR", sample_id, "INTRINSICS_STATUS_MISMATCH", f"intrinsics_present={bool(intr)}, status={intr_status}")
    if bool(extr) != (extr_status != CalibrationStatus.MISSING.value):
        _add(issues, "ERROR", sample_id, "EXTRINSICS_STATUS_MISMATCH", f"extrinsics_present={bool(extr)}, status={extr_status}")
    if extr and not calib.get("calibration_id"):
        _add(issues, "WARNING", sample_id, "CALIBRATION_ID_EMPTY", "extrinsics exist but calibration_id is empty")
    if not extr and calib.get("calibration_id"):
        _add(issues, "WARNING", sample_id, "CALIBRATION_ID_WITH_MISSING_EXTRINSICS", "calibration_id is set while extrinsics are missing")
    if calib.get("rgb_depth_aligned") not in (True, False):
        _add(issues, "WARNING", sample_id, "RGB_DEPTH_ALIGNMENT_UNCLEAR", "rgb_depth_aligned should be true or false")
    if extr:
        matrix = extr.get("matrix") or extr.get("T_robot_camera") or extr.get("T_right_base_d455_camera")
        if np.asarray(matrix).shape != (4, 4):
            _add(issues, "ERROR", sample_id, "EXTRINSICS_MATRIX_SHAPE", f"shape={np.asarray(matrix).shape}")
        convention = str(extr.get("convention") or "T_robot_camera")
        if convention not in ("T_robot_camera", "T_camera_robot"):
            _add(issues, "ERROR", sample_id, "EXTRINSICS_CONVENTION_UNKNOWN", convention)

    stats.pixel_evaluable = all(k in masks and masks[k].any() for k in MASK_KEYS)
    stats.depth_evaluable = stats.pixel_evaluable and depth_shape is not None
    stats.camera_xyz_evaluable = stats.depth_evaluable and bool(intr) and intr_status != CalibrationStatus.MISSING.value
    stats.robot_xyz_evaluable = stats.camera_xyz_evaluable and bool(extr) and extr_status != CalibrationStatus.MISSING.value
    if not stats.robot_xyz_evaluable and extr_status == CalibrationStatus.MISSING.value:
        stats.calibration["robot_xyz_evaluable"] = False
    if stats.camera_xyz_evaluable and not stats.robot_xyz_evaluable:
        stats.calibration["camera_xyz_evaluable"] = True
    return stats


def _summarize(rows: list[SampleStats], issues: list[Issue]) -> dict[str, Any]:
    level_counts = Counter(i.level for i in issues)
    code_counts = Counter(i.code for i in issues)
    target_parts = Counter(r.target_part for r in rows if r.target_part)
    target_objects = Counter(r.target_object for r in rows if r.target_object)
    return {
        "total_samples": len(rows),
        "error_count": level_counts.get("ERROR", 0),
        "warning_count": level_counts.get("WARNING", 0),
        "issue_counts": dict(sorted(code_counts.items())),
        "pixel_evaluable": sum(r.pixel_evaluable for r in rows),
        "depth_evaluable": sum(r.depth_evaluable for r in rows),
        "camera_xyz_evaluable": sum(r.camera_xyz_evaluable for r in rows),
        "robot_xyz_evaluable": sum(r.robot_xyz_evaluable for r in rows),
        "missing_extrinsics": sum(not r.robot_xyz_evaluable for r in rows),
        "target_part_counts": dict(sorted(target_parts.items())),
        "target_object_counts": dict(sorted(target_objects.items())),
        "depth_problem_samples": sum(
            1
            for i in issues
            if i.code
            in {
                "DEPTH_MISSING",
                "DEPTH_LOAD_ERROR",
                "DEPTH_RGB_SHAPE_MISMATCH",
                "DEPTH_ALL_INVALID",
                "DEPTH_UNIT_SUSPECT",
            }
        ),
    }


def _write_markdown(path: Path, dataset: Path, summary: dict[str, Any], issues: list[Issue], rows: list[SampleStats]) -> None:
    lines = [
        "# Dataset Validation",
        "",
        f"- Dataset: `{dataset}`",
        f"- Total samples: {summary['total_samples']}",
        f"- ERROR: {summary['error_count']}",
        f"- WARNING: {summary['warning_count']}",
        f"- Pixel evaluable: {summary['pixel_evaluable']}",
        f"- Depth evaluable: {summary['depth_evaluable']}",
        f"- Camera XYZ evaluable: {summary['camera_xyz_evaluable']}",
        f"- Robot XYZ evaluable: {summary['robot_xyz_evaluable']}",
        "",
        "## Target Part Counts",
        "",
    ]
    for key, value in summary["target_part_counts"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Target Object Counts", ""])
    for key, value in summary["target_object_counts"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Issue Counts", ""])
    for key, value in summary["issue_counts"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Issues", ""])
    if not issues:
        lines.append("No issues.")
    else:
        for issue in issues:
            lines.append(f"- **{issue.level}** `{issue.sample_id}` `{issue.code}`: {issue.detail}")
    lines.extend(["", "## Sample Evaluability", ""])
    for row in rows:
        lines.append(
            f"- `{row.sample_id}`: pixel={row.pixel_evaluable}, depth={row.depth_evaluable}, "
            f"camera_xyz={row.camera_xyz_evaluable}, robot_xyz={row.robot_xyz_evaluable}"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    base = dataset.parent
    output_json = args.output_json or base / "dataset_validation.json"
    output_md = args.output_md or base / "dataset_validation.md"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    issues: list[Issue] = []
    if not dataset.exists():
        issues.append(Issue("ERROR", "<dataset>", "DATASET_MISSING", str(dataset)))
        rows: list[dict[str, Any]] = []
    else:
        rows, parse_issues = _read_jsonl(dataset)
        issues.extend(parse_issues)
    seen: set[str] = set()
    stats = [_validate_one(row, base, seen, issues) for row in rows]
    summary = _summarize(stats, issues)
    payload = {
        "dataset": str(dataset),
        "summary": summary,
        "issues": [i.to_dict() for i in issues],
        "samples": [s.to_dict() for s in stats],
    }
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    _write_markdown(output_md, dataset, summary, issues, stats)
    print(f"wrote {output_json}")
    print(f"wrote {output_md}")
    print(f"ERROR={summary['error_count']} WARNING={summary['warning_count']}")
    raise SystemExit(1 if summary["error_count"] else 0)


if __name__ == "__main__":
    main()
