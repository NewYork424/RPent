#!/usr/bin/env python3
"""Build a draft grounding dataset manifest from inspected robot logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_jsonl_head(path: Path, n: int = 1) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


def _camera_intrinsics(row: dict[str, Any], camera: str) -> dict[str, Any] | None:
    meta = (((row.get("artifacts") or {}).get("camera_meta")) or {})
    aliases = [camera, f"{camera}_rgb", f"{camera}_0_rgb"]
    for key, value in meta.items():
        if key in aliases or value.get("camera_alias") == camera:
            intr = value.get("color_intrinsics")
            if intr:
                return intr
    return None


def _diagnostic_extrinsics(episode: Path, camera: str) -> dict[str, Any] | None:
    diag_dir = episode / "localization_diagnostic"
    if not diag_dir.exists():
        return None
    for path in sorted(diag_dir.glob(f"back_project_{camera}_*.json")):
        data = json.loads(path.read_text())
        key = next((k for k in data if k.startswith("T_") and k.endswith(f"_{camera}_camera")), None)
        if not key:
            key = next((k for k in data if k.startswith("T_")), None)
        if key:
            return {
                "matrix": data[key],
                "convention": "T_robot_camera",
                "robot_frame": data.get("projection", {}).get("coordinate_frame") or "right_base",
                "camera_frame": camera,
                "source": str(path),
            }
    return None


def _episode_dirs(root: Path) -> list[Path]:
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_dir() and (p / "images").is_dir() and (p / "depths").is_dir()
    )


def build_samples(root: Path, *, camera: str, max_samples: int) -> list[dict[str, Any]]:
    samples = []
    for ep in _episode_dirs(root):
        rows = _load_jsonl_head(ep / "full_log.jsonl", 1)
        first = rows[0] if rows else {}
        task_instruction = (
            (((first.get("state") or {}).get("raw") or {}).get("task_descriptions"))
            or first.get("task_description")
            or first.get("task_name")
            or ep.parent.name
        )
        intr = _camera_intrinsics(first, camera)
        extr = _diagnostic_extrinsics(ep, camera)
        image_dir = ep / "images"
        depth_dir = ep / "depths"
        for image_path in sorted(image_dir.glob(f"{camera}_*.png")):
            step = image_path.stem.rsplit("_", 1)[-1]
            depth_path = depth_dir / f"{camera}_depth_{step}.npy"
            if not depth_path.exists():
                continue
            sample_id = f"{ep.parent.name}_{ep.name}_{camera}_{step}"
            samples.append(
                {
                    "sample_id": sample_id,
                    "task_instruction": str(task_instruction),
                    "target_object": "TODO_FROM_TASK_OR_HARNESS_CALL",
                    "target_part": "TODO_VALID_REGION_PART",
                    "selection_purpose": "staging",
                    "rgb_path": str(image_path),
                    "depth_path": str(depth_path),
                    "camera_intrinsics": intr,
                    "camera_extrinsics": extr,
                    "camera_name": camera,
                    "ground_truth": {
                        "target_object_mask": None,
                        "valid_region_mask": None,
                        "representative_points": [],
                        "invalid_reason_regions": {},
                        "notes": "Fill manually before accuracy metrics; do not use GT masks as model input.",
                    },
                    "metadata": {
                        "episode_dir": str(ep),
                        "step": int(step),
                        "needs_manual_task_parse": True,
                        "workspace_min": [0.1, -0.85, 0.0],
                        "workspace_max": [1.15, 1.25, 0.85],
                    },
                }
            )
            if len(samples) >= max_samples:
                return samples
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_root", type=Path)
    parser.add_argument("--camera", default="d455")
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("grounding_benchmark_outputs/dataset_draft.jsonl"))
    args = parser.parse_args()

    samples = build_samples(args.log_root.resolve(), camera=args.camera, max_samples=args.max_samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"wrote {len(samples)} draft samples to {args.output}")
    print("Manual pass required: fill target_object, target_part, and valid_region_mask before accuracy evaluation.")


if __name__ == "__main__":
    main()

