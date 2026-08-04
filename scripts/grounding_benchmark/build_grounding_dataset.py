#!/usr/bin/env python3
"""Build a curated grounding dataset draft from real robot logs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounding_benchmark.common.schemas import SelectionPurpose, TargetPart


TARGET_PARTS = [p.value for p in TargetPart]
PURPOSES = [p.value for p in SelectionPurpose]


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


def _camera_intrinsics(row: dict[str, Any], camera: str) -> tuple[dict[str, Any] | None, str | None, bool | None]:
    meta = (((row.get("artifacts") or {}).get("camera_meta")) or {})
    aliases = [camera, f"{camera}_rgb", f"{camera}_0_rgb"]
    for key, value in meta.items():
        if key in aliases or value.get("camera_alias") == camera:
            intr = value.get("color_intrinsics")
            if intr:
                return intr, f"artifacts.camera_meta.{key}.color_intrinsics", bool(value.get("rgb_is_uncropped_unresized_env_output", True))
    return None, None, None


def _diagnostic_extrinsics(episode: Path, camera: str) -> tuple[dict[str, Any] | None, str | None, str | None]:
    diag_dir = episode / "localization_diagnostic"
    if not diag_dir.exists():
        return None, None, None
    for path in sorted(diag_dir.glob(f"back_project_{camera}_*.json")):
        data = json.loads(path.read_text())
        key = next((k for k in data if k.startswith("T_") and f"_{camera}_" in k), None)
        if not key:
            key = next((k for k in data if k.startswith("T_")), None)
        if key:
            calib_path = data.get("calibration_path")
            calibration_id = calib_path or f"{episode.parent.name}:{key}"
            return {
                "matrix": data[key],
                "convention": "T_robot_camera",
                "robot_frame": data.get("projection", {}).get("coordinate_frame") or "right_base",
                "camera_frame": camera,
                "source": str(path),
            }, str(path), calibration_id
    return None, None, None


def _episode_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_dir() and (p / "images").is_dir() and (p / "depths").is_dir())


def _task_text(first: dict[str, Any], episode: Path) -> str:
    raw = ((first.get("state") or {}).get("raw") or {})
    desc = raw.get("task_descriptions") or first.get("task_description") or first.get("task_name")
    if isinstance(desc, list):
        desc = desc[0] if desc else ""
    return str(desc or episode.parent.name)


def _split_for_episode(ep: Path, idx: int, dev_fraction: float) -> str:
    # Episode-level split; no frame-level randomization.
    return "dev" if (idx % 10) < int(dev_fraction * 10) else "test"


def _default_query(target_object: str, target_part: str, purpose: str) -> str:
    obj = target_object if target_object and not target_object.startswith("TODO") else "the target object"
    return f"Select a stable point on the {target_part} of {obj} for depth backprojection and {purpose.lower().replace('_', ' ')}."


def build_samples(root: Path, *, camera: str, max_samples: int, stride: int, dev_fraction: float) -> list[dict[str, Any]]:
    samples = []
    episodes = _episode_dirs(root)
    for ep_idx, ep in enumerate(episodes):
        rows = _load_jsonl_head(ep / "full_log.jsonl", 1)
        first = rows[0] if rows else {}
        task_instruction = _task_text(first, ep)
        intr, intr_source, rgb_unresized = _camera_intrinsics(first, camera)
        extr, extr_source, calibration_id = _diagnostic_extrinsics(ep, camera)
        split = _split_for_episode(ep, ep_idx, dev_fraction)
        image_dir = ep / "images"
        depth_dir = ep / "depths"
        frames = sorted(image_dir.glob(f"{camera}_*.png"))[:: max(1, stride)]
        if not frames:
            continue
        # Take at most one frame per episode first to avoid adjacent-frame domination.
        for image_path in frames[:1]:
            step = image_path.stem.rsplit("_", 1)[-1]
            if not re.fullmatch(r"\d+", step):
                continue
            depth_path = depth_dir / f"{camera}_depth_{step}.npy"
            if not depth_path.exists():
                continue
            sample_id = f"{ep.parent.name}_{ep.name}_{camera}_{step}"
            target_object = "TODO_TARGET_OBJECT"
            target_part = TargetPart.CENTER.value
            purpose = SelectionPurpose.STAGING_TARGET.value
            samples.append({
                "sample_id": sample_id,
                "task_instruction": task_instruction,
                "target_object": target_object,
                "target_part": target_part,
                "selection_purpose": purpose,
                "target_query": _default_query(target_object, target_part, purpose),
                "rgb_path": str(image_path),
                "depth_path": str(depth_path),
                "camera_intrinsics": intr,
                "camera_extrinsics": extr,
                "camera_name": camera,
                "split": split,
                "calibration": {
                    "intrinsics_status": "AVAILABLE" if intr else "MISSING",
                    "extrinsics_status": "AVAILABLE" if extr else "MISSING",
                    "intrinsics_source": intr_source,
                    "extrinsics_source": extr_source,
                    "calibration_id": calibration_id,
                    "rgb_depth_aligned": bool(intr and rgb_unresized),
                },
                "ground_truth": {
                    "target_object_mask": None,
                    "valid_region_mask": None,
                    "preferred_region_mask": None,
                    "representative_points": [],
                    "invalid_reason_regions": {},
                    "notes": "Human annotation required: object/valid/preferred masks must be painted white on black background.",
                },
                "metadata": {
                    "episode_dir": str(ep),
                    "episode_index": ep_idx,
                    "step": int(step),
                    "needs_manual_task_parse": True,
                    "allowed_target_parts": TARGET_PARTS,
                    "allowed_selection_purposes": PURPOSES,
                    "workspace_min": [0.1, -0.85, 0.0],
                    "workspace_max": [1.15, 1.25, 0.85],
                },
            })
            if len(samples) >= max_samples:
                return samples
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_root", type=Path)
    parser.add_argument("--camera", default="d455")
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--dev-fraction", type=float, default=0.6)
    parser.add_argument("--output", type=Path, default=Path("grounding_benchmark_outputs/annotated_v1/dataset_draft.jsonl"))
    args = parser.parse_args()

    samples = build_samples(args.log_root.resolve(), camera=args.camera, max_samples=args.max_samples, stride=args.stride, dev_fraction=args.dev_fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"wrote {len(samples)} draft samples to {args.output}")
    print("Manual pass required: fill target_object, target_part, selection_purpose, target_query, and three masks.")


if __name__ == "__main__":
    main()
