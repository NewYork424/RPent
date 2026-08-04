#!/usr/bin/env python3
"""Inspect real robot logs before building an offline grounding dataset."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


IMAGE_RE = re.compile(r"^(?P<camera>.+?)_(?P<step>\d+)\.(png|jpg|jpeg)$", re.I)
DEPTH_RE = re.compile(r"^(?P<camera>.+?)_depth_(?P<step>\d+)\.npy$", re.I)


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _read_jsonl_head(path: Path, n: int = 3) -> list[dict[str, Any]]:
    rows = []
    try:
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                rows.append(json.loads(line))
                if len(rows) >= n:
                    break
    except Exception:
        return rows
    return rows


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _flatten_keys(obj: Any, prefix: str = "", out: set[str] | None = None) -> set[str]:
    out = out or set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            out.add(path)
            _flatten_keys(value, path, out)
    elif isinstance(obj, list):
        for idx, value in enumerate(obj[:3]):
            _flatten_keys(value, f"{prefix}[{idx}]", out)
    return out


def _image_info(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as image:
            return {"size": list(image.size), "mode": image.mode, "format": image.format}
    except Exception as exc:
        return {"error": str(exc)}


def _depth_info(path: Path) -> dict[str, Any]:
    try:
        arr = np.load(path, mmap_mode="r")
        finite = np.isfinite(arr)
        valid = finite & (arr > 0)
        info = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "finite_fraction": float(finite.mean()),
            "zero_count": int((arr == 0).sum()),
            "valid_positive_count": int(valid.sum()),
        }
        if valid.any():
            values = np.asarray(arr[valid])
            info.update(
                {
                    "min_positive": float(np.min(values)),
                    "max_positive": float(np.max(values)),
                    "p01_positive": float(np.percentile(values, 1)),
                    "p99_positive": float(np.percentile(values, 99)),
                }
            )
        return info
    except Exception as exc:
        return {"error": str(exc)}


def _episode_dirs(root: Path) -> list[Path]:
    episodes = []
    for path in root.rglob("*"):
        if not path.is_dir():
            continue
        if (path / "images").is_dir() or (path / "depths").is_dir() or (path / "full_log.jsonl").exists():
            episodes.append(path)
    return sorted(set(episodes))


def _collect_camera_pairs(ep: Path) -> dict[str, Any]:
    images: dict[str, dict[str, Path]] = defaultdict(dict)
    depths: dict[str, dict[str, Path]] = defaultdict(dict)
    for path in (ep / "images").glob("*") if (ep / "images").is_dir() else []:
        m = IMAGE_RE.match(path.name)
        if m:
            images[m.group("camera")][m.group("step")] = path
    for path in (ep / "depths").glob("*") if (ep / "depths").is_dir() else []:
        m = DEPTH_RE.match(path.name)
        if m:
            depths[m.group("camera")][m.group("step")] = path
    cameras = sorted(set(images) | set(depths))
    report = {}
    for camera in cameras:
        image_steps = set(images.get(camera, {}))
        depth_steps = set(depths.get(camera, {}))
        report[camera] = {
            "rgb_count": len(image_steps),
            "depth_count": len(depth_steps),
            "paired_count": len(image_steps & depth_steps),
            "rgb_only_steps": sorted(image_steps - depth_steps)[:20],
            "depth_only_steps": sorted(depth_steps - image_steps)[:20],
            "example_rgb": str(next(iter(images.get(camera, {}).values()), "")),
            "example_depth": str(next(iter(depths.get(camera, {}).values()), "")),
        }
    return report


def inspect_episode(ep: Path, root: Path) -> dict[str, Any]:
    files = list(ep.rglob("*"))
    suffix_counts = Counter(p.suffix.lower() or "[no_ext]" for p in files if p.is_file())
    json_files = [p for p in files if p.suffix.lower() == ".json"]
    jsonl_files = [p for p in files if p.suffix.lower() == ".jsonl"]
    camera_pairs = _collect_camera_pairs(ep)
    full_log_head = _read_jsonl_head(ep / "full_log.jsonl") if (ep / "full_log.jsonl").exists() else []
    latest_state = _read_json(ep / "latest_state.json") if (ep / "latest_state.json").exists() else None
    key_source = full_log_head[0] if full_log_head else latest_state or {}
    keys = _flatten_keys(key_source)
    artifacts = key_source.get("artifacts", {}) if isinstance(key_source, dict) else {}
    camera_meta = artifacts.get("camera_meta", {}) if isinstance(artifacts, dict) else {}
    diag_jsons = sorted((ep / "localization_diagnostic").glob("back_project_*.json"))
    diag_head = _read_json(diag_jsons[0]) if diag_jsons else None
    diag_keys = _flatten_keys(diag_head or {})

    image_examples = {}
    depth_examples = {}
    for camera, data in camera_pairs.items():
        if data["example_rgb"]:
            image_examples[camera] = _image_info(Path(data["example_rgb"]))
        if data["example_depth"]:
            depth_examples[camera] = _depth_info(Path(data["example_depth"]))

    has = {
        "third_person_rgb": any(c in camera_pairs for c in ("base", "d455")),
        "third_person_depth": any(camera_pairs.get(c, {}).get("depth_count", 0) for c in ("base", "d455")),
        "left_wrist_rgb": "left_wrist" in camera_pairs,
        "left_wrist_depth": bool(camera_pairs.get("left_wrist", {}).get("depth_count", 0)),
        "right_wrist_rgb": "right_wrist" in camera_pairs,
        "right_wrist_depth": bool(camera_pairs.get("right_wrist", {}).get("depth_count", 0)),
        "timestamps": any("timestamp" in k.lower() or "time" in k.lower() for k in keys),
        "task_language": any(k.endswith("task_descriptions") or "task_instruction" in k.lower() for k in keys),
        "agent_dialogue": any(p.name.endswith(".stream.jsonl") or p.name.startswith("transcript_") for p in files if p.is_file()),
        "agent_history_pixels": any("projection.pixel" in k or "pixel" in k.lower() for k in diag_keys | keys),
        "backprojected_xyz": any("point_xyz" in k or "projection.point_xyz" in k for k in diag_keys | keys),
        "camera_intrinsics": any("color_intrinsics" in k for k in keys),
        "camera_extrinsics": any("T_" in k or "extrinsic" in k.lower() for k in diag_keys | keys),
        "robot_state": any(k.startswith("state.raw") or k.startswith("state.world") for k in keys),
        "before_after_images": any(v.get("rgb_count", 0) >= 2 for v in camera_pairs.values()),
        "manual_annotations": any("mask" in p.name.lower() or "annotation" in p.name.lower() for p in files if p.is_file()),
        "operator_verdict": "operator_verdict" in keys or "latest_operator_event" in keys,
    }
    return {
        "episode_dir": _rel(ep, root),
        "file_count": sum(1 for p in files if p.is_file()),
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "json_files": [_rel(p, root) for p in json_files[:20]],
        "jsonl_files": [_rel(p, root) for p in jsonl_files[:20]],
        "camera_pairs": camera_pairs,
        "image_examples": image_examples,
        "depth_examples": depth_examples,
        "camera_meta_keys": sorted(camera_meta.keys()),
        "has": has,
        "depth_units_seen": sorted(
            {
                str(v.get("depth_unit") or v.get("unit"))
                for v in camera_meta.values()
                if isinstance(v, dict) and (v.get("depth_unit") or v.get("unit"))
            }
        ),
        "rgb_uncropped_unresized_flags": {
            k: v.get("rgb_is_uncropped_unresized_env_output")
            for k, v in camera_meta.items()
            if isinstance(v, dict) and "rgb_is_uncropped_unresized_env_output" in v
        },
        "extrinsics_sources": {
            "per_frame_camera_meta": any("extrinsic" in k.lower() or k.startswith("artifacts.camera_meta") and ".T_" in k for k in keys),
            "localization_diagnostic": any("T_" in k or "extrinsic" in k.lower() for k in diag_keys),
            "diagnostic_example": _rel(diag_jsons[0], root) if diag_jsons else None,
        },
        "can_judge_historical_success": has["operator_verdict"] or bool(diag_jsons),
        "sample_keys": sorted(k for k in keys if any(s in k.lower() for s in ("task", "camera", "artifact", "depth", "operator", "command", "result")))[:200],
    }


def summarize(report: dict[str, Any]) -> str:
    lines = []
    lines.append(f"# Grounding Log Inspection: {report['root']}")
    lines.append("")
    lines.append(f"- episodes: {report['episode_count']}")
    lines.append(f"- file suffixes: {report['suffix_counts']}")
    lines.append("")
    lines.append("## Availability")
    for key, value in report["availability"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Findings")
    lines.extend(
        [
            "- RGB/depth pairing is reported per camera in `episodes[].camera_pairs`.",
            "- Depth units/dtype/invalid-zero statistics are sampled in `episodes[].depth_examples`.",
            "- Intrinsics are detected from `artifacts.camera_meta.*.color_intrinsics` when present.",
            "- Extrinsics may be absent from per-frame camera meta; this dataset stores some in `localization_diagnostic/back_project_*.json`.",
            "- Historical selected pixels/back-projected XYZ in diagnostics are weak labels only, not automatic ground truth.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("grounding_benchmark_outputs/log_inspection.json"))
    parser.add_argument("--max-episodes", type=int, default=30)
    args = parser.parse_args()

    root = args.log_root.resolve()
    episodes = _episode_dirs(root)[: args.max_episodes]
    episode_reports = [inspect_episode(ep, root) for ep in episodes]
    suffix_counts = Counter()
    for path in root.rglob("*"):
        if path.is_file():
            suffix_counts[path.suffix.lower() or "[no_ext]"] += 1
    availability = {}
    for key in [
        "third_person_rgb",
        "third_person_depth",
        "left_wrist_rgb",
        "left_wrist_depth",
        "right_wrist_rgb",
        "right_wrist_depth",
        "timestamps",
        "task_language",
        "agent_dialogue",
        "agent_history_pixels",
        "backprojected_xyz",
        "camera_intrinsics",
        "camera_extrinsics",
        "robot_state",
        "before_after_images",
        "manual_annotations",
        "operator_verdict",
    ]:
        availability[key] = sum(1 for ep in episode_reports if ep["has"].get(key))
    report = {
        "root": str(root),
        "episode_count": len(episode_reports),
        "reported_episode_limit": args.max_episodes,
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "availability": availability,
        "episodes": episode_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    md_path = args.output.with_suffix(".md")
    md_path.write_text(summarize(report))
    print(f"wrote {args.output}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()

