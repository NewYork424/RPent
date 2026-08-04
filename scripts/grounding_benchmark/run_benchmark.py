#!/usr/bin/env python3
"""Run offline visual grounding methods through one validation pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounding_benchmark.adapters.factory import build_adapter
from scripts.grounding_benchmark.common.schemas import GroundingSample
from scripts.grounding_benchmark.common.validation import validate_and_backproject


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_samples(path: Path) -> list[GroundingSample]:
    base = path.parent
    return [GroundingSample.from_mapping(row).resolve_paths(base) for row in _read_jsonl(path)]


def _default_config() -> dict[str, Any]:
    return {
        "max_rounds": 1,
        "repeats": 5,
        "depth_radius": 4,
        "depth_min_m": 0.05,
        "depth_max_m": 3.0,
        "depth_discontinuity_std_m": 0.08,
        "methods": [
            {
                "name": "qwen_direct_v1",
                "kind": "qwen_direct",
                "model_path": "/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct",
            },
            {
                "name": "sam3_qwen_v1",
                "kind": "sam3_qwen",
                "model_path": "/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct",
                "checkpoint_path": "/root/code/libero/checkpoints/sam3/sam3.pt",
            },
            {
                "name": "sam3_geometry_v1",
                "kind": "sam3_geometry",
                "strategy": "auto",
                "checkpoint_path": "/root/code/libero/checkpoints/sam3/sam3.pt",
            },
        ],
    }


def _write_default_config(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_default_config(), indent=2))


def _feedback_from_validation(validation: dict[str, Any]) -> dict[str, str]:
    code = validation.get("failure_code") or "UNKNOWN"
    detail = validation.get("failure_detail") or ""
    allowed = {
        "OUT_OF_IMAGE": "The selected pixel is outside the image; choose one visible target pixel.",
        "INVALID_DEPTH": "The selected depth is invalid; choose another nearby point on the same target region.",
        "DEPTH_DISCONTINUITY": "The selected point lies on a depth discontinuity; choose a more stable point inside the target surface.",
        "WRONG_OBJECT": "The selected point is outside the target object.",
        "WRONG_PART": "The selected point is outside the valid target region for this query.",
        "MASK_CONSTRAINT_VIOLATION": "The selected pixel is outside the selected SAM3 instance mask.",
        "OUT_OF_WORKSPACE": "The selected point projects outside the allowed robot workspace.",
        "MISSING_INTRINSICS": "This sample is missing intrinsics and cannot be evaluated for back-projection.",
    }
    return {"failure_code": code, "message": allowed.get(code, detail)}


def _copy_inputs(sample: GroundingSample, out_dir: Path) -> None:
    inputs = out_dir / "inputs" / sample.sample_id
    inputs.mkdir(parents=True, exist_ok=True)
    for key, path_str in {"rgb": sample.rgb_path, "depth": sample.depth_path}.items():
        path = Path(path_str)
        if path.exists():
            target = inputs / f"{key}{path.suffix}"
            if not target.exists():
                try:
                    shutil.copy2(path, target)
                except Exception:
                    pass


def _rate(values: list[bool | None], *, ignore_none: bool = True) -> float | None:
    kept = [v for v in values if v is not None] if ignore_none else values
    if not kept:
        return None
    return sum(bool(v) for v in kept) / len(kept)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = int(round((len(ordered) - 1) * q))
    return ordered[idx]


def _latency_s(row: dict[str, Any]) -> float:
    history = row.get("round_history") or []
    if not history:
        return float(row.get("total_time_to_stable_point") or 0.0)
    timing = history[0].get("adapter_timing") or {}
    known = [float(v) for v in timing.values() if isinstance(v, (int, float))]
    return sum(known) if known else float(history[0].get("total_round_time") or 0.0)


def _repeat_stability(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    by_sample: dict[str, list[tuple[float, float]]] = {}
    by_sample_camera: dict[str, list[list[float]]] = {}
    by_sample_robot: dict[str, list[list[float]]] = {}
    valid_consistency = []
    preferred_consistency = []
    for row in rows:
        hist = row.get("round_history") or []
        cand = hist[0].get("candidate") if hist else None
        val = hist[0].get("validation") if hist else None
        if cand and "u" in cand and "v" in cand:
            by_sample.setdefault(row["sample_id"], []).append((float(cand["u"]), float(cand["v"])))
        if val and val.get("camera_xyz") is not None:
            by_sample_camera.setdefault(row["sample_id"], []).append([float(v) for v in val["camera_xyz"]])
        if val and val.get("robot_xyz") is not None:
            by_sample_robot.setdefault(row["sample_id"], []).append([float(v) for v in val["robot_xyz"]])

    stds = []
    pairwise = []
    exact_rates = []
    for sample_id, pts in by_sample.items():
        if len(pts) < 2:
            continue
        us = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        stds.append((statistics.pstdev(us) ** 2 + statistics.pstdev(vs) ** 2) ** 0.5)
        distances = []
        for i, p0 in enumerate(pts):
            for p1 in pts[i + 1:]:
                distances.append(((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2) ** 0.5)
        if distances:
            pairwise.append(statistics.mean(distances))
        exact_rates.append(len(set(pts)) == 1)

    by_sample_rows: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_sample_rows.setdefault(row["sample_id"], []).append(row)
    for sample_rows in by_sample_rows.values():
        vals = [r["round_history"][0]["validation"] for r in sample_rows if r.get("round_history")]
        valid_hits = [v.get("valid_region_hit") for v in vals if v.get("valid_region_hit") is not None]
        pref_hits = [v.get("preferred_region_hit") for v in vals if v.get("preferred_region_hit") is not None]
        if len(valid_hits) >= 2:
            valid_consistency.append(len(set(valid_hits)) == 1)
        if len(pref_hits) >= 2:
            preferred_consistency.append(len(set(pref_hits)) == 1)

    def xyz_stds(groups: dict[str, list[list[float]]]) -> list[float]:
        out = []
        for pts in groups.values():
            if len(pts) < 2:
                continue
            axes = list(zip(*pts))
            out.append(sum(statistics.pstdev(axis) ** 2 for axis in axes) ** 0.5)
        return out

    camera_stds = xyz_stds(by_sample_camera)
    robot_stds = xyz_stds(by_sample_robot)
    return {
        "samples_with_repeat_points": len(stds),
        "exact_same_pixel_rate": sum(exact_rates) / len(exact_rates) if exact_rates else None,
        "mean_pairwise_pixel_distance": statistics.mean(pairwise) if pairwise else None,
        "mean_repeat_pixel_std": statistics.mean(stds) if stds else None,
        "p95_repeat_pixel_std": _percentile(stds, 0.95),
        "mean_camera_xyz_std": statistics.mean(camera_stds) if camera_stds else None,
        "mean_robot_xyz_std": statistics.mean(robot_stds) if robot_stds else None,
        "valid_region_hit_consistency": sum(valid_consistency) / len(valid_consistency) if valid_consistency else None,
        "preferred_region_hit_consistency": sum(preferred_consistency) / len(preferred_consistency) if preferred_consistency else None,
    }


def _aggregate(trials: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in trials:
        by_method.setdefault(row["method"], []).append(row)
    summary: dict[str, dict[str, Any]] = {}
    for method, rows in by_method.items():
        first_validations = [r["round_history"][0]["validation"] for r in rows if r.get("round_history")]
        total_times = [float(r["total_time_to_stable_point"]) for r in rows]
        latencies = [_latency_s(r) for r in rows]
        qwen_times = [
            float(h["adapter_timing"]["qwen_time"])
            for r in rows
            for h in r.get("round_history", [])[:1]
            if isinstance(h.get("adapter_timing", {}).get("qwen_time"), (int, float))
        ]
        sam3_times = [
            float(h["adapter_timing"]["sam3_time"])
            for r in rows
            for h in r.get("round_history", [])[:1]
            if isinstance(h.get("adapter_timing", {}).get("sam3_time"), (int, float))
        ]
        validation_times = [
            float(h["adapter_timing"]["validation_time"])
            for r in rows
            for h in r.get("round_history", [])[:1]
            if isinstance(h.get("adapter_timing", {}).get("validation_time"), (int, float))
        ]
        final_success = [bool(r["final_success"]) for r in rows]
        first_success = [bool(v.get("ok")) for v in first_validations]
        rounds = [int(r["rounds_to_success"]) for r in rows if r.get("final_success")]
        failures: dict[str, int] = {}
        for row in rows:
            if not row["final_success"]:
                hist = row.get("round_history") or []
                code = hist[-1]["validation"].get("failure_code") if hist else "NO_HISTORY"
                failures[code or "UNKNOWN"] = failures.get(code or "UNKNOWN", 0) + 1
        stability = _repeat_stability(rows)
        summary[method] = {
            "trials": len(rows),
            "samples": len({r["sample_id"] for r in rows}),
            "first_round_success_rate": _rate(first_success, ignore_none=False),
            "final_success_rate": _rate(final_success, ignore_none=False),
            "mean_rounds_to_success": statistics.mean(rounds) if rounds else None,
            "median_total_time_s": statistics.median(total_times) if total_times else None,
            "p95_total_time_s": _percentile(total_times, 0.95),
            "p50_latency_s": statistics.median(latencies) if latencies else None,
            "p95_latency_s": _percentile(latencies, 0.95),
            "qwen_p50_s": statistics.median(qwen_times) if qwen_times else None,
            "qwen_p95_s": _percentile(qwen_times, 0.95),
            "sam3_p50_s": statistics.median(sam3_times) if sam3_times else None,
            "sam3_p95_s": _percentile(sam3_times, 0.95),
            "validation_p50_s": statistics.median(validation_times) if validation_times else None,
            "validation_p95_s": _percentile(validation_times, 0.95),
            "backprojection_p50_s": statistics.median(validation_times) if validation_times else None,
            "backprojection_p95_s": _percentile(validation_times, 0.95),
            "object_hit_rate": _rate([v.get("object_hit") for v in first_validations]),
            "valid_region_hit_rate": _rate([v.get("valid_region_hit") for v in first_validations]),
            "preferred_region_hit_rate": _rate([v.get("preferred_region_hit") for v in first_validations]),
            "raw_depth_valid_rate": _rate([v.get("raw_depth_valid") for v in first_validations], ignore_none=False),
            "depth_repair_rate": _rate([v.get("depth_repaired") for v in first_validations], ignore_none=False),
            "post_repair_depth_valid_rate": _rate([v.get("final_depth_m") is not None for v in first_validations], ignore_none=False),
            "camera_xyz_success_rate": _rate([v.get("camera_xyz_success") for v in first_validations], ignore_none=False),
            "robot_xyz_success_rate": _rate([v.get("robot_xyz_success") for v in first_validations], ignore_none=False),
            "workspace_valid_rate": _rate([v.get("workspace_valid") for v in first_validations]),
            "mask_constraint_violation_rate": _rate([v.get("failure_code") == "MASK_CONSTRAINT_VIOLATION" for v in first_validations], ignore_none=False),
            "parse_error_rate": _rate([v.get("failure_code") == "ADAPTER_ERROR" for v in first_validations], ignore_none=False),
            "timeout_rate": _rate([v.get("failure_code") == "TIMEOUT" for v in first_validations], ignore_none=False),
            "failure_counts": failures,
            **stability,
        }
    return summary


def _write_metrics_csv(summary: dict[str, dict[str, Any]], path: Path) -> None:
    fields = [
        "Method",
        "Trials",
        "Samples",
        "First-round success",
        "Final success",
        "Object hit",
        "Valid-region hit",
        "Preferred-region hit",
        "Raw depth valid",
        "Depth repaired",
        "Post-repair depth valid",
        "Camera XYZ success",
        "Robot XYZ success",
        "Workspace valid",
        "Mask constraint violation",
        "Parse error",
        "Timeout",
        "P50 latency",
        "P95 latency",
        "Qwen P50",
        "Qwen P95",
        "SAM3 P50",
        "SAM3 P95",
        "Validation P50",
        "Validation P95",
        "Backprojection P50",
        "Backprojection P95",
        "Exact same pixel rate",
        "Mean pairwise px distance",
        "Mean repeat px std",
        "P95 repeat px std",
        "Mean camera XYZ std",
        "Mean robot XYZ std",
        "Valid hit consistency",
        "Preferred hit consistency",
        "Failures",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for method, row in summary.items():
            writer.writerow(
                {
                    "Method": method,
                    "Trials": row["trials"],
                    "Samples": row["samples"],
                    "First-round success": row["first_round_success_rate"],
                    "Final success": row["final_success_rate"],
                    "Object hit": row["object_hit_rate"],
                    "Valid-region hit": row["valid_region_hit_rate"],
                    "Preferred-region hit": row["preferred_region_hit_rate"],
                    "Raw depth valid": row["raw_depth_valid_rate"],
                    "Depth repaired": row["depth_repair_rate"],
                    "Post-repair depth valid": row["post_repair_depth_valid_rate"],
                    "Camera XYZ success": row["camera_xyz_success_rate"],
                    "Robot XYZ success": row["robot_xyz_success_rate"],
                    "Workspace valid": row["workspace_valid_rate"],
                    "Mask constraint violation": row["mask_constraint_violation_rate"],
                    "Parse error": row["parse_error_rate"],
                    "Timeout": row["timeout_rate"],
                    "P50 latency": row["p50_latency_s"],
                    "P95 latency": row["p95_latency_s"],
                    "Qwen P50": row["qwen_p50_s"],
                    "Qwen P95": row["qwen_p95_s"],
                    "SAM3 P50": row["sam3_p50_s"],
                    "SAM3 P95": row["sam3_p95_s"],
                    "Validation P50": row["validation_p50_s"],
                    "Validation P95": row["validation_p95_s"],
                    "Backprojection P50": row["backprojection_p50_s"],
                    "Backprojection P95": row["backprojection_p95_s"],
                    "Exact same pixel rate": row["exact_same_pixel_rate"],
                    "Mean pairwise px distance": row["mean_pairwise_pixel_distance"],
                    "Mean repeat px std": row["mean_repeat_pixel_std"],
                    "P95 repeat px std": row["p95_repeat_pixel_std"],
                    "Mean camera XYZ std": row["mean_camera_xyz_std"],
                    "Mean robot XYZ std": row["mean_robot_xyz_std"],
                    "Valid hit consistency": row["valid_region_hit_consistency"],
                    "Preferred hit consistency": row["preferred_region_hit_consistency"],
                    "Failures": json.dumps(row["failure_counts"], ensure_ascii=False),
                }
            )


def _write_grouped_metrics_csv(trials: list[dict[str, Any]], group_key: str, path: Path) -> None:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in trials:
        sample = row.get("sample") or {}
        group = str(sample.get(group_key) or "UNKNOWN")
        groups.setdefault(group, []).append(row)
    fields = [
        "Group",
        "Method",
        "Trials",
        "Samples",
        "Object hit",
        "Valid-region hit",
        "Preferred-region hit",
        "Raw depth valid",
        "Robot XYZ success",
        "P50 latency",
        "P95 latency",
        "Mean repeat px std",
        "Failures",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for group, rows in sorted(groups.items()):
            summary = _aggregate(rows)
            for method, row in summary.items():
                writer.writerow(
                    {
                        "Group": group,
                        "Method": method,
                        "Trials": row["trials"],
                        "Samples": row["samples"],
                        "Object hit": row["object_hit_rate"],
                        "Valid-region hit": row["valid_region_hit_rate"],
                        "Preferred-region hit": row["preferred_region_hit_rate"],
                        "Raw depth valid": row["raw_depth_valid_rate"],
                        "Robot XYZ success": row["robot_xyz_success_rate"],
                        "P50 latency": row["p50_latency_s"],
                        "P95 latency": row["p95_latency_s"],
                        "Mean repeat px std": row["mean_repeat_pixel_std"],
                        "Failures": json.dumps(row["failure_counts"], ensure_ascii=False),
                    }
                )

def _apply_adapter_failure_policy(validation: dict[str, Any], candidate, adapter_meta: dict[str, Any]) -> dict[str, Any]:
    violation = False
    if adapter_meta.get("mask_constraint_violation") is True:
        violation = True
    if candidate is not None and getattr(candidate, "raw", {}).get("mask_constraint_violation") is True:
        violation = True
    if not violation:
        return validation
    updated = dict(validation)
    updated["ok"] = False
    updated["failure_code"] = "MASK_CONSTRAINT_VIOLATION"
    updated["failure_detail"] = "Qwen selected a pixel outside the selected SAM3 candidate mask."
    return updated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--write-default-config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("grounding_benchmark_outputs/run"))
    parser.add_argument("--dry-run-center", action="store_true", help="Ignore config methods and run only the center dry-run adapter.")
    parser.add_argument("--limit", type=int, default=None, help="Limit samples for smoke tests.")
    parser.add_argument("--repeats", type=int, default=None, help="Override config repeats.")
    parser.add_argument("--max-rounds", type=int, default=None, help="Override config max_rounds.")
    args = parser.parse_args()

    if args.write_default_config:
        _write_default_config(args.write_default_config)
        print(f"wrote {args.write_default_config}")
        return
    if args.dataset is None:
        parser.error("--dataset is required unless --write-default-config is used")

    config = _default_config()
    if args.config:
        loaded = json.loads(args.config.read_text())
        config.update(loaded)
    if args.repeats is not None:
        config["repeats"] = args.repeats
    if args.max_rounds is not None:
        config["max_rounds"] = args.max_rounds
    if args.dry_run_center:
        config["methods"] = [{"name": "center_dry_run", "kind": "center"}]
        config["repeats"] = 1 if args.repeats is None else args.repeats
        config["max_rounds"] = 1 if args.max_rounds is None else args.max_rounds

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("visualizations", "failure_cases", "overlays", "inputs"):
        (out_dir / sub).mkdir(exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    samples = _load_samples(args.dataset)
    if args.limit is not None:
        samples = samples[: args.limit]
    adapters = [build_adapter(spec, out_dir) for spec in config["methods"]]
    trials = []
    per_trial_path = out_dir / "per_trial.jsonl"
    with per_trial_path.open("w") as f:
        for sample in samples:
            _copy_inputs(sample, out_dir)
            for adapter in adapters:
                for repeat_idx in range(int(config.get("repeats", 5))):
                    feedback: list[dict[str, str]] = []
                    history = []
                    total_start = time.perf_counter()
                    success = False
                    rounds_to_success = int(config.get("max_rounds", 1)) + 1
                    for round_idx in range(1, int(config.get("max_rounds", 1)) + 1):
                        round_start = time.perf_counter()
                        try:
                            candidate, adapter_timing, adapter_meta = adapter.select(
                                sample,
                                repeat_idx=repeat_idx,
                                round_idx=round_idx,
                                feedback=feedback,
                            )
                        except Exception as exc:
                            candidate = None
                            validation = {
                                "ok": False,
                                "failure_code": "ADAPTER_ERROR",
                                "failure_detail": str(exc),
                            }
                            adapter_timing = {}
                            adapter_meta = {"error": str(exc)}
                        else:
                            validation_start = time.perf_counter()
                            validation = validate_and_backproject(
                                sample,
                                candidate,
                                depth_radius=int(config.get("depth_radius", 4)),
                                depth_min_m=float(config.get("depth_min_m", 0.05)),
                                depth_max_m=float(config.get("depth_max_m", 3.0)),
                                depth_discontinuity_std_m=float(
                                    config.get("depth_discontinuity_std_m", 0.08)
                                ),
                            ).to_dict()
                            adapter_timing["validation_time"] = time.perf_counter() - validation_start
                            adapter_timing["backprojection_time"] = adapter_timing["validation_time"]
                            validation = _apply_adapter_failure_policy(validation, candidate, adapter_meta)
                        round_record = {
                            "round_idx": round_idx,
                            "candidate": candidate.to_dict() if candidate else None,
                            "validation": validation,
                            "feedback_in": feedback,
                            "adapter_timing": adapter_timing,
                            "adapter_meta": adapter_meta,
                            "total_round_time": time.perf_counter() - round_start,
                        }
                        history.append(round_record)
                        if validation.get("ok"):
                            success = True
                            rounds_to_success = round_idx
                            break
                        feedback.append(_feedback_from_validation(validation))
                    trial = {
                        "sample_id": sample.sample_id,
                        "method": adapter.name,
                        "repeat_idx": repeat_idx,
                        "final_success": success,
                        "rounds_to_success": rounds_to_success,
                        "total_time_to_stable_point": time.perf_counter() - total_start,
                        "sample": sample.to_dict(),
                        "round_history": history,
                    }
                    trials.append(trial)
                    f.write(json.dumps(trial, ensure_ascii=False) + "\n")
    summary = _aggregate(trials)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    _write_metrics_csv(summary, out_dir / "metrics.csv")
    _write_grouped_metrics_csv(trials, "target_part", out_dir / "metrics_by_target_part.csv")
    _write_grouped_metrics_csv(trials, "target_object", out_dir / "metrics_by_target_object.csv")
    print(f"wrote {per_trial_path}")
    print(f"wrote {out_dir / 'summary.json'}")
    print(f"wrote {out_dir / 'metrics.csv'}")
    print(f"wrote {out_dir / 'metrics_by_target_part.csv'}")
    print(f"wrote {out_dir / 'metrics_by_target_object.csv'}")


if __name__ == "__main__":
    main()
