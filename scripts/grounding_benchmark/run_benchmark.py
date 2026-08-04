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
        "max_rounds": 3,
        "repeats": 5,
        "depth_radius": 4,
        "depth_min_m": 0.05,
        "depth_max_m": 3.0,
        "depth_discontinuity_std_m": 0.08,
        "methods": [
            {"name": "agent_direct", "kind": "prediction_jsonl", "path": "predictions/agent_direct.jsonl"},
            {"name": "agent_label_vlm_uncached", "kind": "prediction_jsonl", "path": "predictions/agent_label_vlm_uncached.jsonl"},
            {"name": "agent_label_vlm_cached", "kind": "prediction_jsonl", "path": "predictions/agent_label_vlm_cached.jsonl"},
            {"name": "sam3_agent", "kind": "prediction_jsonl", "path": "predictions/sam3_agent.jsonl"},
            {"name": "sam3_vlm", "kind": "prediction_jsonl", "path": "predictions/sam3_vlm.jsonl"},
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
        "WRONG_OBJECT_PART": "The selected point is on the wrong object part for this query.",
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


def _aggregate(trials: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in trials:
        by_method.setdefault(row["method"], []).append(row)
    summary = {}
    for method, rows in by_method.items():
        total_times = [float(r["total_time_to_stable_point"]) for r in rows]
        final_success = [bool(r["final_success"]) for r in rows]
        first_success = [bool(r["round_history"][0]["validation"]["ok"]) for r in rows if r.get("round_history")]
        rounds = [int(r["rounds_to_success"]) for r in rows]
        summary[method] = {
            "trials": len(rows),
            "first_round_success_rate": sum(first_success) / len(first_success) if first_success else 0.0,
            "final_success_rate": sum(final_success) / len(final_success) if final_success else 0.0,
            "mean_rounds_to_success": statistics.mean(rounds) if rounds else None,
            "median_total_time_s": statistics.median(total_times) if total_times else None,
            "p95_total_time_s": sorted(total_times)[int(0.95 * (len(total_times) - 1))] if total_times else None,
            "valid_depth_rate": sum(
                1
                for r in rows
                for h in r["round_history"][:1]
                if h["validation"].get("final_depth") is not None
            )
            / len(rows)
            if rows
            else 0.0,
            "failure_counts": {},
        }
        failures: dict[str, int] = {}
        for row in rows:
            if not row["final_success"]:
                code = row["round_history"][-1]["validation"].get("failure_code") or "UNKNOWN"
                failures[code] = failures.get(code, 0) + 1
        summary[method]["failure_counts"] = failures
    return summary


def _write_metrics_csv(summary: dict[str, dict[str, Any]], path: Path) -> None:
    fields = [
        "Method",
        "First-round success",
        "Final success",
        "Mean rounds",
        "Median time",
        "P95 time",
        "Valid depth",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for method, row in summary.items():
            writer.writerow(
                {
                    "Method": method,
                    "First-round success": row["first_round_success_rate"],
                    "Final success": row["final_success_rate"],
                    "Mean rounds": row["mean_rounds_to_success"],
                    "Median time": row["median_total_time_s"],
                    "P95 time": row["p95_total_time_s"],
                    "Valid depth": row["valid_depth_rate"],
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--write-default-config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("grounding_benchmark_outputs/run"))
    parser.add_argument("--dry-run-center", action="store_true", help="Ignore config methods and run only the center dry-run adapter.")
    args = parser.parse_args()

    if args.write_default_config:
        _write_default_config(args.write_default_config)
        print(f"wrote {args.write_default_config}")
        return
    if args.dataset is None:
        parser.error("--dataset is required unless --write-default-config is used")

    config = _default_config()
    if args.config:
        config.update(json.loads(args.config.read_text()))
    if args.dry_run_center:
        config["methods"] = [{"name": "center_dry_run", "kind": "center"}]
        config["repeats"] = 1

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("visualizations", "failure_cases", "overlays"):
        (out_dir / sub).mkdir(exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    samples = _load_samples(args.dataset)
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
                    rounds_to_success = int(config.get("max_rounds", 3)) + 1
                    for round_idx in range(1, int(config.get("max_rounds", 3)) + 1):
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
    print(f"wrote {per_trial_path}")
    print(f"wrote {out_dir / 'summary.json'}")
    print(f"wrote {out_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()

