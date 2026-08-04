#!/usr/bin/env python3
"""Analyze benchmark per-trial outputs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _point_std(points: list[list[int]]) -> float | None:
    if len(points) < 2:
        return None
    us = [p[0] for p in points]
    vs = [p[1] for p in points]
    return (statistics.pstdev(us) ** 2 + statistics.pstdev(vs) ** 2) ** 0.5


def _xyz_std(points: list[list[float]]) -> float | None:
    if len(points) < 2:
        return None
    vals = []
    for axis in range(3):
        vals.append(statistics.pstdev([p[axis] for p in points]))
    return sum(v * v for v in vals) ** 0.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("per_trial", type=Path)
    parser.add_argument("--output-summary", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    rows = _read_jsonl(args.per_trial)
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
    summary = {}
    for method, method_rows in by_method.items():
        first_points = []
        first_xyz = []
        for row in method_rows:
            if not row["round_history"]:
                continue
            first = row["round_history"][0]
            candidate = first.get("candidate") or {}
            validation = first.get("validation") or {}
            if "u" in candidate and "v" in candidate:
                first_points.append([candidate["u"], candidate["v"]])
            if validation.get("point_robot_xyz"):
                first_xyz.append(validation["point_robot_xyz"])
        successes = [r for r in method_rows if r.get("final_success")]
        summary[method] = {
            "trials": len(method_rows),
            "final_success_rate": len(successes) / len(method_rows) if method_rows else 0.0,
            "mean_rounds": statistics.mean([r["rounds_to_success"] for r in method_rows]) if method_rows else None,
            "median_time_s": statistics.median([r["total_time_to_stable_point"] for r in method_rows]) if method_rows else None,
            "repeat_pixel_std_px": _point_std(first_points),
            "repeat_xyz_std_m": _xyz_std(first_xyz),
        }
    if args.output_summary:
        args.output_summary.parent.mkdir(parents=True, exist_ok=True)
        args.output_summary.write_text(json.dumps(summary, indent=2))
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="") as f:
            fields = ["method", "trials", "final_success_rate", "mean_rounds", "median_time_s", "repeat_pixel_std_px", "repeat_xyz_std_m"]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for method, row in summary.items():
                writer.writerow({"method": method, **row})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

