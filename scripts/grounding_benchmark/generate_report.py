#!/usr/bin/env python3
"""Generate the formal benchmark report from completed run outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _md_table(rows: list[dict[str, str]], fields: list[str]) -> list[str]:
    if not rows:
        return ["No data available."]
    lines = ["| " + " | ".join(fields) + " |", "|" + "|".join(["---"] * len(fields)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(f, "")) for f in fields) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--validation", type=Path, default=Path("grounding_benchmark_outputs/annotated_v1/dataset_validation.json"))
    parser.add_argument("--calibration", type=Path, default=Path("grounding_benchmark_outputs/annotated_v1/calibration_check.md"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out = args.output or args.run_dir / "report.md"
    metrics = _csv_rows(args.run_dir / "metrics.csv")
    by_part = _csv_rows(args.run_dir / "metrics_by_target_part.csv")
    by_object = _csv_rows(args.run_dir / "metrics_by_target_object.csv")
    summary = json.loads((args.run_dir / "summary.json").read_text()) if (args.run_dir / "summary.json").exists() else {}
    validation = json.loads(args.validation.read_text()) if args.validation.exists() else None
    validation_summary = validation.get("summary", {}) if validation else {}

    main_fields = ["Method", "Object hit", "Valid-region hit", "Preferred-region hit", "Raw depth valid", "Depth repaired", "Robot XYZ success", "Mean repeat px std", "Mean robot XYZ std", "P50 latency", "P95 latency"]
    group_fields = ["Group", "Method", "Samples", "Object hit", "Valid-region hit", "Preferred-region hit", "Raw depth valid", "Robot XYZ success", "Mean repeat px std"]
    lines = [
        "# Offline Visual Grounding Benchmark Report",
        "",
        "## 1. Experiment Goal",
        "Evaluate local offline visual point selection methods on real robot log RGB-D frames without connecting to or controlling the robot.",
        "",
        "## 2. Data Source",
        "Real D455 RGB, depth, task text, and logged calibration metadata from `physicalagent_logs/dual_franka_real`.",
        "",
        "## 3. Sample Distribution",
        f"- Total samples: {validation_summary.get('total_samples')}" if validation_summary else "Dataset validation summary missing.",
        f"- Pixel evaluable: {validation_summary.get('pixel_evaluable')}" if validation_summary else "",
        f"- Depth evaluable: {validation_summary.get('depth_evaluable')}" if validation_summary else "",
        f"- Camera XYZ evaluable: {validation_summary.get('camera_xyz_evaluable')}" if validation_summary else "",
        f"- Robot XYZ evaluable: {validation_summary.get('robot_xyz_evaluable')}" if validation_summary else "",
        "",
        "## 4. Annotation Standard",
        "Three masks are used: object, valid region, preferred region. Required containment is preferred subset valid subset object. See `grounding_benchmark_outputs/annotated_v1/annotation_guideline.md`.",
        "",
        "## 5. Calibration Availability",
        "See `grounding_benchmark_outputs/annotated_v1/calibration_check.md`. Robot XYZ metrics should only be interpreted for samples with available and checked extrinsics.",
        "",
        "## 6. Method Definitions",
        "- Qwen direct: original RGB plus target fields, outputs one original-image pixel.",
        "- SAM3 + Qwen: SAM3 candidate overlay plus original RGB, Qwen selects instance id and pixel.",
        "- SAM3 geometry: SAM3 mask with deterministic geometry rule selected from target_part.",
        "",
        "## 7. Fairness Controls",
        "All methods use fixed images, fixed target fields, fixed prompts/queries, `do_sample=False`, five repeats for full runs, and no ground-truth mask input.",
        "",
        "## 8. Overall Results",
        *_md_table(metrics, main_fields),
        "",
        "## 9. Target Part Results",
        *_md_table(by_part, group_fields),
        "",
        "## 10. Object Results",
        *_md_table(by_object, group_fields),
        "",
        "## 11. Raw vs Repaired Results",
        "Use raw object/valid/preferred hit and raw depth valid to judge selection quality. Use post-repair depth, camera XYZ, robot XYZ, and workspace validity to judge final pipeline quality.",
        "",
        "## 12. Stability",
        "Reported via exact same pixel rate, pairwise pixel distance, pixel std, camera XYZ std, robot XYZ std, and hit consistency.",
        "",
        "## 13. Latency",
        "Reported as total P50/P95 plus Qwen, SAM3, validation, and backprojection timing where available.",
        "",
        "## 14. SAM3 Contribution",
        "Compare Qwen direct against SAM3 + Qwen on object hit, valid hit, mask constraint violations, and latency.",
        "",
        "## 15. Qwen Main Errors",
        "Fill after reviewing failure overlays by target instance, target part, contour, thin-object, reflection, and coordinate-output categories.",
        "",
        "## 16. SAM3 Main Errors",
        "Fill after reviewing SAM3 candidate overlays for under-segmentation, over-segmentation, missed targets, and wrong instances.",
        "",
        "## 17. Depth And Backprojection Errors",
        "Fill from INVALID_DEPTH, DEPTH_DISCONTINUITY, repair_failure_code, camera XYZ, robot XYZ, and workspace failures.",
        "",
        "## 18. Representative Success Cases",
        "Fill after visual inspection of `success` overlays.",
        "",
        "## 19. Representative Failure Cases",
        "Fill after visual inspection of categorized failure overlays.",
        "",
        "## 20. Agent Comparison Readiness",
        "Proceed only if dataset validator ERROR=0, sanity5 manual check passes, coordinate mapping is verified, calibration direction is checked, and no systematic visualization/depth/mask issue remains.",
        "",
        "## Raw Summary JSON",
        "```json",
        json.dumps(summary, indent=2, ensure_ascii=False),
        "```",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
