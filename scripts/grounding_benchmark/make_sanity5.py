#!/usr/bin/env python3
"""Select the five required sanity samples from an annotated dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REQUIRED = [
    ("bowl", "RIGHT_RIM"),
    ("plate", "RIGHT_EDGE"),
    ("chopstick", "NEAR_ENDPOINT"),
    ("spoon", "HANDLE_END"),
    ("metal basket", "FREE_INTERIOR"),
]


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _match(row: dict, obj: str, part: str) -> bool:
    target_object = str(row.get("target_object") or "").lower()
    return obj in target_object and row.get("target_part") == part


def _manual_check_template(path: Path, rows: list[dict]) -> None:
    lines = [
        "# Sanity5 Manual Check",
        "",
        "Do not start full run until every item below is PASS and all blocking issues are fixed.",
        "",
    ]
    checklist = [
        "original RGB correct",
        "object mask aligned",
        "valid mask aligned",
        "preferred mask aligned",
        "Qwen point matches JSON u/v",
        "SAM3 mask aligned",
        "SAM3 candidate id consistent",
        "SAM3+Qwen selected_instance_id correct",
        "coordinates are original 640x480 image coordinates",
        "no resize coordinate leak",
        "u/v not swapped",
        "image not flipped",
        "raw depth is meters",
        "depth aligns with RGB",
        "repair stays inside allowed mask",
        "camera XYZ reasonable",
        "robot XYZ reasonable if evaluable",
        "extrinsic direction plausible",
        "workspace check reasonable",
        "failure code matches visualization",
    ]
    for row in rows:
        lines.append(f"## {row['sample_id']}")
        lines.append("")
        lines.append(f"- target_object: `{row.get('target_object')}`")
        lines.append(f"- target_part: `{row.get('target_part')}`")
        lines.append("- status: TODO")
        lines.append("- blocking_issue: TODO")
        lines.append("- fix_location: TODO")
        lines.append("")
        for item in checklist:
            lines.append(f"- [ ] {item}")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("grounding_benchmark_outputs/annotated_v1/dataset_sanity5.jsonl"))
    parser.add_argument("--manual-check", type=Path, default=Path("grounding_benchmark_outputs/comparison_v1/sanity5_v1/manual_check.md"))
    args = parser.parse_args()

    rows = _read_jsonl(args.dataset)
    selected = []
    missing = []
    used_ids = set()
    for obj, part in REQUIRED:
        match = next((row for row in rows if row.get("sample_id") not in used_ids and _match(row, obj, part)), None)
        if match is None:
            missing.append({"target_object_contains": obj, "target_part": part})
            continue
        selected.append(match)
        used_ids.add(match["sample_id"])
    if missing:
        print(json.dumps({"missing": missing}, indent=2, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
    _write_jsonl(args.output, selected)
    args.manual_check.parent.mkdir(parents=True, exist_ok=True)
    _manual_check_template(args.manual_check, selected)
    print(f"wrote {args.output}")
    print(f"wrote {args.manual_check}")


if __name__ == "__main__":
    main()
