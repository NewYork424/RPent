#!/usr/bin/env python3
"""Update target fields in a grounding dataset from a CSV manifest."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounding_benchmark.common.schemas import SelectionPurpose, TargetPart  # noqa: E402

TARGET_PARTS = {p.value for p in TargetPart}
PURPOSES = {p.value for p in SelectionPurpose}
FIELDS = {"target_object", "target_part", "selection_purpose", "target_query", "sam3_query", "difficulty_tags", "notes"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_updates(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if "sample_id" not in (reader.fieldnames or []):
            raise SystemExit("CSV must include sample_id")
        return {row["sample_id"]: row for row in reader if row.get("sample_id")}


def _apply(row: dict[str, Any], update: dict[str, str]) -> None:
    for field in FIELDS:
        value = update.get(field)
        if value is None or value == "":
            continue
        if field == "target_part" and value not in TARGET_PARTS:
            raise ValueError(f"invalid target_part {value!r} for {row['sample_id']}")
        if field == "selection_purpose" and value not in PURPOSES:
            raise ValueError(f"invalid selection_purpose {value!r} for {row['sample_id']}")
        if field == "sam3_query":
            row.setdefault("metadata", {})["sam3_query"] = value
        elif field == "difficulty_tags":
            row.setdefault("metadata", {})["difficulty_tags"] = [v.strip() for v in value.split(";") if v.strip()]
        elif field == "notes":
            row.setdefault("ground_truth", {})["notes"] = value
        else:
            row[field] = value
    if not row.get("target_query") and row.get("target_object") and row.get("target_part") and row.get("selection_purpose"):
        row["target_query"] = f"Select a stable point on the {row['target_part']} of {row['target_object']} for {row['selection_purpose'].lower().replace('_', ' ')}."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("updates_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("grounding_benchmark_outputs/annotated_v1/dataset_fields.jsonl"))
    parser.add_argument("--write-template", type=Path, default=None)
    args = parser.parse_args()

    rows = _read_jsonl(args.dataset)
    if args.write_template:
        args.write_template.parent.mkdir(parents=True, exist_ok=True)
        with args.write_template.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sample_id", "target_object", "target_part", "selection_purpose", "target_query", "sam3_query", "difficulty_tags", "notes"])
            writer.writeheader()
            for row in rows:
                writer.writerow({"sample_id": row["sample_id"], "target_part": row.get("target_part", ""), "selection_purpose": row.get("selection_purpose", "")})
        print(f"wrote {args.write_template}")
        return

    updates = _read_updates(args.updates_csv)
    touched = 0
    for row in rows:
        update = updates.get(row["sample_id"])
        if not update:
            continue
        _apply(row, update)
        touched += 1
    _write_jsonl(args.output, rows)
    print(f"updated {touched} samples -> {args.output}")


if __name__ == "__main__":
    main()
