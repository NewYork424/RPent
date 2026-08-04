#!/usr/bin/env python3
"""Prepare blank valid-region masks for draft grounding samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--mask-dir", type=Path, default=Path("grounding_benchmark_outputs/annotations"))
    parser.add_argument("--output", type=Path, default=Path("grounding_benchmark_outputs/dataset_with_annotation_paths.jsonl"))
    args = parser.parse_args()

    args.mask_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.dataset.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row["sample_id"]
            with Image.open(row["rgb_path"]) as image:
                size = image.size
            valid_mask = args.mask_dir / f"{sample_id}_valid_region.png"
            object_mask = args.mask_dir / f"{sample_id}_target_object.png"
            for path in (valid_mask, object_mask):
                if not path.exists():
                    Image.new("L", size, 0).save(path)
            gt = row.setdefault("ground_truth", {})
            gt["valid_region_mask"] = str(valid_mask)
            gt["target_object_mask"] = str(object_mask)
            gt.setdefault("representative_points", [])
            gt.setdefault("invalid_reason_regions", {})
            rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} samples to {args.output}")
    print(f"blank masks are in {args.mask_dir}; paint white pixels where selections are valid")


if __name__ == "__main__":
    main()
