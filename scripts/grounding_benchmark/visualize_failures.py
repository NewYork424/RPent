#!/usr/bin/env python3
"""Create simple point-overlay images for benchmark failures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("per_trial", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("grounding_benchmark_outputs/failure_cases"))
    parser.add_argument("--include-success", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.per_trial.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("final_success") and not args.include_success:
                continue
            sample = row["sample"]
            image = Image.open(sample["rgb_path"]).convert("RGB")
            draw = ImageDraw.Draw(image)
            for hist in row.get("round_history", []):
                candidate = hist.get("candidate") or {}
                if "u" not in candidate or "v" not in candidate:
                    continue
                u, v = int(candidate["u"]), int(candidate["v"])
                color = (0, 200, 0) if hist.get("validation", {}).get("ok") else (255, 0, 0)
                draw.ellipse((u - 5, v - 5, u + 5, v + 5), outline=color, width=3)
                draw.text((u + 8, v + 8), f"r{hist['round_idx']} {hist.get('validation', {}).get('failure_code') or 'OK'}", fill=color)
            safe = f"{row['method']}_{row['sample_id']}_rep{row['repeat_idx']}.jpg".replace("/", "_")
            image.save(args.output_dir / safe, quality=92)
            count += 1
    print(f"wrote {count} overlays to {args.output_dir}")


if __name__ == "__main__":
    main()

