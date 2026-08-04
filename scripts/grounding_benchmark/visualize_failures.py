#!/usr/bin/env python3
"""Create mask-aware point-overlay images for benchmark failures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _load_mask(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    arr = np.asarray(Image.open(p))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 0


def _tint(image: Image.Image, mask: np.ndarray | None, color: tuple[int, int, int], alpha: int) -> Image.Image:
    if mask is None or not mask.any():
        return image
    base = image.convert("RGBA")
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = mask.astype(np.uint8) * alpha
    return Image.alpha_composite(base, Image.fromarray(rgba, "RGBA")).convert("RGB")


def _failure_code(row: dict) -> str:
    history = row.get("round_history") or []
    if not history:
        return "NO_HISTORY"
    return history[-1].get("validation", {}).get("failure_code") or "SUCCESS"


def _draw_legend(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    labels = [
        ((255, 40, 40), "object"),
        ((40, 180, 60), "valid"),
        ((40, 120, 255), "preferred"),
    ]
    for idx, (color, text) in enumerate(labels):
        yy = y + idx * 18
        draw.rectangle((x, yy, x + 12, yy + 12), fill=color)
        draw.text((x + 16, yy - 2), text, fill=(255, 255, 255))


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
            gt = sample.get("ground_truth") or {}
            image = Image.open(sample["rgb_path"]).convert("RGB")
            image = _tint(image, _load_mask(gt.get("target_object_mask")), (255, 40, 40), 62)
            image = _tint(image, _load_mask(gt.get("valid_region_mask")), (40, 180, 60), 70)
            image = _tint(image, _load_mask(gt.get("preferred_region_mask")), (40, 120, 255), 82)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 44), fill=(0, 0, 0))
            title = f"{row['method']} | {sample['sample_id']} | {_failure_code(row)}"
            draw.text((8, 8), title[:120], fill=(255, 255, 255))
            _draw_legend(draw, 8, 50)
            for hist in row.get("round_history", []):
                candidate = hist.get("candidate") or {}
                if "u" not in candidate or "v" not in candidate:
                    continue
                u, v = int(candidate["u"]), int(candidate["v"])
                val = hist.get("validation", {})
                color = (0, 230, 0) if val.get("ok") else (255, 0, 0)
                draw.ellipse((u - 6, v - 6, u + 6, v + 6), outline=color, width=3)
                note = f"r{hist['round_idx']} {val.get('failure_code') or 'OK'}"
                depth = val.get("final_depth_m")
                if depth is not None:
                    note += f" z={depth:.3f}m"
                if val.get("camera_xyz") is not None:
                    xyz = val["camera_xyz"]
                    note += f" cam=({xyz[0]:.2f},{xyz[1]:.2f},{xyz[2]:.2f})"
                draw.text((u + 9, v + 9), note, fill=color)
            code = _failure_code(row).lower()
            out_subdir = args.output_dir / code
            out_subdir.mkdir(parents=True, exist_ok=True)
            safe = f"{row['method']}_{row['sample_id']}_rep{row['repeat_idx']}.jpg".replace("/", "_")
            image.save(out_subdir / safe, quality=92)
            count += 1
    print(f"wrote {count} overlays to {args.output_dir}")


if __name__ == "__main__":
    main()
