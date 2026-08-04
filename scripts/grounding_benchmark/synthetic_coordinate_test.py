#!/usr/bin/env python3
"""Generate a synthetic 640x480 coordinate audit image and optional per-trial mapping checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def _make_image(path: Path) -> None:
    width, height = 640, 480
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    markers = {
        "top_left": (64, 48),
        "top_right": (576, 48),
        "center": (320, 240),
        "bottom_left": (64, 432),
        "bottom_right": (576, 432),
    }
    for name, (u, v) in markers.items():
        draw.line((u - 18, v, u + 18, v), fill="red", width=3)
        draw.line((u, v - 18, u, v + 18), fill="red", width=3)
        draw.ellipse((u - 8, v - 8, u + 8, v + 8), outline="black", width=2)
        draw.text((u + 10, v + 10), f"{name} ({u},{v})", fill="black")
    draw.rectangle((0, 0, width - 1, height - 1), outline="black", width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _check_per_trial(per_trial: Path) -> list[dict]:
    checks = []
    with per_trial.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for hist in row.get("round_history", []):
                cand = hist.get("candidate") or {}
                meta = hist.get("adapter_meta") or {}
                u, v = cand.get("u"), cand.get("v")
                raw = meta.get("raw_model_coordinate")
                mapped = meta.get("mapped_original_coordinate")
                size = meta.get("original_image_size")
                checks.append(
                    {
                        "sample_id": row.get("sample_id"),
                        "method": row.get("method"),
                        "round_idx": hist.get("round_idx"),
                        "candidate": [u, v],
                        "original_image_size": size,
                        "raw_model_coordinate": raw,
                        "mapped_original_coordinate": mapped,
                        "coordinate_space": meta.get("coordinate_space"),
                        "in_640x480": isinstance(u, int) and isinstance(v, int) and 0 <= u < 640 and 0 <= v < 480,
                        "mapped_matches_candidate": mapped == [u, v],
                    }
                )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("grounding_benchmark_outputs/comparison_v1/synthetic_coordinate_test"))
    parser.add_argument("--per-trial", type=Path, default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_path = args.output_dir / "coordinate_audit_640x480.png"
    _make_image(image_path)
    payload = {"synthetic_image": str(image_path), "checks": []}
    if args.per_trial:
        payload["checks"] = _check_per_trial(args.per_trial)
    out = args.output_dir / "coordinate_audit.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"wrote {image_path}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
