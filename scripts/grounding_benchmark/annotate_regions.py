#!/usr/bin/env python3
"""Interactive three-layer region annotation tool.

Controls:
  1/2/3  switch layer: object, valid, preferred
  left   add polygon vertex
  enter  fill current polygon into active layer
  u      undo last completed fill
  r      restore layer from disk
  c      clear current in-progress polygon
  s      save masks and manifest row
  n      skip to next sample
  q/esc  quit
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit("annotate_regions.py requires opencv-python (`pip install opencv-python`) for interactive drawing") from exc

LAYERS = ("object", "valid", "preferred")
COLORS = {"object": (0, 180, 255), "valid": (0, 255, 0), "preferred": (255, 80, 80)}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _mask_paths(mask_dir: Path, sample_id: str) -> dict[str, Path]:
    return {
        "object": mask_dir / f"{sample_id}_object.png",
        "valid": mask_dir / f"{sample_id}_valid.png",
        "preferred": mask_dir / f"{sample_id}_preferred.png",
    }


def _load_or_blank(path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    if path.exists():
        arr = np.asarray(Image.open(path).convert("L"))
        if arr.shape == shape_hw:
            return (arr > 0).astype(np.uint8) * 255
    return np.zeros(shape_hw, dtype=np.uint8)


def _save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8), "L").save(path)


def _render(rgb: np.ndarray, masks: dict[str, np.ndarray], active: str, points: list[tuple[int, int]], row: dict[str, Any]) -> np.ndarray:
    out = rgb.copy()
    for layer, mask in masks.items():
        color = np.asarray(COLORS[layer], dtype=np.uint8)
        alpha = 0.28 if layer != active else 0.45
        hit = mask > 0
        out[hit] = (out[hit].astype(np.float32) * (1 - alpha) + color * alpha).astype(np.uint8)
    for idx, pt in enumerate(points):
        cv2.circle(out, pt, 4, COLORS[active], -1)
        if idx:
            cv2.line(out, points[idx - 1], pt, COLORS[active], 2)
    if len(points) > 2:
        cv2.line(out, points[-1], points[0], COLORS[active], 1)
    text = f"{row['sample_id']} | {row.get('target_object')} | {row.get('target_part')} | layer={active}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 56), (0, 0, 0), -1)
    cv2.putText(out, text[:130], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, "1 object  2 valid  3 preferred | click polygon, enter fill | s save n skip q quit", (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
    return out


def annotate_one(row: dict[str, Any], mask_dir: Path, annotator: str, version: str) -> tuple[dict[str, Any], bool, bool]:
    rgb_pil = Image.open(row["rgb_path"]).convert("RGB")
    rgb = np.asarray(rgb_pil)[:, :, ::-1].copy()  # BGR for cv2
    h, w = rgb.shape[:2]
    paths = _mask_paths(mask_dir, row["sample_id"])
    masks = {layer: _load_or_blank(path, (h, w)) for layer, path in paths.items()}
    active = "object"
    points: list[tuple[int, int]] = []
    undo_stack: list[tuple[str, np.ndarray]] = []
    window = "grounding annotation"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param):
        nonlocal points
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((int(x), int(y)))

    cv2.setMouseCallback(window, on_mouse)
    while True:
        cv2.imshow(window, _render(rgb, masks, active, points, row))
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            cv2.destroyWindow(window)
            return row, False, True
        if key == ord("1"):
            active = "object"; points.clear()
        elif key == ord("2"):
            active = "valid"; points.clear()
        elif key == ord("3"):
            active = "preferred"; points.clear()
        elif key in (13, 10) and len(points) >= 3:
            undo_stack.append((active, masks[active].copy()))
            poly = np.asarray(points, dtype=np.int32)
            cv2.fillPoly(masks[active], [poly], 255)
            points.clear()
        elif key == ord("u") and undo_stack:
            layer, prev = undo_stack.pop()
            masks[layer] = prev
        elif key == ord("r"):
            masks[active] = _load_or_blank(paths[active], (h, w))
            points.clear()
        elif key == ord("c"):
            points.clear()
        elif key == ord("n"):
            cv2.destroyWindow(window)
            return row, False, False
        elif key == ord("s"):
            for layer, path in paths.items():
                _save_mask(path, masks[layer])
            gt = row.setdefault("ground_truth", {})
            gt["target_object_mask"] = str(paths["object"])
            gt["valid_region_mask"] = str(paths["valid"])
            gt["preferred_region_mask"] = str(paths["preferred"])
            row["annotation"] = {
                "annotator": annotator,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "annotation_version": version,
                "notes": row.get("annotation", {}).get("notes", ""),
                "mask_size": [w, h],
            }
            cv2.destroyWindow(window)
            return row, True, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("grounding_benchmark_outputs/annotated_v1/dataset.jsonl"))
    parser.add_argument("--mask-dir", type=Path, default=Path("grounding_benchmark_outputs/annotated_v1/masks"))
    parser.add_argument("--annotator", default="unknown")
    parser.add_argument("--annotation-version", default="v1")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None, help="Stop after this many samples from --start.")
    args = parser.parse_args()

    rows = _read_jsonl(args.dataset)
    saved = 0
    quit_now = False
    stop = None if args.max_samples is None else args.start + args.max_samples
    for idx, row in enumerate(rows[args.start:stop], start=args.start):
        row, did_save, quit_now = annotate_one(row, args.mask_dir, args.annotator, args.annotation_version)
        rows[idx] = row
        if did_save:
            saved += 1
            _write_jsonl(args.output, rows)
            print(f"saved {row['sample_id']} -> {args.output}")
        if quit_now:
            break
    _write_jsonl(args.output, rows)
    print(f"done; saved_or_updated={saved}; manifest={args.output}")


if __name__ == "__main__":
    main()
