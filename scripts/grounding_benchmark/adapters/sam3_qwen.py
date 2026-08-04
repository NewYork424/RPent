"""SAM3 + Qwen3-VL pixel-selection adapter."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.grounding_benchmark.adapters.base import SelectionAdapter
from scripts.grounding_benchmark.adapters.qwen_runtime import QwenGroundingRuntime
from scripts.grounding_benchmark.common.schemas import GroundingSample, PixelCandidate


def _decode_mask(resp) -> np.ndarray | None:
    if not getattr(resp, "found", False) or not getattr(resp, "mask_png_base64", None):
        return None
    arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(resp.mask_png_base64))))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 0


def _overlay(image_path: str, masks: list[np.ndarray], out_path: Path) -> None:
    image = Image.open(image_path).convert("RGBA")
    colors = [(255, 0, 0, 100), (0, 255, 0, 100), (0, 120, 255, 100), (255, 200, 0, 100)]
    composed = image.copy()
    draw = ImageDraw.Draw(composed)
    for idx, mask in enumerate(masks):
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        color = colors[idx % len(colors)]
        rgba[..., 0] = color[0]; rgba[..., 1] = color[1]; rgba[..., 2] = color[2]; rgba[..., 3] = mask.astype(np.uint8) * color[3]
        composed = Image.alpha_composite(composed, Image.fromarray(rgba, "RGBA"))
        rows, cols = np.nonzero(mask)
        if rows.size:
            x, y = int(np.median(cols)), int(np.median(rows))
            draw = ImageDraw.Draw(composed)
            draw.ellipse((x-14, y-14, x+14, y+14), outline=(255,255,255,255), width=3)
            draw.text((x+16, y-16), str(idx), fill=(255,255,255,255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(out_path, quality=92)


class Sam3QwenAdapter(SelectionAdapter):
    name = "sam3_qwen"

    def __init__(self, *, model_path: str = "/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct", checkpoint_path: str | None = None, output_dir: str | Path | None = None, min_score: float = 0.0, max_new_tokens: int = 96) -> None:
        self.runtime = QwenGroundingRuntime(model_path=model_path, max_new_tokens=max_new_tokens)
        self.checkpoint_path = checkpoint_path or os.environ.get("SAM3_CHECKPOINT_PATH")
        self.output_dir = Path(output_dir) if output_dir else Path("grounding_benchmark_outputs/sam3_qwen_v1")
        self.min_score = min_score
        self._engine = None

    def _load_engine(self):
        if self._engine is not None:
            return self._engine, 0.0
        if not self.checkpoint_path:
            raise RuntimeError("SAM3_CHECKPOINT_PATH is not set")
        from robots.libero.sam3_server import Sam3Engine
        t = time.perf_counter()
        self._engine = Sam3Engine.load(self.checkpoint_path)
        return self._engine, time.perf_counter() - t

    def _prompts(self, sample: GroundingSample, width: int, height: int, candidate_summary: str) -> tuple[str, str]:
        system = """You are a visual grounding module for robot manipulation.

You receive:
1. The original RGB image.
2. A SAM3 overlay showing candidate object instances.

SAM3 candidates may be incomplete, over-segmented, under-segmented, or include the wrong instance.

First identify the correct target instance.
Then select one pixel on the requested target part.

The point will only be used for depth backprojection and staging.
It is not a full grasp pose.

Return only:
{
  "selected_instance_id": integer,
  "u": integer,
  "v": integer,
  "confidence": number
}

Selection rules:
- Use original-image pixel coordinates.
- Prefer a visible surface with locally stable depth.
- Avoid mask silhouette boundaries unless the requested part is explicitly a rim or edge.
- For rim or edge queries, select slightly inside the visible object surface rather than exactly on a one-pixel contour.
- Avoid table, robot body, reflections, occlusion, and depth discontinuities.
- Do not select a different similar object.
- Do not explain."""
        user = f"""Task:
{sample.task_instruction}

Target object:
{sample.target_object}

Target part:
{sample.target_part}

Selection purpose:
{sample.selection_purpose}

Query:
{sample.target_query}

Image size:
{width} x {height}

SAM3 candidate summary:
{candidate_summary}"""
        return system, user

    def select(self, sample: GroundingSample, *, repeat_idx: int, round_idx: int, feedback: list[dict]):
        engine, sam3_load = self._load_engine()
        query = sample.metadata.get("sam3_query") or sample.target_object or sample.target_query
        t = time.perf_counter()
        resp = engine.segment(Path(sample.rgb_path).read_bytes(), text_prompt=query, point=None, min_score=self.min_score)
        sam3_s = time.perf_counter() - t
        mask = _decode_mask(resp)
        if mask is None or not mask.any():
            return PixelCandidate(u=0, v=0, confidence=0.0, status="RESEGMENT", revised_query=query), {"sam3_load_time": sam3_load, "sam3_time": sam3_s}, {"sam3_found": False, "sam3_query": query, "sam3_reason": getattr(resp, "reason", None)}
        masks = [mask]
        rows, cols = np.nonzero(mask)
        summary = [{"instance_id": 0, "score": float(getattr(resp, "score", 0.0) or 0.0), "box": getattr(resp, "box", None), "n_pixels": int(mask.sum()), "centroid_uv": [int(np.median(cols)), int(np.median(rows))]}]
        overlay_path = self.output_dir / "overlays" / f"{sample.sample_id}_rep{repeat_idx}_r{round_idx}_sam3_overlay.jpg"
        _overlay(sample.rgb_path, masks, overlay_path)
        width, height = self.runtime.image_size(sample.rgb_path)
        system, user = self._prompts(sample, width, height, str(summary))
        parsed, qmeta = self.runtime.generate_json(image_paths=[sample.rgb_path, overlay_path], system_prompt=system, user_prompt=user)
        candidate = PixelCandidate.from_mapping({**parsed, "target_description": sample.target_query})
        instance_id = int(parsed.get("selected_instance_id", 0))
        mask_violation = True
        if 0 <= instance_id < len(masks) and 0 <= candidate.v < mask.shape[0] and 0 <= candidate.u < mask.shape[1]:
            mask_violation = not bool(masks[instance_id][candidate.v, candidate.u])
        meta = {
            "sam3_found": True,
            "sam3_query": query,
            "sam3_candidates": summary,
            "sam3_overlay_path": str(overlay_path),
            "selected_instance_id": instance_id,
            "mask_constraint_violation": mask_violation,
            "original_image_size": [width, height],
            "coordinate_space": "ORIGINAL_IMAGE",
            "model_input_size": qmeta.get("processed_image_grid_thw"),
            "raw_model_coordinate": [candidate.u, candidate.v],
            "mapped_original_coordinate": [candidate.u, candidate.v],
            "mapping_method": "none_prompted_original_coordinates",
            "prompt_system": system,
            "prompt_user": user,
            **qmeta,
        }
        timings = {
            "sam3_load_time": sam3_load,
            "sam3_time": sam3_s,
            "image_preprocessing_time": qmeta.get("image_preprocessing_time", 0.0),
            "qwen_time": qmeta.get("qwen_time", 0.0),
            "qwen_load_time": qmeta.get("qwen_load_time", 0.0),
        }
        candidate.raw["mask_constraint_violation"] = mask_violation
        return candidate, timings, meta
