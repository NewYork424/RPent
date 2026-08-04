"""Shared Qwen3-VL runtime for grounding adapters."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image


class QwenGroundingRuntime:
    def __init__(
        self,
        *,
        model_path: str = "/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct",
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        max_new_tokens: int = 96,
    ) -> None:
        self.model_path = model_path
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self._processor = None
        self._model = None
        self._torch = None
        self._process_vision_info = None
        self.load_time_s = 0.0

    def load(self) -> float:
        if self._model is not None:
            return 0.0
        start = time.perf_counter()
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        kwargs = {}
        if self.min_pixels is not None:
            kwargs["min_pixels"] = self.min_pixels
        if self.max_pixels is not None:
            kwargs["max_pixels"] = self.max_pixels
        self._processor = AutoProcessor.from_pretrained(self.model_path, **kwargs)
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        ).eval()
        torch.cuda.synchronize()
        self._torch = torch
        self._process_vision_info = process_vision_info
        self.load_time_s = time.perf_counter() - start
        return self.load_time_s

    @staticmethod
    def image_size(path: str | Path) -> tuple[int, int]:
        with Image.open(path) as image:
            return image.size

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        raw = text.strip()
        try:
            return json.loads(raw)
        except Exception:
            pass
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            raise ValueError(f"no JSON object in Qwen output: {raw!r}")
        return json.loads(m.group(0))

    def generate_json(self, *, image_paths: list[str | Path], system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        load_s = self.load()
        assert self._processor is not None and self._model is not None and self._torch is not None
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "image", "image": str(p)} for p in image_paths] + [{"type": "text", "text": user_prompt}]},
        ]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = self._process_vision_info(messages)
        t0 = time.perf_counter()
        inputs = self._processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
        image_grid = getattr(inputs, "image_grid_thw", None)
        image_grid_list = image_grid.detach().cpu().tolist() if image_grid is not None else None
        inputs = inputs.to(self._model.device)
        self._torch.cuda.synchronize()
        preprocess_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        with self._torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self._processor.tokenizer.eos_token_id,
            )
        self._torch.cuda.synchronize()
        generate_s = time.perf_counter() - t1
        new_tokens = generated[:, inputs.input_ids.shape[1]:]
        raw_output = self._processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        parsed = self._extract_json(raw_output)
        meta = {
            "qwen_model_path": self.model_path,
            "qwen_load_time": load_s,
            "image_preprocessing_time": preprocess_s,
            "qwen_time": generate_s,
            "raw_output": raw_output,
            "input_image_paths": [str(p) for p in image_paths],
            "processed_image_grid_thw": image_grid_list,
        }
        return parsed, meta


def build_direct_prompts(sample, width: int, height: int) -> tuple[str, str]:
    system = f"""You are a visual grounding module for robot manipulation.

Your task is to select one pixel in the original RGB image.

The selected pixel will only be used to read depth and backproject a 3D staging target.
It is not a full grasp pose.
The downstream VLA will use its own visual perception for manipulation.

Return only valid JSON:
{{
  "u": integer,
  "v": integer,
  "confidence": number
}}

Coordinate convention:
- u is the horizontal pixel coordinate from left to right.
- v is the vertical pixel coordinate from top to bottom.
- The original image size is {width} x {height}.
- The top-left pixel is approximately (0, 0).

Selection rules:
- Select the requested target object and target part.
- Prefer a visible surface with valid and locally stable depth.
- Avoid background, table, robot body, severe occlusion, thin silhouette boundaries, reflections, and depth discontinuities.
- Do not select another similar object.
- Output one point only.
- Do not explain."""
    user = f"""Task instruction:
{sample.task_instruction}

Target object:
{sample.target_object}

Requested target part:
{sample.target_part}

Selection purpose:
{sample.selection_purpose}

Natural-language query:
{sample.target_query}

Choose one pixel in the original image."""
    return system, user
