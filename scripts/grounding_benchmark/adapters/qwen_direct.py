"""Qwen3-VL-8B direct pixel-selection adapter."""

from __future__ import annotations

from scripts.grounding_benchmark.adapters.base import SelectionAdapter
from scripts.grounding_benchmark.adapters.qwen_runtime import QwenGroundingRuntime, build_direct_prompts
from scripts.grounding_benchmark.common.schemas import GroundingSample, PixelCandidate


class QwenDirectAdapter(SelectionAdapter):
    name = "qwen_direct"

    def __init__(self, *, model_path: str = "/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct", max_new_tokens: int = 96) -> None:
        self.runtime = QwenGroundingRuntime(model_path=model_path, max_new_tokens=max_new_tokens)

    def select(self, sample: GroundingSample, *, repeat_idx: int, round_idx: int, feedback: list[dict]):
        width, height = self.runtime.image_size(sample.rgb_path)
        system, user = build_direct_prompts(sample, width, height)
        if feedback:
            user += "\n\nPrevious standardized feedback:\n" + "\n".join(f"- {f['failure_code']}: {f['message']}" for f in feedback)
        parsed, meta = self.runtime.generate_json(image_paths=[sample.rgb_path], system_prompt=system, user_prompt=user)
        candidate = PixelCandidate.from_mapping({**parsed, "target_description": sample.target_query})
        mapping = {
            "original_image_size": [width, height],
            "coordinate_space": "ORIGINAL_IMAGE",
            "coordinate_contract": "Qwen was prompted to output original-image coordinates.",
            "model_input_size": meta.get("processed_image_grid_thw"),
            "raw_model_coordinate": [candidate.u, candidate.v],
            "mapped_original_coordinate": [candidate.u, candidate.v],
            "mapping_method": "none_prompted_original_coordinates",
        }
        timings = {
            "image_preprocessing_time": meta.pop("image_preprocessing_time", 0.0),
            "qwen_time": meta.pop("qwen_time", 0.0),
            "qwen_load_time": meta.pop("qwen_load_time", 0.0),
        }
        return candidate, timings, {**meta, **mapping, "prompt_system": system, "prompt_user": user}
