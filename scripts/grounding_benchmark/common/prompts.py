"""Prompt templates for external Agent/VLM selection calls."""

from __future__ import annotations

from scripts.grounding_benchmark.common.schemas import GroundingSample


def agent_direct_prompt(sample: GroundingSample) -> str:
    return (
        "Select exactly one pixel for offline robot grounding. "
        "Return only JSON with u, v, confidence, target_description, brief_basis.\n"
        f"Task: {sample.task_instruction}\n"
        f"Target object: {sample.target_object}\n"
        f"Target part: {sample.target_part}\n"
        f"Selection purpose: {sample.selection_purpose}\n"
        f"Image coordinate convention: u is column from left, v is row from top. "
        f"Image path: {sample.rgb_path}\n"
    )


def label_generation_prompt(sample: GroundingSample) -> str:
    return (
        "Generate a short structured visual query for a local VLM. "
        "Do not use image-specific details unless provided in the task text. "
        "Return JSON with target_object, target_attributes, target_part, "
        "point_selection_rule, negative_constraints, vlm_query.\n"
        f"Task: {sample.task_instruction}\n"
        f"Target object: {sample.target_object}\n"
        f"Target part: {sample.target_part}\n"
        f"Selection purpose: {sample.selection_purpose}\n"
    )

