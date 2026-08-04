"""Adapter construction from benchmark config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scripts.grounding_benchmark.adapters.base import CenterAdapter, PredictionJsonlAdapter
from scripts.grounding_benchmark.adapters.qwen_direct import QwenDirectAdapter
from scripts.grounding_benchmark.adapters.sam3_centroid import Sam3CentroidAdapter
from scripts.grounding_benchmark.adapters.sam3_geometry import Sam3GeometryAdapter
from scripts.grounding_benchmark.adapters.sam3_qwen import Sam3QwenAdapter


def build_adapter(spec: dict[str, Any], output_dir: str | Path):
    kind = spec.get("kind")
    name = spec.get("name") or kind
    if kind == "center":
        adapter = CenterAdapter()
        adapter.name = name
        return adapter
    if kind == "prediction_jsonl":
        return PredictionJsonlAdapter(name=name, path=spec["path"])

    if kind == "qwen_direct":
        adapter = QwenDirectAdapter(
            model_path=spec.get("model_path", "/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct"),
            max_new_tokens=int(spec.get("max_new_tokens", 96)),
        )
        adapter.name = name
        return adapter
    if kind == "sam3_qwen":
        adapter = Sam3QwenAdapter(
            model_path=spec.get("model_path", "/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct"),
            checkpoint_path=spec.get("checkpoint_path"),
            output_dir=output_dir,
            min_score=float(spec.get("min_score", 0.0)),
            max_new_tokens=int(spec.get("max_new_tokens", 96)),
        )
        adapter.name = name
        return adapter
    if kind == "sam3_geometry":
        adapter = Sam3GeometryAdapter(
            strategy=spec.get("strategy", "auto"),
            checkpoint_path=spec.get("checkpoint_path"),
            shrink_px=int(spec.get("shrink_px", 6)),
            min_score=float(spec.get("min_score", 0.0)),
            output_dir=output_dir,
        )
        adapter.name = name
        return adapter
    if kind == "sam3_centroid":
        adapter = Sam3CentroidAdapter(
            checkpoint_path=spec.get("checkpoint_path"),
            output_dir=output_dir,
            min_score=float(spec.get("min_score", 0.0)),
        )
        adapter.name = name
        return adapter
    raise ValueError(f"unknown adapter kind {kind!r}")

