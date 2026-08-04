"""Adapter construction from benchmark config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scripts.grounding_benchmark.adapters.base import CenterAdapter, PredictionJsonlAdapter
from scripts.grounding_benchmark.adapters.sam3_centroid import Sam3CentroidAdapter


def build_adapter(spec: dict[str, Any], output_dir: str | Path):
    kind = spec.get("kind")
    name = spec.get("name") or kind
    if kind == "center":
        adapter = CenterAdapter()
        adapter.name = name
        return adapter
    if kind == "prediction_jsonl":
        return PredictionJsonlAdapter(name=name, path=spec["path"])
    if kind == "sam3_centroid":
        adapter = Sam3CentroidAdapter(
            checkpoint_path=spec.get("checkpoint_path"),
            output_dir=output_dir,
            min_score=float(spec.get("min_score", 0.0)),
        )
        adapter.name = name
        return adapter
    raise ValueError(f"unknown adapter kind {kind!r}")

