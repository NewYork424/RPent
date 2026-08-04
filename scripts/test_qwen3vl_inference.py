#!/usr/bin/env python3
"""Minimal offline Qwen3-VL termination-monitor latency probe."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


LABELS = ("CONTINUE", "STOP", "UNCERTAIN")


SYSTEM_PROMPT = """You are a visual termination monitor for a robotic manipulation skill.
Return exactly one label:
CONTINUE
STOP
UNCERTAIN"""


USER_PROMPT = """Current skill:
Pick up the target object.

Completion condition:
The target object is clearly grasped and lifted away from its original support surface.

Decide whether the skill should stop now.

Do not output explanation."""


def _nvidia_smi() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        used, free, util = [int(x.strip()) for x in out.split(",")[:3]]
        proc = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {"gpu_used_mib": used, "gpu_free_mib": free, "gpu_util": util, "processes": proc}
    except Exception as exc:
        return {"error": repr(exc)}


def _percentile(xs: list[float], pct: float) -> float:
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return xs[0]
    return statistics.quantiles(xs, n=100, method="inclusive")[int(pct) - 1]


def _resize_image(src: Path, size: int, tmpdir: Path) -> Path:
    dst = tmpdir / f"{src.stem}_{size}.png"
    img = Image.open(src).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    img.save(dst)
    return dst


def _messages(image_paths: list[Path], system_prompt: str, user_prompt: str) -> list[dict]:
    content = [{"type": "image", "image": str(path)} for path in image_paths]
    content.append({"type": "text", "text": user_prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]


def _parse_label(text: str) -> tuple[str | None, bool]:
    clean = text.strip().upper()
    for label in LABELS:
        if clean.startswith(label):
            return label, True
    for token in clean.replace("{", " ").replace("}", " ").replace('"', " ").split():
        if token in LABELS:
            return token, True
    return None, False


def _generate(
    model,
    processor,
    image_paths: list[Path],
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int,
) -> tuple[str, str | None, bool]:
    messages = _messages(image_paths, system_prompt, user_prompt)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=images,
        videos=videos,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    new_tokens = generated[:, inputs.input_ids.shape[1]:]
    out = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    label, valid = _parse_label(out)
    return out, label, valid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/mnt/public/nieyi/models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--image", default="/root/code/libero/rpent/logs/20260728-16:11:49_libero_object_swap_t2_s0/images_cam/image_cam_02.png")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=4)
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args()

    model_path = Path(args.model_path)
    image_path = Path(args.image)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = _nvidia_smi()
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=args.size * args.size,
        max_pixels=args.size * args.size,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    after_load = _nvidia_smi()

    with tempfile.TemporaryDirectory(prefix="qwen3vl_probe_") as td:
        resized = _resize_image(image_path, args.size, Path(td))
        warm_outputs = []
        for _ in range(args.warmup):
            warm_outputs.append(
                _generate(model, processor, [resized], SYSTEM_PROMPT, USER_PROMPT, args.max_new_tokens)
            )
            torch.cuda.synchronize()

        latencies = []
        outputs = []
        for _ in range(args.runs):
            t1 = time.perf_counter()
            out = _generate(model, processor, [resized], SYSTEM_PROMPT, USER_PROMPT, args.max_new_tokens)
            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t1)
            outputs.append(out)

    result = {
        "model_path": str(model_path),
        "image": str(image_path),
        "size": args.size,
        "load_s": load_s,
        "before_nvidia_smi": before,
        "after_load_nvidia_smi": after_load,
        "torch_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
        "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
        "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "first_latency_s": latencies[0] if latencies else None,
        "latency_avg_s": statistics.mean(latencies) if latencies else None,
        "latency_p50_s": statistics.median(latencies) if latencies else None,
        "latency_p95_s": _percentile(latencies, 95),
        "latency_min_s": min(latencies) if latencies else None,
        "latency_max_s": max(latencies) if latencies else None,
        "warmup_outputs": warm_outputs,
        "outputs": outputs,
        "valid_rate": sum(1 for _, _, ok in outputs if ok) / len(outputs) if outputs else 0.0,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
