#!/usr/bin/env python3
"""Sweep image resolution for PICK object-identity recognition.

This isolates the question "at what input pixel size does Qwen stop confusing
the grasped/occluded object identity?" from termination-state-machine logic.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench_qwen_sequence_termination import public_state  # noqa: E402

VALUES = ("YES", "NO", "UNCERTAIN")

SYSTEM = """You are an object-identity observer for a robot PICK skill.
Use the provided camera images and public robot state.
Do not decide whether to STOP. Only answer the identity/visibility questions.
Return only valid JSON."""

PROMPT = """Current skill: PICK.
Target object: {target_object}
Full task: {task_language}

Question: Is the object near or inside the gripper the target object?

Image order:
1. Previous main view
2. Current main view
3. Current wrist view

Public robot state:
{state_json}

Use YES only when visually supported.
Use UNCERTAIN if the object is too blurry, occluded, too close to the camera, or
not distinguishable from similar objects. Do not call it a wrong object merely
because the image is blurry.

Return exactly:
{{
  "target_visible": "YES|NO|UNCERTAIN",
  "object_in_or_near_gripper_visible": "YES|NO|UNCERTAIN",
  "object_in_or_near_gripper_matches_target": "YES|NO|UNCERTAIN",
  "wrong_object_high_confidence": "YES|NO|UNCERTAIN",
  "too_blurry_or_occluded_to_identify": "YES|NO|UNCERTAIN",
  "evidence": "short visual evidence"
}}"""


def _target_from_prompt(prompt: str, task_language: str) -> str:
    text = prompt or task_language or ""
    m = re.search(r"pick up the (.+)$", text, re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"pick the (.+?) and place it", text, re.I)
    if m:
        return m.group(1).strip()
    return "target object"


def _first_json(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : idx + 1])
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def _norm(value: Any) -> str:
    clean = str(value or "").strip().upper()
    return clean if clean in VALUES else "UNCERTAIN"


def _parse_identity(text: str) -> dict[str, Any]:
    obj = _first_json(text)
    fields = (
        "target_visible",
        "object_in_or_near_gripper_visible",
        "object_in_or_near_gripper_matches_target",
        "wrong_object_high_confidence",
        "too_blurry_or_occluded_to_identify",
    )
    out = {field: _norm(None if obj is None else obj.get(field)) for field in fields}
    out["evidence"] = "" if obj is None else str(obj.get("evidence") or "")
    out["json_valid"] = obj is not None
    return out


def _resize(src: Path, size: int, tmpdir: Path, suffix: str) -> Path:
    dst = tmpdir / f"{src.parent.parent.name}_{src.parent.name}_{src.stem}_{suffix}_{size}.png"
    Image.open(src).convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(dst)
    return dst


def _messages(image_paths: list[Path], prompt: str) -> list[dict[str, Any]]:
    content = [{"type": "image", "image": str(path)} for path in image_paths]
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": content},
    ]


def _infer(model, processor, image_paths: list[Path], prompt: str, max_new_tokens: int) -> str:
    messages = _messages(image_paths, prompt)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    new_tokens = generated[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def _load_run_dirs(root: Path, max_runs: int) -> list[Path]:
    run_dirs = sorted(
        p for p in root.iterdir()
        if (p / "states.json").exists() and (p / "pick_continuation_summary.json").exists()
    )
    return run_dirs[:max_runs] if max_runs > 0 else run_dirs


def _default_chunks(summary: dict[str, Any]) -> list[int]:
    chunks = [int(c["chunk_idx"]) for c in summary.get("chunks", [])]
    if not chunks:
        return []
    chosen = {chunks[0], chunks[min(len(chunks) - 1, len(chunks) // 2)], chunks[-1]}
    for key in ("first_heuristic_stop_chunk", "first_libero_done_chunk"):
        if summary.get(key) is not None:
            chosen.add(int(summary[key]))
    # Include nearby stabilization candidates.
    if summary.get("first_heuristic_stop_chunk") is not None:
        h = int(summary["first_heuristic_stop_chunk"])
        chosen.update(x for x in (h - 1, h, h + 1) if x in chunks)
    return sorted(chosen)


def _run_one_size(run_dir: Path, size: int, model, processor, tmpdir: Path, max_new_tokens: int, forced_chunks: list[int] | None) -> dict[str, Any]:
    states = json.loads((run_dir / "states.json").read_text())
    summary = json.loads((run_dir / "pick_continuation_summary.json").read_text())
    pick_prompt = str((summary.get("pick_command") or {}).get("prompt") or "")
    task_language = states[0].get("task_language") or ""
    target_object = _target_from_prompt(pick_prompt, task_language)
    chunks = forced_chunks or _default_chunks(summary)
    rows = []
    for chunk_idx in chunks:
        step = next((int(c["step_idx"]) for c in summary.get("chunks", []) if int(c["chunk_idx"]) == int(chunk_idx)), None)
        if step is None or step >= len(states):
            continue
        cur = run_dir / "images" / f"image_{step:02d}.png"
        prev = run_dir / "images" / f"image_{max(0, step - 1):02d}.png"
        wrist = run_dir / "images_wrist" / f"image_wrist_{step:02d}.png"
        if getattr(_run_one_size, "prefer_hi", False):
            hi_cur = run_dir / "images_cam_hi" / f"image_cam_hi_{step:02d}.png"
            hi_prev = run_dir / "images_cam_hi" / f"image_cam_hi_{max(0, step - 1):02d}.png"
            hi_wrist = run_dir / "images_wrist_hi" / f"image_wrist_hi_{step:02d}.png"
            if hi_cur.exists():
                cur = hi_cur
            if hi_prev.exists():
                prev = hi_prev
            if hi_wrist.exists():
                wrist = hi_wrist
        if not cur.exists() or not wrist.exists():
            continue
        image_paths = [
            _resize(prev, size, tmpdir, "prev"),
            _resize(cur, size, tmpdir, "cur"),
            _resize(wrist, size, tmpdir, "wrist"),
        ]
        st = public_state(states, step)
        st.update({
            "current_chunk": chunk_idx,
            "first_heuristic_stop_chunk": summary.get("first_heuristic_stop_chunk"),
            "first_libero_done_chunk": summary.get("first_libero_done_chunk"),
        })
        prompt = PROMPT.format(
            target_object=target_object,
            task_language=task_language,
            state_json=json.dumps(st, ensure_ascii=False, indent=2),
        )
        t0 = time.perf_counter()
        text = _infer(model, processor, image_paths, prompt, max_new_tokens)
        torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        parsed = _parse_identity(text)
        rows.append({
            "run": run_dir.name,
            "target_object": target_object,
            "chunk_idx": chunk_idx,
            "step_idx": step,
            "image_size": size,
            "latency_s": latency,
            "identity": parsed,
            "output": text,
            "image_paths": [str(p) for p in (prev, cur, wrist)],
            "heuristic_stop_now": (states[step].get("result") or {}).get("heuristic_stop_now"),
            "libero_terminated": states[step].get("libero_terminated"),
        })
    return {
        "run": run_dir.name,
        "target_object": target_object,
        "first_heuristic_stop_chunk": summary.get("first_heuristic_stop_chunk"),
        "first_libero_done_chunk": summary.get("first_libero_done_chunk"),
        "rows": rows,
    }


def _summarize(results: list[dict[str, Any]], sizes: list[int]) -> dict[str, Any]:
    rows = [row for item in results for row in item["rows"]]
    by_size = {}
    for size in sizes:
        rs = [r for r in rows if r["image_size"] == size]
        lat = [r["latency_s"] for r in rs]
        by_size[str(size)] = {
            "queries": len(rs),
            "matches_yes": sum(1 for r in rs if r["identity"]["object_in_or_near_gripper_matches_target"] == "YES"),
            "matches_uncertain": sum(1 for r in rs if r["identity"]["object_in_or_near_gripper_matches_target"] == "UNCERTAIN"),
            "wrong_high_conf_yes": sum(1 for r in rs if r["identity"]["wrong_object_high_confidence"] == "YES"),
            "too_blurry_yes": sum(1 for r in rs if r["identity"]["too_blurry_or_occluded_to_identify"] == "YES"),
            "latency_p50_s": statistics.median(lat) if lat else None,
            "latency_avg_s": statistics.mean(lat) if lat else None,
        }
    return {"rows": len(rows), "by_size": by_size}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--runs-root", default="/mnt/public/nieyi/code/libero/qwen_monitor/pick_continuation_20260801")
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--sizes", default="224,336,448,672,896")
    ap.add_argument("--chunks", default="", help="Optional comma-separated chunk list used for every run")
    ap.add_argument("--prefer-hi", action="store_true", help="Use saved 1024x1024 high-res artifacts when available")
    ap.add_argument("--max-new-tokens", type=int, default=150)
    ap.add_argument("--max-runs", type=int, default=0)
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    forced_chunks = [int(x) for x in args.chunks.split(",") if x.strip()] or None
    _run_one_size.prefer_hi = args.prefer_hi

    torch.cuda.empty_cache()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    torch.cuda.synchronize()
    run_dirs = _load_run_dirs(Path(args.runs_root), args.max_runs)
    all_results = []
    with tempfile.TemporaryDirectory(prefix="qwen_identity_sweep_") as td:
        tmpdir = Path(td)
        for size in sizes:
            print(f"[identity-sweep] size={size}", flush=True)
            processor = AutoProcessor.from_pretrained(
                args.model_path,
                min_pixels=size * size,
                max_pixels=size * size,
            )
            for run_dir in run_dirs:
                print(f"  {run_dir.name}", flush=True)
                result = _run_one_size(run_dir, size, model, processor, tmpdir, args.max_new_tokens, forced_chunks)
                result["image_size"] = size
                all_results.append(result)
    out = {
        "model_path": args.model_path,
        "runs_root": args.runs_root,
        "sizes": sizes,
        "forced_chunks": forced_chunks,
        "prefer_hi": args.prefer_hi,
        "summary": _summarize(all_results, sizes),
        "results": all_results,
    }
    Path(args.output_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
