#!/usr/bin/env python3
"""Reference/crop-assisted program-memory PICK monitor.

This tests three deployment ideas without changing the online robot code:
- build target appearance memory before PICK starts;
- add local wrist/main crops to the VLM input;
- optionally include the next chunk as an "inspection proxy" upper bound.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench_qwen_pick_state_memory import (  # noqa: E402
    _empty_memory,
    _first_json,
    _kinematics,
    _load_run_dirs,
    _normalize_obs,
    _target_from_prompt,
    _update_memory,
)
from scripts.bench_qwen_sequence_termination import public_state  # noqa: E402

SYSTEM = """You are a visual observer for a robot PICK skill.
Use target appearance memory, image crops, and public robot state.
Do not decide STOP. Only report current observable predicates.
Return only valid JSON."""

REFERENCE_SYSTEM = """You build target appearance memory before a PICK skill.
Use the target name and the reference images. Return only valid JSON."""

REFERENCE_PROMPT = """Target object: {target_object}
Full task: {task_language}

These images are captured before monitoring the PICK skill:
1. Reference main view
2. Reference wrist view

Describe the target appearance and useful visual cues for later tracking.
If the target is not clearly visible, say so. Return exactly:
{{
  "target_visible_in_reference": "YES|NO|UNCERTAIN",
  "target_appearance": "short description",
  "distinguishing_features": ["..."],
  "reference_location_hint": "short note",
  "tracking_cautions": ["..."]
}}"""

OBS_PROMPT = """Current monitored skill: PICK.
Target object: {target_object}
Full task: {task_language}

Target appearance memory from before PICK:
{reference_memory}

Program memory before this observation:
{memory_json}

Image order:
1. Reference main view before PICK
2. Earlier main view
3. Current main view
4. Current main center crop
5. Current wrist view
6. Current wrist center crop
{inspection_order}

Public robot state:
{state_json}

Evaluate the CURRENT observation. If inspection-proxy images are present, use
them only as a stand-in for "pause and take another view"; this is not a normal
online frame.

Report target identity conservatively: if the object is too blurred/occluded to
identify but motion is continuous with a prior target grasp, use UNCERTAIN
rather than calling it a wrong object.

Return exactly:
{{
  "target_visible": "YES|NO|UNCERTAIN",
  "target_enclosed_by_gripper": "YES|NO|UNCERTAIN",
  "gripper_closed_on_target": "YES|NO|UNCERTAIN",
  "target_lifted_from_support": "YES|NO|UNCERTAIN",
  "target_stable_carry": "YES|NO|UNCERTAIN",
  "wrong_object_or_empty_grasp": "YES|NO|UNCERTAIN",
  "target_lost_after_grasp": "YES|NO|UNCERTAIN",
  "visibility_sufficient": "YES|NO|UNCERTAIN",
  "evidence": "short current-frame evidence"
}}"""


def _resize(src: Path, size: int, tmpdir: Path, suffix: str) -> Path:
    dst = tmpdir / f"{src.parent.parent.name}_{src.parent.name}_{src.stem}_{suffix}_{size}.png"
    Image.open(src).convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(dst)
    return dst


def _center_crop(src: Path, size: int, tmpdir: Path, suffix: str, frac: float = 0.62) -> Path:
    img = Image.open(src).convert("RGB")
    w, h = img.size
    side = max(32, int(min(w, h) * frac))
    left = (w - side) // 2
    top = (h - side) // 2
    crop = img.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BICUBIC)
    dst = tmpdir / f"{src.parent.parent.name}_{src.parent.name}_{src.stem}_{suffix}_crop_{size}.png"
    crop.save(dst)
    return dst


def _messages(image_paths: list[Path], prompt: str, system: str) -> list[dict[str, Any]]:
    content = [{"type": "image", "image": str(path)} for path in image_paths]
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": content},
    ]


def _infer(model, processor, image_paths: list[Path], prompt: str, system: str, max_new_tokens: int) -> str:
    messages = _messages(image_paths, prompt, system)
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


def _chunk_step(summary: dict[str, Any], chunk_idx: int) -> int | None:
    return next((int(c["step_idx"]) for c in summary.get("chunks", []) if int(c["chunk_idx"]) == int(chunk_idx)), None)


def _build_reference_memory(run_dir: Path, states: list[dict[str, Any]], summary: dict[str, Any], target_object: str, task_language: str, model, processor, image_size: int, tmpdir: Path) -> dict[str, Any]:
    first_chunk = summary["chunks"][0]["chunk_idx"]
    first_step = _chunk_step(summary, first_chunk)
    ref_step = max(0, int(first_step or 1) - 1)
    main = run_dir / "images" / f"image_{ref_step:02d}.png"
    wrist = run_dir / "images_wrist" / f"image_wrist_{ref_step:02d}.png"
    if not main.exists():
        main = run_dir / "images" / "image_00.png"
    if not wrist.exists():
        wrist = main
    images = [_resize(main, image_size, tmpdir, "ref_main"), _resize(wrist, image_size, tmpdir, "ref_wrist")]
    prompt = REFERENCE_PROMPT.format(target_object=target_object, task_language=task_language)
    text = _infer(model, processor, images, prompt, REFERENCE_SYSTEM, 180)
    return {
        "ref_step": ref_step,
        "main": str(main),
        "wrist": str(wrist),
        "raw_output": text,
        "parsed": _first_json(text),
    }


def _run_one(run_dir: Path, model, processor, args: argparse.Namespace, tmpdir: Path) -> dict[str, Any]:
    states = json.loads((run_dir / "states.json").read_text())
    summary = json.loads((run_dir / "pick_continuation_summary.json").read_text())
    pick_prompt = str((summary.get("pick_command") or {}).get("prompt") or "")
    task_language = states[0].get("task_language") or ""
    target_object = _target_from_prompt(pick_prompt, task_language)
    reference = _build_reference_memory(run_dir, states, summary, target_object, task_language, model, processor, args.image_size, tmpdir)
    ref_main = Path(reference["main"])
    memory = _empty_memory()
    first_stop = None
    rows = []
    for idx, state in enumerate(states):
        command = state.get("command") or {}
        if command.get("action") != "pi0_pick_chunk":
            continue
        chunk_idx = int(command.get("chunk_idx"))
        cur = run_dir / "images" / f"image_{idx:02d}.png"
        prev = run_dir / "images" / f"image_{max(0, idx - 1):02d}.png"
        wrist = run_dir / "images_wrist" / f"image_wrist_{idx:02d}.png"
        if not cur.exists() or not wrist.exists():
            continue
        image_paths = [
            _resize(ref_main, args.image_size, tmpdir, "ref_main_obs"),
            _resize(prev, args.image_size, tmpdir, "prev"),
            _resize(cur, args.image_size, tmpdir, "cur"),
            _center_crop(cur, args.image_size, tmpdir, "cur_main"),
            _resize(wrist, args.image_size, tmpdir, "wrist"),
            _center_crop(wrist, args.image_size, tmpdir, "wrist"),
        ]
        inspection_order = ""
        if args.inspection_proxy:
            next_step = _chunk_step(summary, chunk_idx + 1)
            if next_step is not None:
                next_main = run_dir / "images" / f"image_{next_step:02d}.png"
                next_wrist = run_dir / "images_wrist" / f"image_wrist_{next_step:02d}.png"
                if next_main.exists() and next_wrist.exists():
                    image_paths.extend([
                        _resize(next_main, args.image_size, tmpdir, "inspect_main"),
                        _center_crop(next_wrist, args.image_size, tmpdir, "inspect_wrist"),
                    ])
                    inspection_order = "7. Inspection-proxy next main view\n8. Inspection-proxy next wrist center crop"
        st = public_state(states, idx)
        st.update({
            "current_chunk": chunk_idx,
            "executed_chunks": summary.get("max_pick_chunks_executed"),
            "original_pick_max_chunks": (summary.get("pick_command") or {}).get("max_chunks"),
        })
        prompt = OBS_PROMPT.format(
            target_object=target_object,
            task_language=task_language,
            reference_memory=json.dumps(reference.get("parsed") or reference, ensure_ascii=False, indent=2),
            memory_json=json.dumps(memory, ensure_ascii=False, indent=2),
            inspection_order=inspection_order,
            state_json=json.dumps(st, ensure_ascii=False, indent=2),
        )
        t0 = time.perf_counter()
        text = _infer(model, processor, image_paths, prompt, SYSTEM, args.max_new_tokens)
        torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        obs = _normalize_obs(_first_json(text))
        result = state.get("result") or {}
        kin = _kinematics(result, st)
        memory, decision = _update_memory(memory, obs, kin, chunk_idx, args.k_stop)
        if decision == "STOP" and first_stop is None:
            first_stop = {
                "chunk_idx": chunk_idx,
                "step_idx": idx,
                "memory": dict(memory),
                "observation": obs,
                "kinematics": kin,
                "output": text,
            }
        rows.append({
            "run": run_dir.name,
            "step_idx": idx,
            "chunk_idx": chunk_idx,
            "target_object": target_object,
            "pred": decision,
            "observation": obs,
            "kinematics": kin,
            "memory": dict(memory),
            "latency_s": latency,
            "output": text,
            "heuristic_stop_now": result.get("heuristic_stop_now"),
            "libero_terminated": state.get("libero_terminated"),
        })
    return {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "target_object": target_object,
        "task_language": task_language,
        "pick_prompt": pick_prompt,
        "first_heuristic_stop_chunk": summary.get("first_heuristic_stop_chunk"),
        "first_libero_done_chunk": summary.get("first_libero_done_chunk"),
        "reference_memory": reference,
        "first_vlm_stop": first_stop,
        "rows": rows,
    }


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    all_rows = [r for run in runs for r in run["rows"]]
    lat = [r["latency_s"] for r in all_rows]
    by_run = []
    pred_counts = Counter(r["pred"] for r in all_rows)
    for run in runs:
        fs = run.get("first_vlm_stop")
        h = run.get("first_heuristic_stop_chunk")
        by_run.append({
            "run": run["run"],
            "target_object": run["target_object"],
            "heuristic_first_stop_chunk": h,
            "libero_done_chunk": run.get("first_libero_done_chunk"),
            "vlm_first_stop_chunk": None if fs is None else fs["chunk_idx"],
            "vlm_minus_heuristic_chunks": None if fs is None or h is None else fs["chunk_idx"] - h,
            "first_stop_memory": None if fs is None else fs.get("memory"),
        })
    return {
        "runs": len(runs),
        "queries": len(all_rows),
        "prediction_counts": dict(pred_counts),
        "latency_avg_s": statistics.mean(lat) if lat else None,
        "latency_p50_s": statistics.median(lat) if lat else None,
        "latency_max_s": max(lat) if lat else None,
        "by_run": by_run,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--runs-root", default="/mnt/public/nieyi/code/libero/qwen_monitor/pick_continuation_20260801")
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-new-tokens", type=int, default=190)
    ap.add_argument("--k-stop", type=int, default=2)
    ap.add_argument("--inspection-proxy", action="store_true")
    ap.add_argument("--max-runs", type=int, default=0)
    args = ap.parse_args()

    torch.cuda.empty_cache()
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        min_pixels=args.image_size * args.image_size,
        max_pixels=args.image_size * args.image_size,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    torch.cuda.synchronize()

    run_dirs = _load_run_dirs(Path(args.runs_root), args.max_runs)
    runs = []
    with tempfile.TemporaryDirectory(prefix="qwen_pick_ref_memory_") as td:
        tmpdir = Path(td)
        for run_dir in run_dirs:
            print(f"[pick-reference-memory] {run_dir.name}", flush=True)
            runs.append(_run_one(run_dir, model, processor, args, tmpdir))
    out = {
        "model_path": args.model_path,
        "runs_root": args.runs_root,
        "inspection_proxy": args.inspection_proxy,
        "image_size": args.image_size,
        "k_stop": args.k_stop,
        "summary": _summarize(runs),
        "runs": runs,
    }
    Path(args.output_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
