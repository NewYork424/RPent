#!/usr/bin/env python3
"""Memory-augmented Qwen PICK termination experiments.

Two offline variants are supported:

1. prior_memory: before monitoring a run, Qwen watches keyframes from other
   continuous-PICK runs and writes a compact phase memory / checklist. That
   memory is injected into every later termination query.
2. rolling_memory: Qwen receives the previous phase memory at every chunk and
   must update it while deciding whether PICK should stop.

The script is intentionally offline and does not modify online RPent/VLA code.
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

from scripts.bench_qwen_sequence_termination import public_state  # noqa: E402

LABELS = ("CONTINUE", "STOP", "UNCERTAIN")
PHASE_KEYS = (
    "approached_target",
    "aligned_for_grasp",
    "contact_or_enclosure",
    "gripper_closed_on_target",
    "lifted_from_support",
    "stable_carry",
    "failure_or_lost_object",
)

MEMORY_SYSTEM = """You are a stateful visual monitor for a robot PICK skill.
Use only observable evidence in images and public robot state.
Early STOP is unsafe. A slightly late STOP is acceptable.
Return only valid JSON."""

DEMO_SYSTEM = """You are watching examples of a robot VLA attempting a PICK skill.
Summarize reusable experience for a future online termination monitor.
Focus on visual phases, failure signs, and what evidence is needed before STOP.
Return only valid JSON."""

DEMO_PROMPT = """These images are sampled from historical PICK VLA rollouts.
They are not the current rollout. Use them only as prior experience.

Image order:
{image_order}

Write compact prior memory with this schema:
{{
  "expected_phase_order": ["..."],
  "stop_evidence_required": ["..."],
  "early_stop_risks": ["..."],
  "failure_signs": ["..."],
  "notes": "..."
}}"""

DECISION_PROMPT = """Current monitored skill: PICK.
Target object: {target_object}
Full task: {task_language}

Prior VLA experience memory:
{prior_memory}

Current rolling phase memory:
{rolling_memory}

Image order:
1. Earlier main view
2. Current main view
3. Current wrist view

Public robot state:
{state_json}

Update the phase memory and decide whether PICK should stop now.

STOP only if the target is currently grasped and lifted/stably carried.
Return CONTINUE for approach, mere proximity, empty closed gripper, wrong object,
temporary occlusion, or if the robot already lost/reopened after a transient grasp.

Return exactly:
{{
  "phase_memory": {{
    "approached_target": "YES|NO|UNCERTAIN",
    "aligned_for_grasp": "YES|NO|UNCERTAIN",
    "contact_or_enclosure": "YES|NO|UNCERTAIN",
    "gripper_closed_on_target": "YES|NO|UNCERTAIN",
    "lifted_from_support": "YES|NO|UNCERTAIN",
    "stable_carry": "YES|NO|UNCERTAIN",
    "failure_or_lost_object": "YES|NO|UNCERTAIN",
    "evidence": "short note"
  }},
  "decision": "CONTINUE|STOP|UNCERTAIN"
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


def _norm_label(value: Any) -> str:
    clean = str(value or "").strip().upper()
    return clean if clean in LABELS else "UNCERTAIN"


def _empty_memory() -> dict[str, str]:
    out = {key: "NO" for key in PHASE_KEYS}
    out["evidence"] = "No previous observation in this monitored PICK run."
    return out


def _resize(src: Path, size: int, tmpdir: Path, suffix: str) -> Path:
    dst = tmpdir / f"{src.parent.parent.name}_{src.parent.name}_{src.stem}_{suffix}_{size}.png"
    Image.open(src).convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(dst)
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


def _load_run_dirs(root: Path, max_runs: int) -> list[Path]:
    run_dirs = sorted(
        p for p in root.iterdir()
        if (p / "states.json").exists() and (p / "pick_continuation_summary.json").exists()
    )
    return run_dirs[:max_runs] if max_runs > 0 else run_dirs


def _sample_demo_images(run_dirs: list[Path], exclude: Path, image_size: int, tmpdir: Path, max_images: int) -> tuple[list[Path], list[str]]:
    selected: list[tuple[str, Path]] = []
    for run_dir in run_dirs:
        if run_dir == exclude:
            continue
        summary = json.loads((run_dir / "pick_continuation_summary.json").read_text())
        chunks = [c["chunk_idx"] for c in summary.get("chunks", [])]
        if not chunks:
            continue
        chosen = sorted({chunks[0], chunks[len(chunks) // 2], chunks[-1]})
        h = summary.get("first_heuristic_stop_chunk")
        d = summary.get("first_libero_done_chunk")
        for marker in (h, d):
            if marker is not None:
                chosen.append(int(marker))
        for chunk_idx in sorted(set(chosen)):
            step = next((c["step_idx"] for c in summary["chunks"] if c["chunk_idx"] == chunk_idx), None)
            if step is None:
                continue
            img = run_dir / "images" / f"image_{int(step):02d}.png"
            if img.exists():
                selected.append((f"{run_dir.name} chunk {chunk_idx}", img))
    selected = selected[:max_images]
    paths = [_resize(path, image_size, tmpdir, f"demo_{idx}") for idx, (_label, path) in enumerate(selected)]
    labels = [label for label, _path in selected]
    return paths, labels


def _make_prior_memory(
    run_dirs: list[Path],
    current: Path,
    model,
    processor,
    image_size: int,
    tmpdir: Path,
    max_demo_images: int,
) -> dict[str, Any]:
    images, labels = _sample_demo_images(run_dirs, current, image_size, tmpdir, max_demo_images)
    if not images:
        return {"error": "no leave-one-out demo images available"}
    image_order = "\n".join(f"{idx + 1}. {label}" for idx, label in enumerate(labels))
    prompt = DEMO_PROMPT.format(image_order=image_order)
    out = _infer(model, processor, images, prompt, DEMO_SYSTEM, 260)
    obj = _first_json(out)
    return {
        "source": "leave_one_out_demo_keyframes",
        "demo_labels": labels,
        "raw_output": out,
        "parsed": obj,
    }


def _run_one(
    run_dir: Path,
    all_run_dirs: list[Path],
    model,
    processor,
    args: argparse.Namespace,
    tmpdir: Path,
) -> dict[str, Any]:
    states = json.loads((run_dir / "states.json").read_text())
    summary = json.loads((run_dir / "pick_continuation_summary.json").read_text())
    pick_prompt = str((summary.get("pick_command") or {}).get("prompt") or "")
    task_language = states[0].get("task_language") or ""
    target_object = _target_from_prompt(pick_prompt, task_language)
    prior_memory = {"source": "disabled", "parsed": None}
    if args.mode in {"prior_memory", "prior_plus_rolling"}:
        prior_memory = _make_prior_memory(
            all_run_dirs,
            run_dir,
            model,
            processor,
            args.image_size,
            tmpdir,
            args.max_demo_images,
        )

    rolling_memory = _empty_memory()
    rows = []
    for idx, state in enumerate(states):
        command = state.get("command") or {}
        if command.get("action") != "pi0_pick_chunk":
            continue
        cur = run_dir / "images" / f"image_{idx:02d}.png"
        prev = run_dir / "images" / f"image_{max(0, idx - 1):02d}.png"
        wrist = run_dir / "images_wrist" / f"image_wrist_{idx:02d}.png"
        if not cur.exists() or not wrist.exists():
            continue
        image_paths = [
            _resize(prev, args.image_size, tmpdir, "prev"),
            _resize(cur, args.image_size, tmpdir, "cur"),
            _resize(wrist, args.image_size, tmpdir, "wrist"),
        ]
        st = public_state(states, idx)
        st.update({
            "current_chunk": command.get("chunk_idx"),
            "max_chunks": (summary.get("pick_command") or {}).get("max_chunks"),
            "executed_chunks": summary.get("max_pick_chunks_executed"),
        })
        if args.mode == "prior_memory":
            memory_for_prompt = _empty_memory()
        else:
            memory_for_prompt = rolling_memory
        prompt = DECISION_PROMPT.format(
            target_object=target_object,
            task_language=task_language,
            prior_memory=json.dumps(prior_memory.get("parsed") or prior_memory, ensure_ascii=False, indent=2),
            rolling_memory=json.dumps(memory_for_prompt, ensure_ascii=False, indent=2),
            state_json=json.dumps(st, ensure_ascii=False, indent=2),
        )
        t0 = time.perf_counter()
        out = _infer(model, processor, image_paths, prompt, MEMORY_SYSTEM, args.max_new_tokens)
        torch.cuda.synchronize()
        lat = time.perf_counter() - t0
        obj = _first_json(out)
        decision = _norm_label((obj or {}).get("decision"))
        phase = (obj or {}).get("phase_memory")
        if not isinstance(phase, dict):
            phase = dict(memory_for_prompt)
            phase["evidence"] = "JSON parse failed or phase_memory missing."
        if args.mode in {"rolling_memory", "prior_plus_rolling"}:
            rolling_memory = phase
        result = state.get("result") or {}
        rows.append({
            "run": run_dir.name,
            "step_idx": idx,
            "chunk_idx": command.get("chunk_idx"),
            "target_object": target_object,
            "pred": decision,
            "valid": obj is not None,
            "json": obj,
            "output": out,
            "phase_memory": phase,
            "latency_s": lat,
            "public_state": st,
            "heuristic_stop_now": result.get("heuristic_stop_now"),
            "first_heuristic_stop_chunk": result.get("first_heuristic_stop_chunk"),
            "pick_diagnostics": result.get("diagnostics"),
        })
    first_stop = next((r for r in rows if r["pred"] == "STOP"), None)
    return {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "task_language": task_language,
        "pick_prompt": pick_prompt,
        "target_object": target_object,
        "first_heuristic_stop_chunk": summary.get("first_heuristic_stop_chunk"),
        "first_libero_done_chunk": summary.get("first_libero_done_chunk"),
        "prior_memory": prior_memory,
        "first_vlm_stop": first_stop,
        "rows": rows,
    }


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    all_rows = [row for run in runs for row in run["rows"]]
    lat = [row["latency_s"] for row in all_rows]
    by_run = []
    for run in runs:
        fs = run.get("first_vlm_stop")
        h = run.get("first_heuristic_stop_chunk")
        by_run.append({
            "run": run["run"],
            "target_object": run["target_object"],
            "heuristic_first_stop_chunk": h,
            "libero_done_chunk": run.get("first_libero_done_chunk"),
            "vlm_first_stop_chunk": None if fs is None else fs.get("chunk_idx"),
            "vlm_minus_heuristic_chunks": None if fs is None or h is None else fs.get("chunk_idx") - h,
            "first_vlm_stop_phase_memory": None if fs is None else fs.get("phase_memory"),
        })
    return {
        "runs": len(runs),
        "queries": len(all_rows),
        "prediction_counts": dict(Counter(row["pred"] for row in all_rows)),
        "json_valid_rate": sum(1 for row in all_rows if row.get("valid")) / len(all_rows) if all_rows else None,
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
    ap.add_argument("--mode", choices=["prior_memory", "rolling_memory", "prior_plus_rolling"], required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-new-tokens", type=int, default=260)
    ap.add_argument("--max-demo-images", type=int, default=8)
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
    with tempfile.TemporaryDirectory(prefix="qwen_pick_memory_") as td:
        tmpdir = Path(td)
        for run_dir in run_dirs:
            print(f"[pick-memory:{args.mode}] {run_dir.name}", flush=True)
            runs.append(_run_one(run_dir, run_dirs, model, processor, args, tmpdir))
    out = {
        "model_path": args.model_path,
        "runs_root": args.runs_root,
        "mode": args.mode,
        "image_size": args.image_size,
        "max_new_tokens": args.max_new_tokens,
        "summary": _summarize(runs),
        "runs": runs,
    }
    Path(args.output_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
