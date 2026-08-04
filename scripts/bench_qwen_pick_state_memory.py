#!/usr/bin/env python3
"""Programmatic state-memory monitor for continuous Pi0.5 PICK chunks.

Qwen only emits current visual predicates. Python owns the persistent memory
and the STOP rule, so a single overconfident VLM frame cannot directly stop the
skill.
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

VALUES = ("YES", "NO", "UNCERTAIN")
FIELDS = (
    "target_visible",
    "target_enclosed_by_gripper",
    "gripper_closed_on_target",
    "target_lifted_from_support",
    "target_stable_carry",
    "wrong_object_or_empty_grasp",
    "target_lost_after_grasp",
    "visibility_sufficient",
)

SYSTEM = """You are a visual observer for a robot PICK skill.
Use only the images and public robot state provided in this request.
Do not decide STOP. Only report current observable predicates.
Return only valid JSON."""

PROMPT = """Current monitored skill: PICK.
Target object: {target_object}
Full task: {task_language}

Program memory before this observation:
{memory_json}

Image order:
1. Earlier main view
2. Current main view
3. Current wrist view

Public robot state:
{state_json}

Evaluate the CURRENT observation only. Do not infer success from future steps.
Use YES only when evidence is clear. Use NO when visibly false. Use UNCERTAIN
when the target/contact is occluded or ambiguous.

Definitions:
- target_enclosed_by_gripper: target appears between/enclosed by the fingers.
- gripper_closed_on_target: gripper is closed and appears to close on the target, not empty space.
- target_lifted_from_support: target is visibly off its support surface now.
- target_stable_carry: target appears carried with the gripper now, not merely touched or transiently lifted.
- wrong_object_or_empty_grasp: gripper appears empty or holding the wrong object.
- target_lost_after_grasp: after prior memory shows grasp/lift, current view indicates target is lost, dropped, or gripper reopened empty.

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


def _normalize_obs(obj: dict[str, Any] | None) -> dict[str, Any]:
    out = {field: _norm(None if obj is None else obj.get(field)) for field in FIELDS}
    out["evidence"] = "" if obj is None else str(obj.get("evidence") or "")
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


def _empty_memory() -> dict[str, Any]:
    return {
        "phase": "APPROACH",
        "ever_contacted_target": False,
        "ever_gripper_closed_near_target": False,
        "ever_lifted": False,
        "consecutive_stable_carry_frames": 0,
        "lost_after_grasp": False,
        "last_safe_stop_candidate_chunk": None,
        "last_evidence": "",
    }


def _kinematics(row_result: dict[str, Any], public: dict[str, Any]) -> dict[str, Any]:
    diag = row_result.get("diagnostics") or {}
    opening = public.get("current_gripper_opening")
    thresh = diag.get("gripper_closed_thresh")
    closed_by_state = bool(opening is not None and thresh is not None and float(opening) < float(thresh))
    lifted_by_state = bool(
        diag.get("ascended") is True
        or float(diag.get("post_min_ascent_m") or 0.0) >= float(diag.get("lift_thresh") or 0.05)
    )
    return {
        "closed_by_state": closed_by_state,
        "lifted_by_state": lifted_by_state,
        "descent_done": bool(diag.get("descent_done")),
        "ascended": bool(diag.get("ascended")),
        "current_gripper_opening": opening,
        "gripper_closed_thresh": thresh,
        "post_min_ascent_m": diag.get("post_min_ascent_m"),
    }


def _update_memory(memory: dict[str, Any], obs: dict[str, Any], kin: dict[str, Any], chunk_idx: int, k_stop: int) -> tuple[dict[str, Any], str]:
    mem = dict(memory)
    visual_contact = obs["target_enclosed_by_gripper"] == "YES" or obs["gripper_closed_on_target"] == "YES"
    visual_lift = obs["target_lifted_from_support"] == "YES"
    visual_stable = obs["target_stable_carry"] == "YES"
    wrong_or_lost = obs["wrong_object_or_empty_grasp"] == "YES" or obs["target_lost_after_grasp"] == "YES"

    if visual_contact:
        mem["ever_contacted_target"] = True
    if obs["gripper_closed_on_target"] == "YES" and kin["closed_by_state"]:
        mem["ever_gripper_closed_near_target"] = True
    if visual_lift and kin["lifted_by_state"]:
        mem["ever_lifted"] = True
    if mem["ever_contacted_target"] and wrong_or_lost:
        mem["lost_after_grasp"] = True

    stable_now = (
        visual_contact
        and obs["gripper_closed_on_target"] == "YES"
        and kin["closed_by_state"]
        and visual_lift
        and kin["lifted_by_state"]
        and visual_stable
        and obs["visibility_sufficient"] == "YES"
        and not wrong_or_lost
        and not mem["lost_after_grasp"]
    )
    if stable_now:
        mem["consecutive_stable_carry_frames"] = int(mem.get("consecutive_stable_carry_frames") or 0) + 1
        mem["last_safe_stop_candidate_chunk"] = chunk_idx
    else:
        mem["consecutive_stable_carry_frames"] = 0

    if mem["lost_after_grasp"]:
        mem["phase"] = "LOST_OR_UNSAFE"
    elif mem["consecutive_stable_carry_frames"] >= k_stop:
        mem["phase"] = "CARRY_CONFIRMED"
    elif mem["ever_lifted"]:
        mem["phase"] = "LIFTING"
    elif mem["ever_gripper_closed_near_target"]:
        mem["phase"] = "GRASPING"
    elif mem["ever_contacted_target"]:
        mem["phase"] = "CONTACT"
    else:
        mem["phase"] = "APPROACH"
    mem["last_evidence"] = obs.get("evidence") or ""

    decision = "STOP" if mem["consecutive_stable_carry_frames"] >= k_stop and mem["phase"] == "CARRY_CONFIRMED" else "CONTINUE"
    return mem, decision


def _load_run_dirs(root: Path, max_runs: int) -> list[Path]:
    run_dirs = sorted(
        p for p in root.iterdir()
        if (p / "states.json").exists() and (p / "pick_continuation_summary.json").exists()
    )
    return run_dirs[:max_runs] if max_runs > 0 else run_dirs


def _run_one(
    run_dir: Path,
    model,
    processor,
    image_size: int,
    max_new_tokens: int,
    tmpdir: Path,
    k_values: list[int],
) -> dict[str, Any]:
    states = json.loads((run_dir / "states.json").read_text())
    summary = json.loads((run_dir / "pick_continuation_summary.json").read_text())
    pick_prompt = str((summary.get("pick_command") or {}).get("prompt") or "")
    task_language = states[0].get("task_language") or ""
    target_object = _target_from_prompt(pick_prompt, task_language)
    memories = {k: _empty_memory() for k in k_values}
    first_stop = {k: None for k in k_values}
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
            _resize(prev, image_size, tmpdir, "prev"),
            _resize(cur, image_size, tmpdir, "cur"),
            _resize(wrist, image_size, tmpdir, "wrist"),
        ]
        st = public_state(states, idx)
        st.update({
            "current_chunk": command.get("chunk_idx"),
            "executed_chunks": summary.get("max_pick_chunks_executed"),
            "original_pick_max_chunks": (summary.get("pick_command") or {}).get("max_chunks"),
        })
        prompt = PROMPT.format(
            target_object=target_object,
            task_language=task_language,
            memory_json=json.dumps(memories[max(k_values)], ensure_ascii=False, indent=2),
            state_json=json.dumps(st, ensure_ascii=False, indent=2),
        )
        t0 = time.perf_counter()
        text = _infer(model, processor, image_paths, prompt, max_new_tokens)
        torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        obs = _normalize_obs(_first_json(text))
        result = state.get("result") or {}
        kin = _kinematics(result, st)
        decisions = {}
        memory_after = {}
        for k in k_values:
            memories[k], decision = _update_memory(memories[k], obs, kin, int(command.get("chunk_idx")), k)
            decisions[str(k)] = decision
            memory_after[str(k)] = dict(memories[k])
            if decision == "STOP" and first_stop[k] is None:
                first_stop[k] = {
                    "chunk_idx": command.get("chunk_idx"),
                    "step_idx": idx,
                    "memory": dict(memories[k]),
                    "observation": obs,
                    "kinematics": kin,
                    "output": text,
                }
        rows.append({
            "run": run_dir.name,
            "step_idx": idx,
            "chunk_idx": command.get("chunk_idx"),
            "target_object": target_object,
            "observation": obs,
            "kinematics": kin,
            "decisions_by_k": decisions,
            "memory_by_k": memory_after,
            "latency_s": latency,
            "output": text,
            "heuristic_stop_now": result.get("heuristic_stop_now"),
            "first_heuristic_stop_chunk": result.get("first_heuristic_stop_chunk"),
            "libero_terminated": state.get("libero_terminated"),
        })
    return {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "task_language": task_language,
        "pick_prompt": pick_prompt,
        "target_object": target_object,
        "first_heuristic_stop_chunk": summary.get("first_heuristic_stop_chunk"),
        "first_libero_done_chunk": summary.get("first_libero_done_chunk"),
        "first_stop_by_k": {str(k): first_stop[k] for k in k_values},
        "rows": rows,
    }


def _summarize(runs: list[dict[str, Any]], k_values: list[int]) -> dict[str, Any]:
    all_rows = [row for run in runs for row in run["rows"]]
    lat = [row["latency_s"] for row in all_rows]
    by_k = {}
    for k in k_values:
        rows = []
        pred_counts = Counter()
        for run in runs:
            fs = run["first_stop_by_k"].get(str(k))
            h = run.get("first_heuristic_stop_chunk")
            for row in run["rows"]:
                pred_counts[row["decisions_by_k"][str(k)]] += 1
            rows.append({
                "run": run["run"],
                "target_object": run["target_object"],
                "heuristic_first_stop_chunk": h,
                "libero_done_chunk": run.get("first_libero_done_chunk"),
                "vlm_state_machine_first_stop_chunk": None if fs is None else fs.get("chunk_idx"),
                "vlm_minus_heuristic_chunks": None if fs is None or h is None else fs.get("chunk_idx") - h,
                "first_stop_memory": None if fs is None else fs.get("memory"),
            })
        by_k[str(k)] = {"prediction_counts": dict(pred_counts), "by_run": rows}
    return {
        "runs": len(runs),
        "queries": len(all_rows),
        "latency_avg_s": statistics.mean(lat) if lat else None,
        "latency_p50_s": statistics.median(lat) if lat else None,
        "latency_max_s": max(lat) if lat else None,
        "by_k": by_k,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--runs-root", default="/mnt/public/nieyi/code/libero/qwen_monitor/pick_continuation_20260801")
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-new-tokens", type=int, default=180)
    ap.add_argument("--k-values", default="1,2,3")
    ap.add_argument("--max-runs", type=int, default=0)
    args = ap.parse_args()
    k_values = sorted({int(x) for x in args.k_values.split(",") if x.strip()})
    if not k_values:
        raise ValueError("--k-values cannot be empty")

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
    with tempfile.TemporaryDirectory(prefix="qwen_pick_state_memory_") as td:
        tmpdir = Path(td)
        for run_dir in run_dirs:
            print(f"[pick-state-memory] {run_dir.name}", flush=True)
            runs.append(_run_one(run_dir, model, processor, args.image_size, args.max_new_tokens, tmpdir, k_values))
    out = {
        "model_path": args.model_path,
        "runs_root": args.runs_root,
        "image_size": args.image_size,
        "max_new_tokens": args.max_new_tokens,
        "k_values": k_values,
        "summary": _summarize(runs, k_values),
        "runs": runs,
    }
    Path(args.output_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
