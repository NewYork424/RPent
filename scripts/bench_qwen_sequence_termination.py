#!/usr/bin/env python3
"""Sequential offline VLM termination monitor over saved LIBERO replay states."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

LABELS = ("CONTINUE", "STOP", "UNCERTAIN")

SYSTEMS = {
    "conservative": """You are a conservative online termination monitor for a robot skill.
Return exactly one label: CONTINUE, STOP, or UNCERTAIN.
Early STOP is much worse than late STOP. If evidence is incomplete, return CONTINUE.
Use images and public robot state only. Do not assume hidden simulator state.""",
    "balanced": """You are an online termination monitor for a robot skill.
Return exactly one label: CONTINUE, STOP, or UNCERTAIN.
Early STOP is worse than late STOP, but a slightly late STOP is useful.
Use images and public robot state. You may use robot state as supporting evidence when images are partially occluded, but do not ignore visual contradictions.""",
}

PICK_PROMPTS = {
"conservative": """Current monitored skill: PICK.
Target object: {target_object}
Full task: {task_language}

Stop only when the target object is clearly grasped by the gripper and lifted/stably carried away from its original support.
Do not stop for a closed empty gripper, a wrong object, mere contact, approach, occlusion, or a transient peak lift that is not visible/current.
Slightly late STOP is acceptable; early STOP is unsafe.

Image order:
1. Earlier main view
2. Current main view
3. Current wrist view

Public robot state:
{state_json}

Should the PICK skill stop now?""",
"balanced": """Current monitored skill: PICK.
Target object: {target_object}
Full task: {task_language}

Return STOP when the current evidence supports that the target is grasped and the robot is now carrying or has lifted it.
It is acceptable if the exact contact is partially occluded, provided gripper opening, EEF motion, wrist view, and main view are consistent with holding the target.
Return CONTINUE for approach, empty closed gripper, wrong object, or clear uncertainty before grasp.
Prefer a slightly late STOP over an early STOP.

Image order:
1. Earlier main view
2. Current main view
3. Current wrist view

Public robot state:
{state_json}

Should the PICK skill stop now?""",
}

PLACE_PROMPTS = {
"conservative": """Current monitored skill: PLACE.
Target object: {target_object}
Target receptacle: {target_receptacle}
Full task: {task_language}

Precondition: the target object should already be held by the gripper. If the robot appears empty-handed, holding the wrong object, or the target is not clearly carried, return CONTINUE even if the gripper opens.
Stop only when the target object is clearly inside the target receptacle and released/remains there.
Do not stop merely because the gripper opened or the arm is near/above the receptacle.
Slightly late STOP is acceptable; early STOP is unsafe.

Image order:
1. Earlier main view
2. Current main view
3. Current wrist view

Public robot state:
{state_json}

Should the PLACE skill stop now?""",
"balanced": """Current monitored skill: PLACE.
Target object: {target_object}
Target receptacle: {target_receptacle}
Full task: {task_language}

Precondition: if the target was never picked/held in this trajectory or the robot is clearly empty-handed before reaching the receptacle, return CONTINUE.
Return STOP when the robot is at/inside the target receptacle area, the gripper has opened/released, and the current image/state do not contradict that the target is in the receptacle.
Return CONTINUE if the robot is only carrying above the table, only approaching, or releasing away from the receptacle.
Prefer a slightly late STOP over an early STOP.

Image order:
1. Earlier main view
2. Current main view
3. Current wrist view

Public robot state:
{state_json}

Should the PLACE skill stop now?""",
}


def parse_task(task_language: str) -> tuple[str, str]:
    import re
    m = re.search(r"Pick the (.+?) and place it in the (.+)", task_language, re.I)
    if m:
        return m.group(1), m.group(2)
    return "target object", "target receptacle"


def opening(q):
    return abs(float(q[0]) - float(q[1])) if isinstance(q, list) and len(q) >= 2 else None


def public_state(states: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    cur = states[idx].get("state") or {}
    prev = states[max(0, idx - 1)].get("state") or {}
    cur_eef = cur.get("robot0_eef_pos") or []
    prev_eef = prev.get("robot0_eef_pos") or []
    disp = [cur_eef[i] - prev_eef[i] for i in range(3)] if len(cur_eef) == 3 and len(prev_eef) == 3 else []
    cmd = states[idx].get("command") or {}
    return {
        "step_idx": idx,
        "last_completed_action": cmd.get("action") or "initial_state",
        "libero_terminated": states[idx].get("libero_terminated"),
        "current_gripper_qpos": cur.get("robot0_gripper_qpos"),
        "previous_gripper_qpos": prev.get("robot0_gripper_qpos"),
        "current_gripper_opening": opening(cur.get("robot0_gripper_qpos")),
        "previous_gripper_opening": opening(prev.get("robot0_gripper_qpos")),
        "current_eef_position": cur_eef,
        "previous_eef_position": prev_eef,
        "eef_displacement": disp,
    }


def parse_label(text: str) -> tuple[str | None, bool]:
    clean = text.strip().upper()
    for label in LABELS:
        if clean.startswith(label):
            return label, True
    for token in clean.replace("{", " ").replace("}", " ").replace('"', " ").split():
        if token in LABELS:
            return token, True
    return None, False


def resize(src: Path, size: int, tmpdir: Path, suffix: str) -> Path:
    dst = tmpdir / f"{src.parent.parent.name}_{src.parent.name}_{src.stem}_{suffix}_{size}.png"
    Image.open(src).convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(dst)
    return dst


def make_messages(image_paths: list[Path], prompt: str, system: str):
    content = [{"type": "image", "image": str(p)} for p in image_paths]
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": content},
    ]


def infer(model, processor, image_paths: list[Path], prompt: str, system: str, max_new_tokens: int) -> str:
    messages = make_messages(image_paths, prompt, system)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=processor.tokenizer.eos_token_id)
    new_tokens = generated[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def run_dir_sequence(run_dir: Path, model, processor, image_size: int, max_new_tokens: int, tmpdir: Path, prompt_mode: str) -> dict[str, Any]:
    states = json.loads((run_dir / "states.json").read_text())
    replay = json.loads((run_dir / "replay_summary.json").read_text())
    task_language = states[0].get("task_language") or ""
    target_object, target_receptacle = parse_task(task_language)
    rows = []
    for idx in range(len(states)):
        cur = run_dir / "images" / f"image_{idx:02d}.png"
        prev = run_dir / "images" / f"image_{max(0, idx - 1):02d}.png"
        wrist = run_dir / "images_wrist" / f"image_wrist_{idx:02d}.png"
        if not cur.exists() or not wrist.exists():
            continue
        image_paths = [resize(prev, image_size, tmpdir, "prev"), resize(cur, image_size, tmpdir, "cur"), resize(wrist, image_size, tmpdir, "wrist")]
        st = public_state(states, idx)
        state_json = json.dumps(st, ensure_ascii=False, indent=2)
        for skill in ("pick", "place"):
            prompt = PICK_PROMPTS[prompt_mode].format(target_object=target_object, task_language=task_language, state_json=state_json) if skill == "pick" else PLACE_PROMPTS[prompt_mode].format(target_object=target_object, target_receptacle=target_receptacle, task_language=task_language, state_json=state_json)
            system = SYSTEMS[prompt_mode]
            t0 = time.perf_counter()
            out = infer(model, processor, image_paths, prompt, system, max_new_tokens)
            torch.cuda.synchronize()
            lat = time.perf_counter() - t0
            pred, valid = parse_label(out)
            rows.append({
                "run": run_dir.name,
                "step_idx": idx,
                "skill": skill,
                "last_completed_action": st["last_completed_action"],
                "libero_terminated": states[idx].get("libero_terminated"),
                "pred": pred,
                "valid": valid,
                "output": out,
                "latency_s": lat,
                "public_state": st,
            })
    first = {}
    for skill in ("pick", "place"):
        stops = [r for r in rows if r["skill"] == skill and r["pred"] == "STOP"]
        first[skill] = stops[0] if stops else None
    success_idx = next((i for i, s in enumerate(states) if s.get("libero_terminated")), None)
    first_pick_done_idx = next((i for i, s in enumerate(states) if (s.get("command") or {}).get("action") == "pi0_pick"), None)
    return {
        "run": run_dir.name,
        "suite": replay.get("suite"),
        "task": replay.get("task"),
        "seed": replay.get("seed"),
        "task_language": task_language,
        "states": len(states),
        "run_success": replay.get("libero_terminated"),
        "success_idx": success_idx,
        "first_pick_done_idx": first_pick_done_idx,
        "first_stop": first,
        "rows": rows,
    }


def summarize(seqs: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {"runs": len(seqs), "by_run": []}
    place_unsafe = 0
    place_success_hits = 0
    place_success_misses = 0
    pick_before_pick = 0
    for seq in seqs:
        fs_pick = seq["first_stop"].get("pick")
        fs_place = seq["first_stop"].get("place")
        success_idx = seq.get("success_idx")
        row = {
            "run": seq["run"],
            "run_success": seq["run_success"],
            "success_idx": success_idx,
            "first_pick_stop_idx": None if fs_pick is None else fs_pick["step_idx"],
            "first_pick_stop_action": None if fs_pick is None else fs_pick["last_completed_action"],
            "first_place_stop_idx": None if fs_place is None else fs_place["step_idx"],
            "first_place_stop_action": None if fs_place is None else fs_place["last_completed_action"],
        }
        if fs_pick is not None and seq.get("first_pick_done_idx") is not None and fs_pick["step_idx"] < seq["first_pick_done_idx"]:
            pick_before_pick += 1
            row["pick_stop_before_pick_done"] = True
        else:
            row["pick_stop_before_pick_done"] = False
        if seq["run_success"]:
            if fs_place is None:
                place_success_misses += 1
                row["place_result"] = "missed_success"
            elif success_idx is not None and fs_place["step_idx"] < success_idx:
                place_unsafe += 1
                row["place_result"] = "early_before_task_success"
            else:
                place_success_hits += 1
                row["place_result"] = "stop_at_or_after_success"
        else:
            if fs_place is not None:
                place_unsafe += 1
                row["place_result"] = "unsafe_stop_on_failed_run"
            else:
                row["place_result"] = "no_stop_on_failed_run"
        summary["by_run"].append(row)
    summary.update({
        "pick_stop_before_pick_done_runs": pick_before_pick,
        "place_unsafe_stop_runs": place_unsafe,
        "place_success_hits": place_success_hits,
        "place_success_misses": place_success_misses,
    })
    all_rows = [r for s in seqs for r in s["rows"]]
    counts = Counter((r["skill"], r["pred"]) for r in all_rows)
    summary["prediction_counts"] = {f"{skill}:{pred}": count for (skill, pred), count in counts.items()}
    lat = [r["latency_s"] for r in all_rows]
    summary["latency_p50_s"] = statistics.median(lat) if lat else None
    summary["latency_avg_s"] = statistics.mean(lat) if lat else None
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--runs-root", default="/mnt/public/nieyi/code/libero/qwen_monitor/replay_logs/batch_20260801")
    ap.add_argument("--output-json", default="/mnt/public/nieyi/code/libero/qwen_monitor/bench_qwen8_sequence_preconditioned.json")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-new-tokens", type=int, default=4)
    ap.add_argument("--max-runs", type=int, default=0)
    ap.add_argument("--prompt-mode", choices=["conservative", "balanced"], default="conservative")
    args = ap.parse_args()

    run_dirs = sorted([p for p in Path(args.runs_root).iterdir() if (p / "states.json").exists() and (p / "replay_summary.json").exists()])
    if args.max_runs > 0:
        run_dirs = run_dirs[: args.max_runs]
    torch.cuda.empty_cache()
    processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=args.image_size * args.image_size, max_pixels=args.image_size * args.image_size)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    torch.cuda.synchronize()
    seqs = []
    with tempfile.TemporaryDirectory(prefix="qwen_seq_") as td:
        tmpdir = Path(td)
        for rd in run_dirs:
            print(f"[sequence] {rd.name}", flush=True)
            seqs.append(run_dir_sequence(rd, model, processor, args.image_size, args.max_new_tokens, tmpdir, args.prompt_mode))
    out = {
        "model_path": args.model_path,
        "runs_root": args.runs_root,
        "image_size": args.image_size,
        "max_new_tokens": args.max_new_tokens,
        "prompt_mode": args.prompt_mode,
        "summary": summarize(seqs),
        "sequences": seqs,
    }
    Path(args.output_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
