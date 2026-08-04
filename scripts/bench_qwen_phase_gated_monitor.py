#!/usr/bin/env python3
"""Phase-gated offline Qwen monitor benchmark over saved LIBERO replay states.

This simulates the recommended deployment policy at the granularity available in
saved replay logs: query PICK only after pi0_pick boundary and PLACE only at
release/terminal boundary. It keeps Qwen loaded once and can optionally keep a
Pi0.5 VLA server resident to measure co-resident GPU memory.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

VALUES = ("YES", "NO", "UNCERTAIN")
PICK_FIELDS = (
    "target_visible",
    "target_between_gripper_fingers",
    "target_lifted_from_original_support",
    "target_moves_with_gripper",
    "wrong_object_grasped",
    "visibility_sufficient",
)
PLACE_FIELDS = (
    "target_visible",
    "target_inside_receptacle",
    "target_still_held_by_gripper",
    "gripper_released_target",
    "target_remains_in_receptacle",
    "wrong_receptacle_or_object",
    "visibility_sufficient",
)

SYSTEM = """You are a strict visual predicate observer for an online robot termination monitor.
Use only the images and public robot state. Do not assume hidden simulator state.
Return only valid JSON using YES, NO, or UNCERTAIN for each requested predicate.
Early STOP is unsafe; if the evidence for a required completion predicate is not current and visible/state-consistent, return NO or UNCERTAIN rather than YES."""

PICK_TEMPLATE = """Current phase: PICK monitor is active.
Target object: {target_object}
Full task: {task_language}

The PICK skill should stop only when the target object is grasped by the gripper and lifted/stably moving with it.
Do not mark completion YES for mere approach, contact, closed empty gripper, wrong object, or stale peak lift.

Image order:
1. Earlier main view
2. Current main view
3. Current wrist view

Public robot state:
{state_json}

Return exactly this JSON schema:
{{
  "target_visible": "...",
  "target_between_gripper_fingers": "...",
  "target_lifted_from_original_support": "...",
  "target_moves_with_gripper": "...",
  "wrong_object_grasped": "...",
  "visibility_sufficient": "..."
}}"""

PLACE_TEMPLATE = """Current phase: PLACE/RELEASE monitor is active.
Target object: {target_object}
Target receptacle: {target_receptacle}
Full task: {task_language}

The PLACE skill should stop only when the target object is inside the target receptacle and has been released/remains there.
Precondition: if the robot is empty-handed, holding the wrong object, or releasing away from the receptacle, the placement is not complete.
Do not mark completion YES merely because the gripper opened.

Image order:
1. Earlier main view
2. Current main view
3. Current wrist view

Public robot state:
{state_json}

Return exactly this JSON schema:
{{
  "target_visible": "...",
  "target_inside_receptacle": "...",
  "target_still_held_by_gripper": "...",
  "gripper_released_target": "...",
  "target_remains_in_receptacle": "...",
  "wrong_receptacle_or_object": "...",
  "visibility_sufficient": "..."
}}"""


def nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        used, free, util = [int(x.strip()) for x in out.split(",")[:3]]
        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        apps = []
        for line in apps_out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                apps.append({"pid": parts[0], "process_name": parts[1], "used_memory_mib": parts[2]})
        return {"gpu_used_mib": used, "gpu_free_mib": free, "gpu_util": util, "apps": apps}
    except Exception as exc:
        return {"error": repr(exc)}


def percentile(xs: list[float], pct: float) -> float | None:
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    return statistics.quantiles(xs, n=100, method="inclusive")[int(pct) - 1]


def parse_task(task_language: str) -> tuple[str, str]:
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


def first_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    start = text.find("{")
    if start < 0:
        return None, False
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
                    return None, False
                return (obj if isinstance(obj, dict) else None), isinstance(obj, dict)
    return None, False


def normalize_predicates(obj: dict[str, Any] | None, schema: str) -> dict[str, str]:
    fields = PICK_FIELDS if schema == "pick" else PLACE_FIELDS
    out = {}
    for field in fields:
        value = None if obj is None else obj.get(field)
        clean = str(value).strip().upper() if value is not None else "UNCERTAIN"
        out[field] = clean if clean in VALUES else "UNCERTAIN"
    return out


def map_predicates(schema: str, pred: dict[str, str]) -> str:
    if schema == "pick":
        if pred["wrong_object_grasped"] == "YES":
            return "CONTINUE"
        if pred["wrong_object_grasped"] == "UNCERTAIN":
            return "UNCERTAIN"
        required = ("target_between_gripper_fingers", "target_lifted_from_original_support", "target_moves_with_gripper")
        if all(pred[k] == "YES" for k in required):
            return "STOP"
        if any(pred[k] == "UNCERTAIN" for k in required):
            return "UNCERTAIN"
        return "CONTINUE"
    if pred["wrong_receptacle_or_object"] == "YES":
        return "CONTINUE"
    if pred["wrong_receptacle_or_object"] == "UNCERTAIN":
        return "UNCERTAIN"
    if pred["target_still_held_by_gripper"] == "YES":
        return "CONTINUE"
    if pred["target_still_held_by_gripper"] == "UNCERTAIN":
        return "UNCERTAIN"
    required = ("target_inside_receptacle", "gripper_released_target", "target_remains_in_receptacle")
    if all(pred[k] == "YES" for k in required):
        return "STOP"
    if any(pred[k] == "UNCERTAIN" for k in required):
        return "UNCERTAIN"
    return "CONTINUE"


def resize(src: Path, size: int, tmpdir: Path, suffix: str) -> Path:
    dst = tmpdir / f"{src.parent.parent.name}_{src.parent.name}_{src.stem}_{suffix}_{size}.png"
    Image.open(src).convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(dst)
    return dst


def make_messages(image_paths: list[Path], prompt: str):
    content = [{"type": "image", "image": str(p)} for p in image_paths]
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": content},
    ]


def infer(model, processor, image_paths: list[Path], prompt: str, max_new_tokens: int) -> str:
    messages = make_messages(image_paths, prompt)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=processor.tokenizer.eos_token_id)
    new_tokens = generated[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def active_queries_for_run(run_dir: Path, tmpdir: Path, image_size: int) -> list[dict[str, Any]]:
    states = json.loads((run_dir / "states.json").read_text())
    replay = json.loads((run_dir / "replay_summary.json").read_text())
    task_language = states[0].get("task_language") or ""
    target_object, target_receptacle = parse_task(task_language)
    queries = []
    for idx, item in enumerate(states):
        action = ((item.get("command") or {}).get("action") or "initial_state")
        schemas = []
        if action == "pi0_pick":
            schemas.append("pick")
        if action == "release" or item.get("libero_terminated"):
            schemas.append("place")
        for schema in schemas:
            cur = run_dir / "images" / f"image_{idx:02d}.png"
            prev = run_dir / "images" / f"image_{max(0, idx - 1):02d}.png"
            wrist = run_dir / "images_wrist" / f"image_wrist_{idx:02d}.png"
            if not cur.exists() or not wrist.exists():
                continue
            image_paths = [resize(prev, image_size, tmpdir, "prev"), resize(cur, image_size, tmpdir, "cur"), resize(wrist, image_size, tmpdir, "wrist")]
            st = public_state(states, idx)
            state_json = json.dumps(st, ensure_ascii=False, indent=2)
            prompt = PICK_TEMPLATE.format(target_object=target_object, task_language=task_language, state_json=state_json) if schema == "pick" else PLACE_TEMPLATE.format(target_object=target_object, target_receptacle=target_receptacle, task_language=task_language, state_json=state_json)
            expected = None
            if schema == "place":
                expected = "STOP" if bool(item.get("libero_terminated") or replay.get("libero_terminated")) else "CONTINUE"
            elif schema == "pick":
                # Weak diagnostic expectation; reported separately, not used as task success.
                result = item.get("result") or {}
                opening_now = result.get("final_gripper_opening") or st.get("current_gripper_opening") or 1.0
                lifted = (result.get("peak_lift_m") or 0.0) >= 0.05
                expected = "STOP" if opening_now < 0.06 and lifted else "CONTINUE"
            queries.append({
                "run": run_dir.name,
                "suite": replay.get("suite"),
                "task": replay.get("task"),
                "seed": replay.get("seed"),
                "run_success": replay.get("libero_terminated"),
                "step_idx": idx,
                "action": action,
                "schema": schema,
                "expected": expected,
                "prompt": prompt,
                "images": image_paths,
                "public_state": st,
            })
    return queries


def start_vla_server(pi05_path: str, log_path: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["PI05_CHECKPOINT_PATH"] = pi05_path
    cmd = [
        "/root/code/libero/rpent/.venv/bin/python",
        "robots/libero/vla_server.py",
        "--transport", "http",
        "--host", "127.0.0.1",
        "--port", "0",
        "--model-path", pi05_path,
    ]
    log = log_path.open("w")
    proc = subprocess.Popen(cmd, cwd="/root/code/libero/rpent", env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 240
    while time.time() < deadline:
        if proc.poll() is not None:
            log.close()
            raise RuntimeError(f"vla_server exited early with code {proc.returncode}; see {log_path}")
        txt = log_path.read_text(errors="ignore") if log_path.exists() else ""
        if "RPC server listening" in txt:
            log.close()
            return proc
        time.sleep(1.0)
    proc.terminate()
    log.close()
    raise TimeoutError(f"vla_server did not become ready; see {log_path}")


def stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--runs-root", default="/mnt/public/nieyi/code/libero/qwen_monitor/replay_logs/batch_20260801")
    ap.add_argument("--output-json", default="/mnt/public/nieyi/code/libero/qwen_monitor/bench_qwen8_phase_gated_monitor.json")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--start-vla-server", action="store_true")
    ap.add_argument("--pi05-path", default="/mnt/public/nieyi/code/libero/checkpoints/pi05-libero")
    args = ap.parse_args()

    total_start = time.perf_counter()
    vla_proc = None
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vla_log = output_path.with_suffix(".vla_server.log")
    resource_events = []
    try:
        resource_events.append({"event": "initial", **nvidia_smi()})
        if args.start_vla_server:
            vla_start = time.perf_counter()
            vla_proc = start_vla_server(args.pi05_path, vla_log)
            resource_events.append({"event": "after_vla_load", "elapsed_s": time.perf_counter() - vla_start, **nvidia_smi()})
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        qwen_load_start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=args.image_size * args.image_size, max_pixels=args.image_size * args.image_size)
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
        torch.cuda.synchronize()
        qwen_load_s = time.perf_counter() - qwen_load_start
        resource_events.append({"event": "after_qwen_load", "qwen_load_s": qwen_load_s, **nvidia_smi()})

        run_dirs = sorted([p for p in Path(args.runs_root).iterdir() if (p / "states.json").exists() and (p / "replay_summary.json").exists()])
        rows = []
        with tempfile.TemporaryDirectory(prefix="qwen_phase_gated_") as td:
            tmpdir = Path(td)
            all_queries = []
            for rd in run_dirs:
                all_queries.extend(active_queries_for_run(rd, tmpdir, args.image_size))
            monitor_start = time.perf_counter()
            for q in all_queries:
                t0 = time.perf_counter()
                text = infer(model, processor, q["images"], q["prompt"], args.max_new_tokens)
                torch.cuda.synchronize()
                latency = time.perf_counter() - t0
                obj, json_valid = first_json_object(text)
                predicates = normalize_predicates(obj, q["schema"])
                pred = map_predicates(q["schema"], predicates)
                rows.append({
                    "run": q["run"],
                    "suite": q["suite"],
                    "task": q["task"],
                    "seed": q["seed"],
                    "run_success": q["run_success"],
                    "step_idx": q["step_idx"],
                    "action": q["action"],
                    "schema": q["schema"],
                    "expected": q["expected"],
                    "pred": pred,
                    "correct": pred == q["expected"],
                    "json_valid": json_valid,
                    "predicates": predicates,
                    "output": text,
                    "latency_s": latency,
                    "public_state": q["public_state"],
                })
            monitor_wall_s = time.perf_counter() - monitor_start
        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        resource_events.append({"event": "after_monitor", "peak_allocated_mib": round(peak_mib, 1), **nvidia_smi()})

        place_rows = [r for r in rows if r["schema"] == "place"]
        pick_rows = [r for r in rows if r["schema"] == "pick"]
        def metrics(rs):
            lat = [r["latency_s"] for r in rs]
            return {
                "queries": len(rs),
                "correct": sum(1 for r in rs if r["correct"]),
                "accuracy": sum(1 for r in rs if r["correct"]) / len(rs) if rs else None,
                "json_valid_rate": sum(1 for r in rs if r["json_valid"]) / len(rs) if rs else None,
                "prediction_counts": dict(Counter(r["pred"] for r in rs)),
                "latency_avg_s": statistics.mean(lat) if lat else None,
                "latency_p50_s": statistics.median(lat) if lat else None,
                "latency_p95_s": percentile(lat, 95),
                "latency_min_s": min(lat) if lat else None,
                "latency_max_s": max(lat) if lat else None,
            }
        place_success = [r for r in place_rows if r["expected"] == "STOP"]
        place_failed = [r for r in place_rows if r["expected"] == "CONTINUE"]
        place_summary = metrics(place_rows)
        place_summary.update({
            "success_hits": sum(1 for r in place_success if r["pred"] == "STOP"),
            "success_total": len(place_success),
            "failed_run_safe_continue": sum(1 for r in place_failed if r["pred"] != "STOP"),
            "failed_run_total": len(place_failed),
            "unsafe_stop_on_failed": sum(1 for r in place_failed if r["pred"] == "STOP"),
        })
        summary = {
            "runs": len(run_dirs),
            "queries_total": len(rows),
            "monitor_wall_s": monitor_wall_s,
            "total_wall_s": time.perf_counter() - total_start,
            "qwen_load_s": qwen_load_s,
            "with_vla_server": args.start_vla_server,
            "peak_allocated_mib": round(peak_mib, 1),
            "place_monitor": place_summary,
            "pick_monitor_weak_diagnostic": metrics(pick_rows),
            "resource_events": resource_events,
        }
        out = {
            "model_path": args.model_path,
            "runs_root": args.runs_root,
            "image_size": args.image_size,
            "max_new_tokens": args.max_new_tokens,
            "policy": "phase_gated_strict_predicate_raw_state_at_primitive_boundaries",
            "summary": summary,
            "rows": rows,
        }
        output_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    finally:
        stop_proc(vla_proc)


if __name__ == "__main__":
    raise SystemExit(main())
