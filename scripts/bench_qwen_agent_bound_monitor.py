#!/usr/bin/env python3
"""Agent-bound Qwen monitor handshake for continuous Pi0.5 PICK chunks.

This is an offline integration harness for the intended runtime protocol:

Agent -> Monitor:
  primitive intent, agent-bound target identity/crop contract, public state,
  and images.

Monitor -> Agent:
  visual predicates, state-machine memory, and CONTINUE/STOP/UNCERTAIN.

The monitor intentionally does not decide whether the bound object is the
canonical task object. Agent grounding errors are outside the monitor scope.
"""
from __future__ import annotations

import argparse
import json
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
    _first_json,
    _kinematics,
    _load_run_dirs,
    _resize,
    _target_from_prompt,
)
from scripts.bench_qwen_sequence_termination import public_state  # noqa: E402

VALUES = ("YES", "NO", "UNCERTAIN")
OBS_FIELDS = (
    "bound_object_enclosed_by_gripper",
    "gripper_closed_on_bound_object",
    "bound_object_lifted_from_support",
    "bound_object_stable_carry",
    "empty_grasp_or_lost_object",
    "visibility_sufficient",
)

SYSTEM = """You are a small visual monitor for a robot primitive.
You are NOT the task planner and NOT the target-identity judge.
The large agent owns task understanding and object identity binding.
Your job is only to inspect whether the currently bound primitive has visually
completed, using the images and public robot state.
Return only valid JSON."""

PROMPT = """Agent-to-monitor request:
{request_json}

Image order:
1. Earlier main view
2. Current main view
3. Current wrist view

Important responsibility boundary:
- Assume the large agent's target binding is authoritative.
- Do NOT decide whether the bound object is the correct task object.
- Do NOT output failure just because the visible object looks unlike the noun in
  the task language.
- Only report current-frame evidence: whether the object currently interacted with by the gripper is
  enclosed, closed on, lifted, and carried with the gripper now.
- If the gripper is visibly empty, reopened after grasp, or the held object was
  dropped, report empty_grasp_or_lost_object=YES.

Evaluate the CURRENT observation only. Do not decide whether enough consecutive frames have passed; program memory handles that. Early STOP is unsafe; slightly late STOP is acceptable.

Return exactly:
{{
  "bound_object_enclosed_by_gripper": "YES|NO|UNCERTAIN",
  "gripper_closed_on_bound_object": "YES|NO|UNCERTAIN",
  "bound_object_lifted_from_support": "YES|NO|UNCERTAIN",
  "bound_object_stable_carry": "YES|NO|UNCERTAIN",
  "empty_grasp_or_lost_object": "YES|NO|UNCERTAIN",
  "visibility_sufficient": "YES|NO|UNCERTAIN",
  "evidence": "short current-frame evidence that does not re-identify task correctness"
}}"""


def _norm(value: Any) -> str:
    clean = str(value or "").strip().upper()
    return clean if clean in VALUES else "UNCERTAIN"


def _normalize_obs(obj: dict[str, Any] | None) -> dict[str, Any]:
    out = {field: _norm(None if obj is None else obj.get(field)) for field in OBS_FIELDS}
    out["evidence"] = "" if obj is None else str(obj.get("evidence") or "")
    return out


def _empty_memory() -> dict[str, Any]:
    return {
        "phase": "APPROACH",
        "ever_contacted_bound_object": False,
        "ever_gripper_closed_on_bound_object": False,
        "ever_lifted_bound_object": False,
        "consecutive_stable_carry_frames": 0,
        "lost_after_grasp": False,
        "last_safe_stop_candidate_chunk": None,
        "last_evidence": "",
    }


def _update_memory(memory: dict[str, Any], obs: dict[str, Any], kin: dict[str, Any], chunk_idx: int, k_stop: int) -> tuple[dict[str, Any], str]:
    mem = dict(memory)
    visual_contact = obs["bound_object_enclosed_by_gripper"] == "YES" or obs["gripper_closed_on_bound_object"] == "YES"
    visual_closed = obs["gripper_closed_on_bound_object"] == "YES"
    visual_lift = obs["bound_object_lifted_from_support"] == "YES"
    visual_stable = obs["bound_object_stable_carry"] == "YES"
    lost_or_empty = obs["empty_grasp_or_lost_object"] == "YES"

    if visual_contact:
        mem["ever_contacted_bound_object"] = True
    if visual_closed and kin["closed_by_state"]:
        mem["ever_gripper_closed_on_bound_object"] = True
    if visual_lift and kin["lifted_by_state"]:
        mem["ever_lifted_bound_object"] = True
    if mem["ever_contacted_bound_object"] and lost_or_empty:
        mem["lost_after_grasp"] = True

    lift_confirmed = visual_lift or (visual_contact and kin["descent_done"] and kin["lifted_by_state"])
    stable_confirmed = visual_stable or (visual_contact and visual_closed and lift_confirmed)
    stable_now = (
        visual_contact
        and visual_closed
        and kin["closed_by_state"]
        and lift_confirmed
        and kin["lifted_by_state"]
        and stable_confirmed
        and obs["visibility_sufficient"] == "YES"
        and not lost_or_empty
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
    elif mem["ever_lifted_bound_object"]:
        mem["phase"] = "LIFTING"
    elif mem["ever_gripper_closed_on_bound_object"]:
        mem["phase"] = "GRASPING"
    elif mem["ever_contacted_bound_object"]:
        mem["phase"] = "CONTACT"
    else:
        mem["phase"] = "APPROACH"
    mem["last_evidence"] = obs.get("evidence") or ""

    decision = "STOP" if mem["phase"] == "CARRY_CONFIRMED" and mem["consecutive_stable_carry_frames"] >= k_stop else "CONTINUE"
    return mem, decision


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


def _agent_request(
    *,
    run_dir: Path,
    state: dict[str, Any],
    summary: dict[str, Any],
    task_language: str,
    pick_prompt: str,
    target_object: str,
    memory: dict[str, Any],
    public: dict[str, Any],
    chunk_idx: int,
) -> dict[str, Any]:
    object_names = (state.get("state") or {}).get("object_names") or []
    return {
        "protocol": "agent_bound_monitor_v1",
        "run": run_dir.name,
        "primitive": {
            "type": "PICK",
            "instruction": pick_prompt,
            "chunk_idx": chunk_idx,
            "executed_chunks": summary.get("max_pick_chunks_executed"),
            "original_pick_max_chunks": (summary.get("pick_command") or {}).get("max_chunks"),
        },
        "task_context": {
            "task_language": task_language,
            "object_names": object_names,
        },
        "target_binding": {
            "owner": "large_agent",
            "binding_policy": "authoritative_for_monitor",
            "bound_name_hint": target_object,
            "monitor_must_not_reidentify_task_correctness": True,
            "description": (
                "The bound object is whatever object the large agent/VLA is currently "
                "attempting to pick under this primitive. The monitor judges primitive "
                "completion for that bound object only."
            ),
        },
        "success_contract": {
            "stop_when": [
                "gripper visually encloses the bound object",
                "public gripper state is closed on the bound object",
                "bound object is lifted from its support",
                "bound object is stably carried for K consecutive monitor frames",
            ],
            "k_consecutive_stable_frames_owned_by_program_memory": memory.get("required_k_stop"),
            "monitor_should_not_apply_k_itself": True,
            "early_stop_is_unsafe": True,
            "slightly_late_stop_is_acceptable": True,
        },
        "monitor_memory_before": memory,
        "public_robot_state": public,
    }


def _run_one(run_dir: Path, model, processor, args: argparse.Namespace, tmpdir: Path) -> dict[str, Any]:
    states = json.loads((run_dir / "states.json").read_text())
    summary = json.loads((run_dir / "pick_continuation_summary.json").read_text())
    pick_prompt = str((summary.get("pick_command") or {}).get("prompt") or "")
    task_language = states[0].get("task_language") or ""
    target_object = _target_from_prompt(pick_prompt, task_language)
    memory = _empty_memory()
    memory["required_k_stop"] = args.k_stop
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
            _resize(prev, args.image_size, tmpdir, "prev"),
            _resize(cur, args.image_size, tmpdir, "cur"),
            _resize(wrist, args.image_size, tmpdir, "wrist"),
        ]
        st = public_state(states, idx)
        st.update({
            "current_chunk": chunk_idx,
            "executed_chunks": summary.get("max_pick_chunks_executed"),
            "original_pick_max_chunks": (summary.get("pick_command") or {}).get("max_chunks"),
        })
        request = _agent_request(
            run_dir=run_dir,
            state=state,
            summary=summary,
            task_language=task_language,
            pick_prompt=pick_prompt,
            target_object=target_object,
            memory=memory,
            public=st,
            chunk_idx=chunk_idx,
        )
        prompt = PROMPT.format(request_json=json.dumps(request, ensure_ascii=False, indent=2))
        t0 = time.perf_counter()
        text = _infer(model, processor, image_paths, prompt, args.max_new_tokens)
        torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        obs = _normalize_obs(_first_json(text))
        kin = _kinematics(state.get("result") or {}, st)
        memory_after, decision = _update_memory(memory, obs, kin, chunk_idx, args.k_stop)
        response = {
            "protocol": "agent_bound_monitor_v1",
            "decision": decision,
            "predicates": obs,
            "state_memory": memory_after,
            "confidence": "high" if obs["visibility_sufficient"] == "YES" else "low",
            "suggested_next_check": "continue_polling" if decision == "CONTINUE" else "stop_current_pick",
        }
        if decision == "STOP" and first_stop is None:
            first_stop = {
                "chunk_idx": chunk_idx,
                "step_idx": idx,
                "monitor_to_agent": response,
                "raw_output": text,
            }
        rows.append({
            "run": run_dir.name,
            "step_idx": idx,
            "chunk_idx": chunk_idx,
            "agent_to_monitor": request,
            "monitor_to_agent": response,
            "observation": obs,
            "kinematics": kin,
            "pred": decision,
            "latency_s": latency,
            "raw_output": text,
            "heuristic_stop_now": (state.get("result") or {}).get("heuristic_stop_now"),
            "libero_terminated": state.get("libero_terminated"),
        })
        memory = memory_after

    return {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "task_language": task_language,
        "pick_prompt": pick_prompt,
        "agent_bound_name_hint": target_object,
        "first_heuristic_stop_chunk": summary.get("first_heuristic_stop_chunk"),
        "first_libero_done_chunk": summary.get("first_libero_done_chunk"),
        "first_monitor_stop": first_stop,
        "rows": rows,
    }


def _completion_window(run: dict[str, Any]) -> tuple[int | None, int | None, str]:
    event = run.get("first_heuristic_stop_chunk")
    source = "heuristic"
    if event is None:
        event = run.get("first_libero_done_chunk")
        source = "libero_done" if event is not None else "none"
    if event is None:
        return None, None, source
    end = int(event)
    if source == "heuristic":
        true_chunks = sorted(
            int(r["chunk_idx"]) for r in run["rows"]
            if r.get("heuristic_stop_now") is True and int(r["chunk_idx"]) >= int(event)
        )
        for c in true_chunks:
            if c == end + 1:
                end = c
            elif c > end + 1:
                break
    return int(event), end, source


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    all_rows = [row for run in runs for row in run["rows"]]
    lat = [row["latency_s"] for row in all_rows]
    by_run = []
    status_counts: Counter[str] = Counter()
    for run in runs:
        event, end, source = _completion_window(run)
        fs = run.get("first_monitor_stop")
        first = None if fs is None else int(fs["chunk_idx"])
        if event is None:
            status = "EXCLUDED_NO_AGENT_COMPLETION"
        elif first is None:
            status = "MISS"
        elif first < event:
            status = "EARLY_STOP"
        elif first <= end:
            status = "SUCCESS_WINDOW"
        else:
            status = "LATE_STOP"
        status_counts[status] += 1
        by_run.append({
            "run": run["run"],
            "agent_bound_name_hint": run["agent_bound_name_hint"],
            "agent_completion_chunk": event,
            "completion_source": source,
            "safe_window": None if event is None else [event, end],
            "first_monitor_stop_chunk": first,
            "status": status,
        })
    denom = sum(1 for item in by_run if item["agent_completion_chunk"] is not None)
    window_success = sum(1 for item in by_run if item["status"] == "SUCCESS_WINDOW")
    exact_success = sum(
        1 for item in by_run
        if item["agent_completion_chunk"] is not None
        and item["first_monitor_stop_chunk"] == item["agent_completion_chunk"]
    )
    return {
        "runs": len(runs),
        "queries": len(all_rows),
        "prediction_counts": dict(Counter(row["pred"] for row in all_rows)),
        "latency_avg_s": statistics.mean(lat) if lat else None,
        "latency_p50_s": statistics.median(lat) if lat else None,
        "latency_max_s": max(lat) if lat else None,
        "exact_success_runs": exact_success,
        "exact_success_rate": None if denom == 0 else exact_success / denom,
        "window_success_runs": window_success,
        "window_success_rate": None if denom == 0 else window_success / denom,
        "status_counts": dict(status_counts),
        "by_run": by_run,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--runs-root", default="/mnt/public/nieyi/code/libero/qwen_monitor/pick_continuation_20260801")
    ap.add_argument("--output-json", default="/mnt/public/nieyi/code/libero/qwen_monitor/bench_qwen8_agent_bound_monitor.json")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-new-tokens", type=int, default=180)
    ap.add_argument("--k-stop", type=int, default=2)
    ap.add_argument("--max-runs", type=int, default=0)
    ap.add_argument("--attn-implementation", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        min_pixels=args.image_size * args.image_size,
        max_pixels=args.image_size * args.image_size,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=args.attn_implementation,
    )

    run_dirs = _load_run_dirs(Path(args.runs_root), args.max_runs)
    runs = []
    with tempfile.TemporaryDirectory(prefix="qwen_agent_bound_monitor_") as td:
        tmpdir = Path(td)
        for run_dir in run_dirs:
            print(f"[agent-bound-monitor] {run_dir.name}", flush=True)
            runs.append(_run_one(run_dir, model, processor, args, tmpdir))

    out = {
        "model_path": args.model_path,
        "runs_root": args.runs_root,
        "image_size": args.image_size,
        "max_new_tokens": args.max_new_tokens,
        "k_stop": args.k_stop,
        "summary": _summarize(runs),
        "runs": runs,
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
