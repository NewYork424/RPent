#!/usr/bin/env python3
"""Collect offline termination samples from saved LIBERO rollout artifacts.

Modes:
- video_bucket: legacy 70-sample smoke set from action videos.
- boundary_from_run: chunk-boundary samples with main earlier/current, wrist current,
  public proprioception, semantic proprioception, and label-only predicate hints.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import av
from PIL import Image


def _decode_video(path: Path) -> list[Image.Image]:
    frames: list[Image.Image] = []
    with av.open(str(path)) as container:
        for frame in container.decode(container.streams.video[0]):
            frames.append(frame.to_image().convert("RGB"))
    return frames


def _pick_even(frames: list[Image.Image], start: float, end: float, count: int) -> list[Image.Image]:
    if not frames:
        return []
    lo = max(0, min(len(frames) - 1, int(len(frames) * start)))
    hi = max(lo + 1, min(len(frames), int(len(frames) * end)))
    window = frames[lo:hi] or frames
    if len(window) >= count:
        idxs = [round(i * (len(window) - 1) / max(1, count - 1)) for i in range(count)]
        return [window[i].copy() for i in idxs]
    out = []
    while len(out) < count:
        out.extend([im.copy() for im in window])
    return out[:count]


def _parse_task(task_language: str) -> tuple[str, str]:
    m = re.search(r"Pick the (.+?) and place it in the (.+)", task_language, re.I)
    if m:
        return m.group(1), m.group(2)
    return "target object", "target receptacle"


def _opening(qpos: list[float] | None) -> float | None:
    if not isinstance(qpos, list) or len(qpos) < 2:
        return None
    return abs(float(qpos[0]) - float(qpos[1]))


def _public_state(states: list[dict[str, Any]], idx: int, primitive: str, max_chunks: int | None) -> dict[str, Any]:
    cur = states[idx]["state"]
    prev = states[max(0, idx - 1)]["state"]
    cur_eef = cur.get("robot0_eef_pos") or []
    prev_eef = prev.get("robot0_eef_pos") or []
    disp = [cur_eef[i] - prev_eef[i] for i in range(3)] if len(cur_eef) == 3 and len(prev_eef) == 3 else []
    return {
        "current_gripper_qpos": cur.get("robot0_gripper_qpos"),
        "previous_gripper_qpos": prev.get("robot0_gripper_qpos"),
        "current_gripper_opening": _opening(cur.get("robot0_gripper_qpos")),
        "previous_gripper_opening": _opening(prev.get("robot0_gripper_qpos")),
        "current_eef_position": cur_eef,
        "previous_eef_position": prev_eef,
        "eef_displacement": disp,
        "current_primitive": primitive,
        "current_chunk": idx,
        "executed_chunks": idx,
        "max_chunks": max_chunks,
    }


def _semantic_state(raw: dict[str, Any]) -> dict[str, Any]:
    open_now = raw.get("current_gripper_opening")
    open_prev = raw.get("previous_gripper_opening")
    if open_now is None:
        gripper = "UNKNOWN"
    elif open_prev is not None and open_now < open_prev - 0.006:
        gripper = "CLOSING"
    elif open_prev is not None and open_now > open_prev + 0.006:
        gripper = "OPENING"
    elif open_now < 0.045:
        gripper = "CLOSED"
    elif open_now > 0.065:
        gripper = "OPEN"
    else:
        gripper = "UNKNOWN"
    disp = raw.get("eef_displacement") or [0.0, 0.0, 0.0]
    dz = float(disp[2]) if len(disp) >= 3 else 0.0
    dxy = math.sqrt(float(disp[0]) ** 2 + float(disp[1]) ** 2) if len(disp) >= 2 else 0.0
    prim = str(raw.get("current_primitive") or "OTHER").upper()
    if "PICK" in prim:
        prim = "PICK"
    elif "PLACE" in prim or "RELEASE" in prim:
        prim = "PLACE"
    else:
        prim = "OTHER"
    return {
        "gripper_state": gripper,
        "eef_vertical_motion": "MOVED_UP" if dz > 0.015 else "MOVED_DOWN" if dz < -0.015 else "STABLE",
        "eef_horizontal_motion": "MOVED" if dxy > 0.02 else "STABLE",
        "current_primitive": prim,
        "chunk_progress": f"{raw.get('current_chunk')}/{raw.get('max_chunks')}",
    }


def _write_legacy_sample(out_root: Path, category: str, idx: int, image: Image.Image, label: str, task_language: str, primitive: str, target_object: str, target_receptacle: str, source: str) -> None:
    sample_dir = out_root / f"{category}_{idx:03d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    image.save(sample_dir / "main_after.png")
    meta = {
        "task_language": task_language,
        "primitive": primitive,
        "sample_category": category,
        "label": label,
        "label_source": "offline_manual_video_bucket",
        "target_object": target_object,
        "target_receptacle": target_receptacle,
        "source_video": source,
        "public_state": {},
        "privileged_label_info": {"note": "Legacy smoke sample bucketed from video; hidden state is not used in Qwen prompts."},
    }
    (sample_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def _legacy_video_bucket(run_dir: Path, out_root: Path, count: int) -> dict[str, Any]:
    states = json.loads((run_dir / "states.json").read_text())
    task_language = states[0]["task_language"]
    target_object, target_receptacle = _parse_task(task_language)
    distractor = "ketchup" if target_object != "ketchup" else "salad dressing"
    pick_frames = _decode_video(run_dir / "action_videos" / "step_02_pi0_pick.mp4")
    carry_frames = _decode_video(run_dir / "action_videos" / "step_03_move_to.mp4")
    release_frames = _decode_video(run_dir / "action_videos" / "step_04_release.mp4")
    buckets = [
        ("grasp_before", "CONTINUE", "pi0_pick", target_object, _pick_even(pick_frames, 0.0, 0.30, count), "step_02_pi0_pick.mp4"),
        ("grasp_at", "STOP", "pi0_pick", target_object, _pick_even(pick_frames, 0.70, 1.0, count), "step_02_pi0_pick.mp4"),
        ("grasp_after", "STOP", "pi0_pick", target_object, _pick_even(carry_frames, 0.0, 0.40, count), "step_03_move_to.mp4"),
        ("place_before", "CONTINUE", "place", target_object, _pick_even(carry_frames, 0.60, 1.0, count), "step_03_move_to.mp4"),
        ("place_at", "STOP", "place", target_object, _pick_even(release_frames, 0.60, 1.0, count), "step_04_release.mp4"),
        ("place_after", "STOP", "place", target_object, _pick_even(release_frames, 0.80, 1.0, count), "step_04_release.mp4"),
        ("failure_wrong_object", "CONTINUE", "pi0_pick", distractor, _pick_even(carry_frames, 0.0, 0.50, 5), "step_03_move_to.mp4"),
        ("ambiguous_wrist_like", "UNCERTAIN", "pi0_pick", target_object, _pick_even(pick_frames, 0.35, 0.55, 5), "step_02_pi0_pick.mp4"),
    ]
    total = 0
    for category, label, primitive, obj, frames, source in buckets:
        for i, image in enumerate(frames):
            _write_legacy_sample(out_root, category, i, image, label, task_language, primitive, obj, target_receptacle, str(run_dir / "action_videos" / source))
            total += 1
    return {"samples": total, "task_language": task_language, "mode": "video_bucket"}


def _predicate_hints(schema: str, label: str, semantic: dict[str, Any]) -> dict[str, str]:
    # Weak label-only hints for smoke testing; final datasets should replace these
    # with object/receptacle privileged-state oracles and mark boundary cases uncertain.
    if schema == "pick":
        stop = label == "STOP"
        return {
            "target_visible": "UNCERTAIN",
            "target_between_gripper_fingers": "YES" if stop else "NO",
            "target_lifted_from_original_support": "YES" if stop else "NO",
            "target_moves_with_gripper": "YES" if stop else "NO",
            "wrong_object_grasped": "NO",
            "visibility_sufficient": "YES",
        }
    stop = label == "STOP"
    return {
        "target_visible": "UNCERTAIN",
        "target_inside_receptacle": "YES" if stop else "NO",
        "target_still_held_by_gripper": "NO" if stop else "YES",
        "gripper_released_target": "YES" if stop else "NO",
        "target_remains_in_receptacle": "YES" if stop else "NO",
        "wrong_receptacle_or_object": "NO",
        "visibility_sufficient": "YES",
    }


def _boundary_from_run(run_dir: Path, out_root: Path) -> dict[str, Any]:
    states = json.loads((run_dir / "states.json").read_text())
    task_language = states[0]["task_language"]
    target_object, target_receptacle = _parse_task(task_language)
    total = 0
    prefix = run_dir.name
    for idx, item in enumerate(states):
        command = item.get("command") or {}
        result = item.get("result") or {}
        action = str(command.get("action") or result.get("name") or "other")
        if action not in {"pi0_pick", "place", "release"}:
            continue
        schema = "pick" if action == "pi0_pick" else "place"
        primitive = "pi0_pick" if schema == "pick" else "place"
        if schema == "pick":
            opening = result.get("final_gripper_opening") or _opening(item["state"].get("robot0_gripper_qpos")) or 1.0
            lifted = (result.get("peak_lift_m") or 0.0) >= 0.05
            label = "STOP" if opening < 0.06 and lifted else "CONTINUE"
        else:
            label = "STOP" if bool(item.get("libero_terminated") or result.get("libero_terminated")) else "CONTINUE"
        raw = _public_state(states, idx, primitive, command.get("max_chunks"))
        semantic = _semantic_state(raw)
        sample_dir = out_root / f"{prefix}_boundary_{schema}_{idx:03d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        prev_idx = max(0, idx - 1)
        shutil.copy2(run_dir / "images" / f"image_{prev_idx:02d}.png", sample_dir / "main_earlier.png")
        shutil.copy2(run_dir / "images" / f"image_{idx:02d}.png", sample_dir / "main_current.png")
        wrist = run_dir / "images_wrist" / f"image_wrist_{idx:02d}.png"
        if wrist.exists():
            shutil.copy2(wrist, sample_dir / "wrist_current.png")
        meta = {
            "task_language": task_language,
            "primitive": primitive,
            "sample_category": f"boundary_{schema}",
            "label": label,
            "label_source": "boundary_smoke_weak_oracle",
            "target_object": target_object,
            "target_receptacle": target_receptacle,
            "source_run": str(run_dir),
            "source_step_idx": idx,
            "public_state": raw,
            "semantic_state": semantic,
            "predicate_labels": _predicate_hints(schema, label, semantic),
            "oracle_uncertain": True,
            "privileged_label_info": {
                "note": "Weak boundary smoke labels derived from saved rollout result diagnostics/libero_terminated. Use only to test offline plumbing, not as final oracle ground truth.",
                "result": result,
            },
        }
        (sample_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        total += 1
    return {"samples": total, "task_language": task_language, "mode": "boundary_from_run"}


def _batch_boundary_from_runs(batch_dir: Path, out_root: Path) -> dict[str, Any]:
    total = 0
    runs = []
    for summary_path in sorted(batch_dir.glob("*/replay_summary.json")):
        run_dir = summary_path.parent
        before = total
        summary = _boundary_from_run(run_dir, out_root)
        total += int(summary.get("samples") or 0)
        replay = json.loads(summary_path.read_text())
        runs.append({
            "run": run_dir.name,
            "suite": replay.get("suite"),
            "task": replay.get("task"),
            "seed": replay.get("seed"),
            "libero_terminated": replay.get("libero_terminated"),
            "states": replay.get("states"),
            "samples": total - before,
            "error": replay.get("error"),
        })
    return {"samples": total, "runs": runs, "mode": "batch_boundary"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["video_bucket", "boundary_from_run", "batch_boundary"], default="video_bucket")
    ap.add_argument("--run-dir", default="/root/code/libero/rpent/logs/20260728-16:11:49_libero_object_swap_t2_s0")
    ap.add_argument("--out-dir", default="/mnt/public/nieyi/code/libero/qwen_monitor/samples/libero_object_swap_t2_s0")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--keep-existing", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_root = Path(args.out_dir)
    if out_root.exists() and not args.keep_existing:
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.mode == "video_bucket":
        summary = _legacy_video_bucket(run_dir, out_root, args.count)
    elif args.mode == "boundary_from_run":
        summary = _boundary_from_run(run_dir, out_root)
    else:
        summary = _batch_boundary_from_runs(run_dir, out_root)
    summary.update({
        "out_dir": str(out_root),
        "source_run": str(run_dir),
        "note": "Privileged/diagnostic fields are label-only and must not be included in model-visible prompt fields.",
    })
    (out_root / "dataset_meta.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
