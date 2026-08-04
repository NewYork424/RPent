#!/usr/bin/env python3
"""Run Pi0.5 PICK beyond RPent's heuristic stop and dump chunk states.

This is an offline experiment helper. It does not change online Agent,
primitive, or hard-stop behavior. For each recipe, it replays commands before
the first pi0_pick, then repeatedly executes the same pick VLA chunk while
recording the chunk where the original pi0_pick heuristic would have stopped.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from robots.libero import get_env_spec, get_toolkit
from robots.libero import tools as libero_tools
from rpent.utils.config import get_repo_root
from rpent.utils.logging import get_logger, get_output_dir, init_output_dir

logger = get_logger("pick_continuation")

DEFAULT_CASES = (
    "libero_object_swap:5:0:/mnt/public/nieyi/code/libero/qwen_monitor/replay_logs/batch_20260801/object_swap_t5_s0/recipe_object_swap_t5_s0.jsonl",
    "libero_object_task:1:1:/mnt/public/nieyi/code/libero/qwen_monitor/replay_logs/batch_20260801/object_task_t1_s1/recipe_object_task_t1_s1.jsonl",
    "libero_object_swap:2:0:/mnt/public/nieyi/code/libero/qwen_monitor/replay_logs/batch_20260801/object_swap_t2_s0/recipe_object_swap_t2_s0.jsonl",
)

PRE_PICK_ACTIONS = {
    "move_to",
    "pi0_doubled",
    "release",
    "set_gripper",
    "rotate_wrist",
    "rotate_pitch",
    "move_pose",
}


def _read_recipe(path: Path) -> list[dict[str, Any]]:
    commands = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict) or "action" not in obj:
            raise ValueError(f"bad recipe line {lineno}: {line!r}")
        commands.append(obj)
    return commands


def _parse_case(raw: str) -> dict[str, Any]:
    suite, task, seed, recipe = raw.split(":", 3)
    return {
        "suite": suite,
        "task": int(task),
        "seed": int(seed),
        "recipe": recipe,
        "tag": f"{suite.replace('libero_', '')}_t{int(task)}_s{int(seed)}",
    }


def _pick_command(commands: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    for idx, command in enumerate(commands):
        if command.get("action") == "pi0_pick":
            return idx, command
    raise ValueError("recipe has no pi0_pick command")


def _run_case(case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    recipe_path = Path(case["recipe"])
    commands = _read_recipe(recipe_path)
    pick_idx, pick = _pick_command(commands)
    output_dir = Path(args.output_root) / case["tag"]
    output_dir = init_output_dir(output_dir, verbose=args.verbose)
    logger.info("pick continuation cmd: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("case %s recipe: %s", case["tag"], recipe_path)

    ns = SimpleNamespace(
        suite=case["suite"],
        task=case["task"],
        seed=case["seed"],
        max_episode_steps=args.max_episode_steps,
        libero_type=args.libero_type,
        env_endpoint=args.env_endpoint,
        vla_endpoint=args.vla_endpoint,
        sam3_endpoint=args.sam3_endpoint,
        cuda_device=args.cuda_device,
    )
    env_spec = get_env_spec()
    daemons, primitives_kwargs = env_spec.init_runtime(ns, output_dir)
    toolkit = get_toolkit(
        primitives_kwargs=primitives_kwargs,
        video_path=str(output_dir / "episode.mp4"),
        dashboard=None,
    )

    executed_pre = []
    chunk_rows = []
    error = None
    t_case = time.time()
    try:
        for line_no, command in enumerate(commands[:pick_idx], start=1):
            action = command.get("action")
            if action == "reset":
                executed_pre.append({"line": line_no, "action": action, "skipped": True})
                continue
            if action not in PRE_PICK_ACTIONS:
                executed_pre.append(
                    {"line": line_no, "action": action, "skipped": True, "reason": "not pre-pick primitive"}
                )
                continue
            kwargs = {k: v for k, v in command.items() if k != "action"}
            logger.info("%s pre line %d: %s(%s)", case["tag"], line_no, action, kwargs)
            result = toolkit._step(action, **kwargs)
            executed_pre.append(
                {
                    "line": line_no,
                    "action": action,
                    "kwargs": kwargs,
                    "result_step": result.get("step_idx"),
                    "libero_terminated": result.get("libero_terminated"),
                }
            )

        primitives = toolkit._primitives
        instr = str(pick.get("prompt") or "")
        max_chunks = int(args.max_pick_chunks or pick.get("max_chunks") or 24)
        lift_thresh = float(pick.get("lift_thresh", 0.05))
        gripper_closed_thresh = float(pick.get("gripper_closed_thresh", 0.06))

        start_z = primitives._last_obs_eef_z
        peak_z = start_z
        min_z = start_z
        post_min_peak_z = start_z
        min_grip = primitives._last_obs_gripper
        first_heuristic_stop_chunk = None
        first_libero_done_chunk = None

        for chunk_idx in range(1, max_chunks + 1):
            step_idx = toolkit._next_step + 1
            start_frame = primitives.recorded_frame_count()
            t0 = time.time()
            primitives._vlm_chunk(instr)
            elapsed = round(time.time() - t0, 3)
            z = primitives._last_obs_eef_z
            grip = primitives._last_obs_gripper
            peak_z = max(peak_z, z)
            if z < min_z:
                min_z = z
                post_min_peak_z = z
            else:
                post_min_peak_z = max(post_min_peak_z, z)
            descent_done = (start_z - min_z) >= 0.10
            min_grip = min(min_grip, grip)
            ascended = (post_min_peak_z - min_z) >= lift_thresh
            closed = grip < gripper_closed_thresh
            heuristic_stop = descent_done and ascended and closed
            if heuristic_stop and first_heuristic_stop_chunk is None:
                first_heuristic_stop_chunk = chunk_idx
            if primitives.env.episode_done and first_libero_done_chunk is None:
                first_libero_done_chunk = chunk_idx

            video_path = output_dir / "action_videos" / f"step_{step_idx:02d}_pi0_pick_chunk_{chunk_idx:02d}.mp4"
            try:
                primitives.save_frame_slice(start_frame, str(video_path), fps=20)
            except Exception as exc:
                logger.warning("failed to save chunk video: %s", exc)

            result_dict = {
                "name": "pick_continuation_chunk",
                "instruction": instr,
                "chunk_idx": chunk_idx,
                "max_chunks": max_chunks,
                "heuristic_stop_now": heuristic_stop,
                "first_heuristic_stop_chunk": first_heuristic_stop_chunk,
                "libero_terminated": primitives.env.episode_done,
                "peak_lift_m": post_min_peak_z - min_z,
                "min_gripper_opening": min_grip,
                "final_gripper_opening": grip,
                "diagnostics": {
                    "start_eef_z": round(start_z, 4),
                    "peak_eef_z": round(peak_z, 4),
                    "min_eef_z": round(min_z, 4),
                    "post_min_peak_z": round(post_min_peak_z, 4),
                    "descent_m": round(start_z - min_z, 4),
                    "post_min_ascent_m": round(post_min_peak_z - min_z, 4),
                    "descent_done": descent_done,
                    "ascended": ascended,
                    "closed": closed,
                    "lift_thresh": lift_thresh,
                    "gripper_closed_thresh": gripper_closed_thresh,
                },
            }
            toolkit._next_step = step_idx
            state_blob = libero_tools.dump_state(
                primitives,
                str(get_output_dir()),
                step_idx=step_idx,
                log={
                    "command": {"action": "pi0_pick_chunk", "prompt": instr, "chunk_idx": chunk_idx},
                    "result": result_dict,
                    "elapsed_s": elapsed,
                },
            )
            chunk_rows.append(
                {
                    "step_idx": step_idx,
                    "chunk_idx": chunk_idx,
                    "elapsed_s": elapsed,
                    "eef_z": z,
                    "gripper_opening": grip,
                    "heuristic_stop_now": heuristic_stop,
                    "libero_terminated": state_blob.get("libero_terminated"),
                    "diagnostics": result_dict["diagnostics"],
                }
            )
            logger.info(
                "%s chunk %02d/%02d: z=%.3f grip=%.3f heuristic=%s",
                case["tag"],
                chunk_idx,
                max_chunks,
                z,
                grip,
                heuristic_stop,
            )
            if primitives.env.episode_done and args.stop_on_done:
                break
    except Exception as exc:
        error = repr(exc)
        logger.exception("case failed: %s", exc)
    finally:
        try:
            toolkit.close()
        finally:
            for daemon in daemons:
                daemon.stop()

    summary = {
        "case": case,
        "recipe": str(recipe_path),
        "output_dir": str(output_dir),
        "pick_command": pick,
        "max_pick_chunks_executed": len(chunk_rows),
        "first_heuristic_stop_chunk": next((r["chunk_idx"] for r in chunk_rows if r["heuristic_stop_now"]), None),
        "first_libero_done_chunk": next((r["chunk_idx"] for r in chunk_rows if r["libero_terminated"]), None),
        "pre_pick_commands": executed_pre,
        "chunks": chunk_rows,
        "elapsed_s": round(time.time() - t_case, 2),
        "error": error,
    }
    (output_dir / "pick_continuation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", default=None, help="suite:task:seed:/path/to/recipe.jsonl")
    ap.add_argument("--output-root", default="/mnt/public/nieyi/code/libero/qwen_monitor/pick_continuation_20260801")
    ap.add_argument("--max-pick-chunks", type=int, default=25)
    ap.add_argument("--max-episode-steps", type=int, default=10000)
    ap.add_argument("--libero-type", default="pro", choices=["standard", "pro", "plus"])
    ap.add_argument("--env-endpoint", default=None)
    ap.add_argument("--vla-endpoint", default=None)
    ap.add_argument("--sam3-endpoint", default=None)
    ap.add_argument("--cuda-device", default=None)
    ap.add_argument("--stop-on-done", action="store_true", default=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cases = [_parse_case(raw) for raw in (args.case or DEFAULT_CASES)]
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = [_run_case(case, args) for case in cases]
    out = {
        "output_root": str(output_root),
        "max_pick_chunks": args.max_pick_chunks,
        "cases": summaries,
    }
    (output_root / "pick_continuation_index.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 1 if any(s.get("error") for s in summaries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
