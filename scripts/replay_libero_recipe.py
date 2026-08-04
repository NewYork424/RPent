#!/usr/bin/env python3
"""Replay a saved LIBERO primitive recipe to collect rollout artifacts.

This is an offline data-collection helper. It does not call an LLM planner and
it does not modify online Agent/VLA/primitive logic. It reuses RPent runtime
services and writes the same state/image/wrist artifacts as a normal run.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from types import SimpleNamespace
from typing import Any

from robots.libero import get_env_spec, get_toolkit
from rpent.utils.logging import get_logger, init_output_dir
from rpent.utils.config import get_repo_root

logger = get_logger("recipe_replay")

PRIMITIVE_ACTIONS = {
    "move_to",
    "pi0_pick",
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


def _recipe_tag(suite: str, task: int, seed: int) -> str:
    return f"{suite.replace('libero_', '')}_t{task}_s{seed}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--max-episode-steps", type=int, default=10000)
    ap.add_argument("--libero-type", default="pro", choices=["standard", "pro", "plus"])
    ap.add_argument("--env-endpoint", default=None)
    ap.add_argument("--vla-endpoint", default=None)
    ap.add_argument("--sam3-endpoint", default=None)
    ap.add_argument("--cuda-device", default=None)
    ap.add_argument("--skip-reset", action="store_true", default=True,
                    help="Skip recipe reset actions. The replay starts from a fresh env already.")
    ap.add_argument("--stop-on-done", action="store_true", default=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    recipe_path = Path(args.recipe)
    commands = _read_recipe(recipe_path)
    tag = _recipe_tag(args.suite, args.task, args.seed)
    if args.output_dir is None:
        stamp = time.strftime("%Y%m%d-%H:%M:%S")
        output_dir = get_repo_root() / "logs" / f"{stamp}_replay_{args.suite}_t{args.task}_s{args.seed}"
    else:
        output_dir = Path(args.output_dir)
    output_dir = init_output_dir(output_dir, verbose=args.verbose)
    logger.info("recipe replay cmd: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("recipe source: %s", recipe_path)

    ns = SimpleNamespace(
        suite=args.suite,
        task=args.task,
        seed=args.seed,
        max_episode_steps=args.max_episode_steps,
        libero_type=args.libero_type,
        env_endpoint=args.env_endpoint,
        vla_endpoint=args.vla_endpoint,
        sam3_endpoint=args.sam3_endpoint,
        cuda_device=args.cuda_device,
    )
    env_spec = get_env_spec()
    daemons, primitives_kwargs = env_spec.init_runtime(ns, output_dir)
    toolkit = get_toolkit(primitives_kwargs=primitives_kwargs, video_path=str(output_dir / "episode.mp4"), dashboard=None)

    executed = []
    error = None
    t0 = time.time()
    try:
        for idx, command in enumerate(commands, start=1):
            action = command.get("action")
            if action == "reset" and args.skip_reset:
                logger.info("skip reset command at recipe line %d", idx)
                executed.append({"line": idx, "action": action, "skipped": True})
                continue
            if action == "reset":
                toolkit.init_primitives_clean(primitives_kwargs=primitives_kwargs)
                executed.append({"line": idx, "action": action, "reset": True})
                continue
            if action not in PRIMITIVE_ACTIONS:
                logger.warning("skip unsupported action at line %d: %s", idx, action)
                executed.append({"line": idx, "action": action, "skipped": True, "reason": "unsupported"})
                continue
            kwargs = {k: v for k, v in command.items() if k != "action"}
            logger.info("line %d/%d: %s(%s)", idx, len(commands), action, kwargs)
            result = toolkit._step(action, **kwargs)  # offline replay helper; uses normal primitive implementation.
            executed.append({"line": idx, "action": action, "kwargs": kwargs, "result_step": result.get("step_idx"), "libero_terminated": result.get("libero_terminated")})
            if args.stop_on_done and result.get("libero_terminated"):
                logger.info("libero_terminated after line %d; stopping replay", idx)
                break
    except Exception as exc:
        error = repr(exc)
        logger.exception("replay failed: %s", exc)
    finally:
        recipe_out = None
        try:
            recipe_out = toolkit.write_recipe(tag)
        except Exception as exc:
            logger.warning("failed to write replay recipe: %s", exc)
        try:
            toolkit.close()
        finally:
            for daemon in daemons:
                daemon.stop()

    elapsed = time.time() - t0
    states_path = output_dir / "states.json"
    states = json.loads(states_path.read_text()) if states_path.exists() else []
    summary = {
        "suite": args.suite,
        "task": args.task,
        "seed": args.seed,
        "recipe": str(recipe_path),
        "output_dir": str(output_dir),
        "recipe_out": recipe_out,
        "elapsed_s": round(elapsed, 2),
        "commands_total": len(commands),
        "commands_executed": executed,
        "states": len(states),
        "libero_terminated": bool(states and states[-1] and states[-1].get("libero_terminated")),
        "error": error,
    }
    (output_dir / "replay_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if error else 0


if __name__ == "__main__":
    raise SystemExit(main())
