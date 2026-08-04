#!/usr/bin/env python3
"""Run Qwen PICK termination monitor on continuous Pi0.5 pick chunks."""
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

from scripts.bench_qwen_sequence_termination import (  # noqa: E402
    PICK_PROMPTS,
    SYSTEMS,
    infer,
    parse_label,
    public_state,
)
from scripts.bench_qwen_termination import (  # noqa: E402
    _evaluate_output as evaluate_predicate_output,
    _prompt as predicate_prompt,
)


def _target_from_prompt(prompt: str, task_language: str) -> str:
    text = prompt or task_language or ""
    m = re.search(r"pick up the (.+)$", text, re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"pick the (.+?) and place it", text, re.I)
    if m:
        return m.group(1).strip()
    return "target object"


def _resize(src: Path, size: int, tmpdir: Path, suffix: str) -> Path:
    dst = tmpdir / f"{src.parent.parent.name}_{src.parent.name}_{src.stem}_{suffix}_{size}.png"
    Image.open(src).convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(dst)
    return dst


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
    prompt_mode: str,
) -> dict[str, Any]:
    states = json.loads((run_dir / "states.json").read_text())
    summary = json.loads((run_dir / "pick_continuation_summary.json").read_text())
    pick_prompt = str((summary.get("pick_command") or {}).get("prompt") or "")
    task_language = states[0].get("task_language") or ""
    target_object = _target_from_prompt(pick_prompt, task_language)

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
        state_json = json.dumps(st, ensure_ascii=False, indent=2)
        if prompt_mode in PICK_PROMPTS:
            prompt = PICK_PROMPTS[prompt_mode].format(
                target_object=target_object,
                task_language=task_language,
                state_json=state_json,
            )
            system = SYSTEMS[prompt_mode]
            parser = None
        else:
            meta = {
                "target_object": target_object,
                "target_receptacle": "target receptacle",
                "public_state": {
                    **st,
                    "current_primitive": "PICK",
                    "current_chunk": command.get("chunk_idx"),
                    "max_chunks": (summary.get("pick_command") or {}).get("max_chunks"),
                    "executed_chunks": summary.get("max_pick_chunks_executed"),
                },
            }
            system, prompt = predicate_prompt(meta, prompt_mode, "main_pair_wrist_raw_state", "pick")
            parser = prompt_mode
        t0 = time.perf_counter()
        out = infer(model, processor, image_paths, prompt, system, max_new_tokens)
        torch.cuda.synchronize()
        lat = time.perf_counter() - t0
        if parser is None:
            pred, valid = parse_label(out)
            parsed_extra = {}
        else:
            parsed = evaluate_predicate_output(out, parser, "pick")
            pred = parsed.get("pred")
            valid = parsed.get("valid")
            parsed_extra = {
                "json_valid": parsed.get("json_valid"),
                "predicates": parsed.get("predicates"),
            }
        result = state.get("result") or {}
        rows.append(
            {
                "run": run_dir.name,
                "step_idx": idx,
                "chunk_idx": command.get("chunk_idx"),
                "target_object": target_object,
                "pred": pred,
                "valid": valid,
                "output": out,
                **parsed_extra,
                "latency_s": lat,
                "public_state": st,
                "heuristic_stop_now": result.get("heuristic_stop_now"),
                "first_heuristic_stop_chunk": result.get("first_heuristic_stop_chunk"),
                "pick_diagnostics": result.get("diagnostics"),
            }
        )
    first_stop = next((r for r in rows if r["pred"] == "STOP"), None)
    first_uncertain = next((r for r in rows if r["pred"] == "UNCERTAIN"), None)
    return {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "case": summary.get("case"),
        "task_language": task_language,
        "pick_prompt": pick_prompt,
        "target_object": target_object,
        "first_heuristic_stop_chunk": summary.get("first_heuristic_stop_chunk"),
        "first_libero_done_chunk": summary.get("first_libero_done_chunk"),
        "first_vlm_stop": first_stop,
        "first_vlm_uncertain": first_uncertain,
        "rows": rows,
    }


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    all_rows = [r for run in runs for r in run["rows"]]
    lat = [r["latency_s"] for r in all_rows]
    by_run = []
    for run in runs:
        fs = run.get("first_vlm_stop")
        h = run.get("first_heuristic_stop_chunk")
        by_run.append(
            {
                "run": run["run"],
                "target_object": run.get("target_object"),
                "heuristic_first_stop_chunk": h,
                "vlm_first_stop_chunk": None if fs is None else fs.get("chunk_idx"),
                "vlm_first_stop_step_idx": None if fs is None else fs.get("step_idx"),
                "vlm_minus_heuristic_chunks": None if fs is None or h is None else fs.get("chunk_idx") - h,
                "first_vlm_stop_output": None if fs is None else fs.get("output"),
            }
        )
    return {
        "runs": len(runs),
        "queries": len(all_rows),
        "prediction_counts": dict(Counter(r["pred"] for r in all_rows)),
        "latency_avg_s": statistics.mean(lat) if lat else None,
        "latency_p50_s": statistics.median(lat) if lat else None,
        "latency_max_s": max(lat) if lat else None,
        "by_run": by_run,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--runs-root", default="/mnt/public/nieyi/code/libero/qwen_monitor/pick_continuation_20260801")
    ap.add_argument("--output-json", default="/mnt/public/nieyi/code/libero/qwen_monitor/bench_qwen8_pick_continuation_balanced.json")
    ap.add_argument("--prompt-mode", choices=["conservative", "balanced", "predicate", "strict_predicate", "ordered_predicate"], default="balanced")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--max-runs", type=int, default=0)
    args = ap.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = 4 if args.prompt_mode in {"conservative", "balanced"} else 160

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
    with tempfile.TemporaryDirectory(prefix="qwen_pick_cont_") as td:
        tmpdir = Path(td)
        for rd in run_dirs:
            print(f"[pick-continuation] {rd.name}", flush=True)
            runs.append(_run_one(rd, model, processor, args.image_size, args.max_new_tokens, tmpdir, args.prompt_mode))

    out = {
        "model_path": args.model_path,
        "runs_root": args.runs_root,
        "prompt_mode": args.prompt_mode,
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
