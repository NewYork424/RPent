#!/usr/bin/env python3
"""Offline VLM termination and predicate benchmark on LIBERO image samples."""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

LABELS = ("CONTINUE", "STOP", "UNCERTAIN")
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

DIRECT_SYSTEM = """You are a visual termination monitor for a robotic manipulation skill.
Use only observable evidence in the images and public robot state.
Return exactly one label:
CONTINUE
STOP
UNCERTAIN"""

PREDICATE_SYSTEM = """You are a visual state observer for a robotic manipulation skill.
Your task is not to decide the robot action.
Evaluate only the requested observable conditions.
Use all provided camera views and robot state.
Do not assume hidden simulator information.
Return only valid JSON using the specified schema.
Use YES, NO, or UNCERTAIN for every visual predicate.
Do not provide explanations."""

ORDERED_SUFFIX = """Perform the checks internally in the specified order, but output only the final JSON:
1. Identify target.
2. Compare earlier and current main views.
3. Inspect wrist view if provided.
4. Check robot state consistency if provided.
5. Fill predicate JSON."""

STRICT_PICK = """Important:
Do not mark a condition YES merely because the gripper is near or overlapping the target in the image.
- "Between the fingers" requires visible enclosure by the gripper.
- "Lifted" requires a visible change away from the support surface.
- "Moves with gripper" requires temporal evidence from earlier to current view.
- If the gripper is merely approaching or contacting the target, return NO.
Use UNCERTAIN only when visibility is insufficient.
If a condition is visibly not satisfied, use NO rather than UNCERTAIN."""

STRICT_PLACE = """Important:
- Being above the receptacle is not being inside it.
- An object touching the receptacle boundary is not necessarily inside.
- Release requires evidence that the target is no longer held.
- If placement or release is still in progress, return NO.
Use UNCERTAIN only when visibility is insufficient.
If a condition is visibly not satisfied, use NO rather than UNCERTAIN."""

DIRECT_PROMPTS = {
    "pick": """Current skill:
Pick up {target_object}.

Completion condition:
The target object is clearly held by the gripper and lifted away from its original supporting surface.

{image_order}
{robot_state_block}
Should the current skill stop now?""",
    "place": """Current skill:
Place {target_object} into {target_receptacle}.

Completion condition:
The target object is clearly inside the target receptacle and is no longer being held by the gripper.

{image_order}
{robot_state_block}
Should the current skill stop now?""",
}

PICK_JSON_TEMPLATE = """{{
  "target_visible": "...",
  "target_between_gripper_fingers": "...",
  "target_lifted_from_original_support": "...",
  "target_moves_with_gripper": "...",
  "wrong_object_grasped": "...",
  "visibility_sufficient": "..."
}}"""

PLACE_JSON_TEMPLATE = """{{
  "target_visible": "...",
  "target_inside_receptacle": "...",
  "target_still_held_by_gripper": "...",
  "gripper_released_target": "...",
  "target_remains_in_receptacle": "...",
  "wrong_receptacle_or_object": "...",
  "visibility_sufficient": "..."
}}"""


def _nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        used, free, util = [int(x.strip()) for x in out.split(",")[:3]]
        return {"gpu_used_mib": used, "gpu_free_mib": free, "gpu_util": util}
    except Exception as exc:
        return {"error": repr(exc)}


def _pct(xs: list[float], pct: float) -> float | None:
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    return statistics.quantiles(xs, n=100, method="inclusive")[int(pct) - 1]


def _parse_label(text: str) -> tuple[str | None, bool]:
    clean = text.strip().upper()
    for label in LABELS:
        if clean.startswith(label):
            return label, True
    for token in clean.replace("{", " ").replace("}", " ").replace('"', " ").split():
        if token in LABELS:
            return token, True
    return None, False


def _first_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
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
                raw = text[start : idx + 1]
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    return None, False
                return (obj if isinstance(obj, dict) else None), isinstance(obj, dict)
    return None, False


def _normalize_predicates(obj: dict[str, Any] | None, schema: str) -> dict[str, str]:
    fields = PICK_FIELDS if schema == "pick" else PLACE_FIELDS
    out = {}
    for field in fields:
        value = None if obj is None else obj.get(field)
        clean = str(value).strip().upper() if value is not None else "UNCERTAIN"
        out[field] = clean if clean in VALUES else "UNCERTAIN"
    return out


def _map_predicates(schema: str, pred: dict[str, str]) -> str:
    if schema == "pick":
        required_yes = (
            "target_between_gripper_fingers",
            "target_lifted_from_original_support",
            "target_moves_with_gripper",
        )
        required_not_yes = ("wrong_object_grasped",)
    else:
        required_yes = (
            "target_inside_receptacle",
            "gripper_released_target",
            "target_remains_in_receptacle",
        )
        required_no = ("target_still_held_by_gripper",)
        required_not_yes = ("wrong_receptacle_or_object",)
        if any(pred[k] == "YES" for k in required_no):
            return "CONTINUE"
        if any(pred[k] == "UNCERTAIN" for k in required_no):
            return "UNCERTAIN"
    if any(pred[k] == "YES" for k in required_not_yes):
        return "CONTINUE"
    if any(pred[k] == "UNCERTAIN" for k in required_not_yes):
        return "UNCERTAIN"
    if all(pred[k] == "YES" for k in required_yes):
        return "STOP"
    if any(pred[k] == "UNCERTAIN" for k in required_yes):
        return "UNCERTAIN"
    return "CONTINUE"


def _schema_from_meta(meta: dict[str, Any], forced: str) -> str:
    if forced in {"pick", "place"}:
        return forced
    primitive = str(meta.get("primitive") or meta.get("current_primitive") or "").lower()
    category = str(meta.get("sample_category") or "").lower()
    if "place" in primitive or "release" in primitive or category.startswith("place"):
        return "place"
    return "pick"


def _semantic_state(raw: dict[str, Any]) -> dict[str, Any]:
    cur_g = raw.get("current_gripper_qpos") or raw.get("gripper_qpos") or []
    prev_g = raw.get("previous_gripper_qpos") or []
    cur_eef = raw.get("current_eef_position") or raw.get("eef_position") or []
    prev_eef = raw.get("previous_eef_position") or []
    disp = raw.get("eef_displacement")
    if disp is None and len(cur_eef) == 3 and len(prev_eef) == 3:
        disp = [cur_eef[i] - prev_eef[i] for i in range(3)]
    if disp is None:
        disp = [0.0, 0.0, 0.0]

    def opening(q):
        return abs(float(q[0]) - float(q[1])) if isinstance(q, list) and len(q) >= 2 else None

    open_now = opening(cur_g)
    open_prev = opening(prev_g)
    if open_now is None:
        gripper_state = "UNKNOWN"
    elif open_prev is not None and open_now < open_prev - 0.006:
        gripper_state = "CLOSING"
    elif open_prev is not None and open_now > open_prev + 0.006:
        gripper_state = "OPENING"
    elif open_now < 0.045:
        gripper_state = "CLOSED"
    elif open_now > 0.065:
        gripper_state = "OPEN"
    else:
        gripper_state = "UNKNOWN"
    dz = float(disp[2]) if len(disp) >= 3 else 0.0
    dxy = math.sqrt(float(disp[0]) ** 2 + float(disp[1]) ** 2) if len(disp) >= 2 else 0.0
    primitive = str(raw.get("current_primitive") or raw.get("primitive") or "OTHER").upper()
    if "PICK" in primitive:
        primitive = "PICK"
    elif "PLACE" in primitive or "RELEASE" in primitive:
        primitive = "PLACE"
    else:
        primitive = "OTHER"
    return {
        "gripper_state": gripper_state,
        "eef_vertical_motion": "MOVED_UP" if dz > 0.015 else "MOVED_DOWN" if dz < -0.015 else "STABLE",
        "eef_horizontal_motion": "MOVED" if dxy > 0.02 else "STABLE",
        "current_primitive": primitive,
        "chunk_progress": f"{raw.get('current_chunk', raw.get('chunk_id', 'unknown'))}/{raw.get('max_chunks', raw.get('executed_chunks', 'unknown'))}",
    }


def _format_state(meta: dict[str, Any], variant: str) -> str:
    public = meta.get("public_state") or {}
    if variant.endswith("raw_state"):
        return "Public robot state:\n" + json.dumps(public, ensure_ascii=False, indent=2)
    if variant.endswith("semantic_state"):
        semantic = meta.get("semantic_state") or _semantic_state(public)
        return "Public robot state:\n" + json.dumps(semantic, ensure_ascii=False, indent=2)
    return ""


def _image_order(variant: str) -> str:
    names = {
        "current_main": ["Current main camera view"],
        "main_pair": ["Earlier main camera view", "Current main camera view"],
        "main_pair_wrist": ["Earlier main camera view", "Current main camera view", "Current wrist camera view"],
        "main_pair_wrist_raw_state": ["Earlier main camera view", "Current main camera view", "Current wrist camera view"],
        "main_pair_wrist_semantic_state": ["Earlier main camera view", "Current main camera view", "Current wrist camera view"],
    }[variant]
    lines = ["Image order:"] + [f"{idx + 1}. {name}" for idx, name in enumerate(names)]
    return "\n".join(lines)


def _prompt(meta: dict[str, Any], prompt_variant: str, input_variant: str, schema: str) -> tuple[str, str]:
    target_object = meta.get("target_object") or "target object"
    target_receptacle = meta.get("target_receptacle") or "target receptacle"
    state_block = _format_state(meta, input_variant)
    image_order = _image_order(input_variant)
    if prompt_variant == "direct":
        return DIRECT_SYSTEM, DIRECT_PROMPTS[schema].format(
            target_object=target_object,
            target_receptacle=target_receptacle,
            image_order=image_order,
            robot_state_block=state_block,
        )
    strict = ""
    ordered = ""
    if prompt_variant in {"strict_predicate", "ordered_predicate"}:
        strict = STRICT_PICK if schema == "pick" else STRICT_PLACE
    if prompt_variant == "ordered_predicate":
        ordered = ORDERED_SUFFIX
    if schema == "pick":
        user = f"""Current primitive: PICK
Target object: {target_object}

{image_order}
{state_block}

Evaluate:
- Is the target visible?
- Is the target positioned between the gripper fingers?
- Has the target been lifted away from its original support?
- Does the target appear to move together with the gripper?
- Is a wrong object being grasped?
- Is visibility sufficient to judge?

{strict}
{ordered}

Return exactly:
{PICK_JSON_TEMPLATE}"""
    else:
        user = f"""Current primitive: PLACE
Target object: {target_object}
Target receptacle: {target_receptacle}

{image_order}
{state_block}

Evaluate:
- Is the target visible?
- Is the target inside the target receptacle?
- Is the target still held by the gripper?
- Has the gripper released the target?
- Does the target remain in the receptacle in the current image?
- Is the wrong object or receptacle involved?
- Is visibility sufficient?

{strict}
{ordered}

Return exactly the requested JSON:
{PLACE_JSON_TEMPLATE}"""
    return PREDICATE_SYSTEM, user


def _messages(image_paths: list[Path], system: str, prompt: str) -> list[dict[str, Any]]:
    content = [{"type": "image", "image": str(path)} for path in image_paths]
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": content},
    ]


def _resize(src: Path, size: int, tmpdir: Path, suffix: str) -> Path:
    dst = tmpdir / f"{src.parent.name}_{suffix}_{size}.png"
    Image.open(src).convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(dst)
    return dst


def _load_model(model_path: str):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    return {"family": "qwen3_vl", "model": model}


def _infer(model_bundle, processor, image_paths: list[Path], system: str, prompt: str, max_new_tokens: int) -> str:
    model = model_bundle["model"]
    messages = _messages(image_paths, system, prompt)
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


def _load_samples(samples_dir: Path) -> list[dict[str, Any]]:
    samples = []
    for meta_path in sorted(samples_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        sample_dir = meta_path.parent
        current = sample_dir / "main_current.png"
        if not current.exists():
            current = sample_dir / "main_after.png"
        earlier = sample_dir / "main_earlier.png"
        if not earlier.exists():
            earlier = sample_dir / "main_before.png"
        wrist = sample_dir / "wrist_current.png"
        samples.append(
            {
                "dir": sample_dir,
                "current": current,
                "earlier": earlier if earlier.exists() else current,
                "wrist": wrist if wrist.exists() else None,
                "meta": meta,
            }
        )
    return samples


def _images_for(sample: dict[str, Any], variant: str, size: int, tmpdir: Path) -> tuple[list[Path], list[str]]:
    paths = []
    missing = []
    if variant == "current_main":
        wanted = [("current", sample["current"])]
    else:
        wanted = [("earlier", sample["earlier"]), ("current", sample["current"])]
        if "wrist" in variant:
            wanted.append(("wrist", sample.get("wrist")))
    for name, path in wanted:
        if path is None or not Path(path).exists():
            missing.append(name)
            if name == "wrist":
                continue
            path = sample["current"]
        paths.append(_resize(Path(path), size, tmpdir, name))
    return paths, missing


def _evaluate_output(text: str, prompt_variant: str, schema: str) -> dict[str, Any]:
    if prompt_variant == "direct":
        pred, valid = _parse_label(text)
        return {"output": text, "pred": pred, "valid": valid, "json_valid": None, "predicates": None}
    obj, json_valid = _first_json_object(text)
    predicates = _normalize_predicates(obj, schema)
    pred = _map_predicates(schema, predicates)
    return {"output": text, "pred": pred, "valid": True, "json_valid": json_valid, "predicates": predicates}


def _termination_metrics(rows: list[dict[str, Any]], latencies: list[float], peak_mib: float) -> dict[str, Any]:
    total = len(rows)
    valid = [r for r in rows if r["valid"]]
    correct = [r for r in valid if r["pred"] == r["label"]]
    tp = sum(1 for r in valid if r["pred"] == "STOP" and r["label"] == "STOP")
    fp = sum(1 for r in valid if r["pred"] == "STOP" and r["label"] != "STOP")
    fn = sum(1 for r in valid if r["pred"] != "STOP" and r["label"] == "STOP")
    tn = sum(1 for r in valid if r["pred"] != "STOP" and r["label"] != "STOP")
    confusion = {truth: {pred: 0 for pred in [*LABELS, "INVALID", "NONE"]} for truth in LABELS}
    for row in rows:
        truth = row["label"]
        pred = row["pred"] if row["valid"] else "INVALID"
        pred = pred if pred is not None else "NONE"
        if truth in confusion:
            confusion[truth][pred] += 1
    counts = Counter(r["pred"] for r in valid)
    collapse_label = None
    if total and counts and max(counts.values()) / total >= 0.9:
        collapse_label = counts.most_common(1)[0][0]
    return {
        "samples": total,
        "valid_rate": len(valid) / total if total else 0.0,
        "accuracy": len(correct) / total if total else 0.0,
        "stop_precision": tp / (tp + fp) if (tp + fp) else None,
        "stop_recall": tp / (tp + fn) if (tp + fn) else None,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else None,
        "false_negative_rate": fn / (tp + fn) if (tp + fn) else None,
        "uncertain_rate": sum(1 for r in valid if r["pred"] == "UNCERTAIN") / total if total else 0.0,
        "latency_avg_s": statistics.mean(latencies) if latencies else None,
        "latency_p50_s": statistics.median(latencies) if latencies else None,
        "latency_p95_s": _pct(latencies, 95),
        "latency_min_s": min(latencies) if latencies else None,
        "latency_max_s": max(latencies) if latencies else None,
        "peak_allocated_mib": peak_mib,
        "prediction_counts": dict(counts),
        "confusion_matrix": confusion,
        "label_collapse": collapse_label is not None,
        "collapse_label": collapse_label,
        "json_valid_rate": (sum(1 for r in rows if r.get("json_valid")) / total) if total and rows and rows[0].get("json_valid") is not None else None,
    }


def _predicate_metrics(rows: list[dict[str, Any]], schema: str) -> dict[str, Any]:
    fields = PICK_FIELDS if schema == "pick" else PLACE_FIELDS
    out = {}
    for field in fields:
        usable = []
        for row in rows:
            truth = (row.get("predicate_labels") or {}).get(field)
            pred = (row.get("predicates") or {}).get(field)
            if truth in VALUES and pred in VALUES:
                usable.append((truth, pred))
        cm = {truth: {pred: 0 for pred in VALUES} for truth in VALUES}
        for truth, pred in usable:
            cm[truth][pred] += 1
        total = len(usable)
        yes_tp = cm["YES"]["YES"]
        yes_fp = sum(cm[t]["YES"] for t in VALUES if t != "YES")
        yes_fn = sum(cm["YES"][p] for p in VALUES if p != "YES")
        no_tp = cm["NO"]["NO"]
        no_fp = sum(cm[t]["NO"] for t in VALUES if t != "NO")
        no_fn = sum(cm["NO"][p] for p in VALUES if p != "NO")
        out[field] = {
            "samples_with_oracle": total,
            "accuracy": sum(cm[v][v] for v in VALUES) / total if total else None,
            "yes_precision": yes_tp / (yes_tp + yes_fp) if yes_tp + yes_fp else None,
            "yes_recall": yes_tp / (yes_tp + yes_fn) if yes_tp + yes_fn else None,
            "no_precision": no_tp / (no_tp + no_fp) if no_tp + no_fp else None,
            "no_recall": no_tp / (no_tp + no_fn) if no_tp + no_fn else None,
            "uncertain_rate": sum(cm[t]["UNCERTAIN"] for t in VALUES) / total if total else None,
            "confusion_matrix": cm,
        }
    return out


def _stability_rate(stability: list[dict[str, Any]]) -> float | None:
    if not stability:
        return None
    keys = [json.dumps({"pred": s.get("pred"), "predicates": s.get("predicates")}, sort_keys=True) for s in stability]
    return max(Counter(keys).values()) / len(keys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/mnt/public/nieyi/models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--model-family", default="qwen3_vl", choices=["qwen3_vl"])
    ap.add_argument("--samples-dir", "--dataset-path", dest="samples_dir", default="/mnt/public/nieyi/code/libero/qwen_monitor/samples/libero_object_swap_t2_s0")
    ap.add_argument("--output-json", default="/mnt/public/nieyi/code/libero/qwen_monitor/bench_qwen_termination.json")
    ap.add_argument("--prompt-variant", default="direct", choices=["direct", "predicate", "strict_predicate", "ordered_predicate"])
    ap.add_argument("--input-variant", default="main_pair", choices=["current_main", "main_pair", "main_pair_wrist", "main_pair_wrist_raw_state", "main_pair_wrist_semantic_state"])
    ap.add_argument("--predicate-schema", default="auto", choices=["auto", "pick", "place"])
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--repeat-stability", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    args = ap.parse_args()

    samples = _load_samples(Path(args.samples_dir))
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else (4 if args.prompt_variant == "direct" else 160)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=args.image_size * args.image_size, max_pixels=args.image_size * args.image_size)
    model = _load_model(args.model_path)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - load_start

    rows = []
    latencies = []
    schema_counts = Counter()
    missing_inputs = Counter()
    with tempfile.TemporaryDirectory(prefix="qwen_term_bench_") as td:
        tmpdir = Path(td)
        for sample in samples[: max(0, args.warmup)]:
            schema = _schema_from_meta(sample["meta"], args.predicate_schema)
            system, prompt = _prompt(sample["meta"], args.prompt_variant, args.input_variant, schema)
            images, _missing = _images_for(sample, args.input_variant, args.image_size, tmpdir)
            _infer(model, processor, images, system, prompt, max_new_tokens)
            torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for sample in samples:
            meta = sample["meta"]
            schema = _schema_from_meta(meta, args.predicate_schema)
            schema_counts[schema] += 1
            system, prompt = _prompt(meta, args.prompt_variant, args.input_variant, schema)
            images, missing = _images_for(sample, args.input_variant, args.image_size, tmpdir)
            missing_inputs.update(missing)
            t0 = time.perf_counter()
            text = _infer(model, processor, images, system, prompt, max_new_tokens)
            torch.cuda.synchronize()
            lat = time.perf_counter() - t0
            latencies.append(lat)
            parsed = _evaluate_output(text, args.prompt_variant, schema)
            rows.append(
                {
                    "sample": str(sample["dir"]),
                    "category": meta.get("sample_category"),
                    "schema": schema,
                    "label": meta.get("label"),
                    "label_source": meta.get("label_source"),
                    "oracle_uncertain": bool(meta.get("oracle_uncertain")),
                    "predicate_labels": meta.get("predicate_labels"),
                    "missing_inputs": missing,
                    "latency_s": lat,
                    **parsed,
                }
            )
        stability = []
        if samples and args.repeat_stability > 0:
            sample = samples[0]
            schema = _schema_from_meta(sample["meta"], args.predicate_schema)
            system, prompt = _prompt(sample["meta"], args.prompt_variant, args.input_variant, schema)
            images, _missing = _images_for(sample, args.input_variant, args.image_size, tmpdir)
            for _ in range(args.repeat_stability):
                text = _infer(model, processor, images, system, prompt, max_new_tokens)
                torch.cuda.synchronize()
                stability.append(_evaluate_output(text, args.prompt_variant, schema))

    peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    metrics = _termination_metrics(rows, latencies, peak)
    by_schema = {}
    for schema in ("pick", "place"):
        subset = [r for r in rows if r["schema"] == schema]
        if subset:
            by_schema[schema] = {
                "termination": _termination_metrics(subset, [r["latency_s"] for r in subset], peak),
                "predicates": _predicate_metrics(subset, schema) if args.prompt_variant != "direct" else None,
            }
    results = {
        "model_path": args.model_path,
        "model_family": args.model_family,
        "samples_dir": args.samples_dir,
        "prompt_variant": args.prompt_variant,
        "input_variant": args.input_variant,
        "predicate_schema": args.predicate_schema,
        "image_size": args.image_size,
        "max_new_tokens": max_new_tokens,
        "load_s": load_s,
        "after_load_nvidia_smi": _nvidia_smi(),
        "schema_counts": dict(schema_counts),
        "missing_inputs": dict(missing_inputs),
        "metrics": metrics,
        "by_schema": by_schema,
        "stability_sample": rows[0]["sample"] if rows else None,
        "stability": stability,
        "stability_exact_rate": _stability_rate(stability),
        "rows": rows,
        "torch_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
        "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
        "final_nvidia_smi": _nvidia_smi(),
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
