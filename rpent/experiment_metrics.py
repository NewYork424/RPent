"""Opt-in PR466 experiment measurements. Never send telemetry to the model."""

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

local = threading.local()
path = os.environ.get("FRANKA_METRICS_FILE")
lock = threading.Lock()
last_full = None


def log(kind, **row):
    if not path:
        return
    try:
        line = json.dumps(dict(kind=kind, ns=time.monotonic_ns(), **row)) + "\n"
        with lock, open(path, "a") as f:
            f.write(line)
    except Exception:
        pass


@contextmanager
def request(role, **metadata):
    start = time.monotonic_ns()
    response = []
    try:
        yield response
    finally:
        end = time.monotonic_ns()
        if path:
            try:
                r = response[0] if response else None
                usage = getattr(r, "usage", None)
                if role == "observer":
                    prompt = getattr(usage, "prompt_tokens", None)
                    cached = getattr(
                        getattr(usage, "prompt_tokens_details", None),
                        "cached_tokens",
                        None,
                    )
                    output = getattr(usage, "completion_tokens", None)
                else:
                    prompt = getattr(usage, "input_tokens", None)
                    cached = getattr(usage, "cache_read_tokens", None)
                    output = getattr(usage, "output_tokens", None)
                log(
                    "request",
                    role=role,
                    start_ns=start,
                    elapsed_s=(end - start) / 1e9,
                    ok=r is not None,
                    input_tokens=prompt,
                    cached=cached,
                    output_tokens=output,
                    provider_id=getattr(r, "provider_response_id", None)
                    or getattr(r, "id", None),
                    **metadata,
                )
            except Exception:
                log("missing_usage", role=role)


def snapshot(stage):
    import re
    import urllib.request

    try:
        url = os.environ["FRANKA_METRICS_URL"]
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            url, timeout=2
        ) as r:
            data = {}
            info = {}
            for line in r.read().decode().splitlines():
                if line.startswith("process_start_time_seconds "):
                    info["process_start"] = float(line.split()[1])
                if line.startswith("vllm:cache_config_info{"):
                    for k in (
                        "enable_prefix_caching",
                        "block_size",
                        "mamba_cache_mode",
                    ):
                        match = re.search(r"[{,]" + k + r'="([^"]+)"', line)
                        if match:
                            info[k] = match[1]
                m = re.match(
                    r"^vllm:((?:prefix_cache|mm_cache)_(?:queries|hits)_total|(?:request_(?:prefill_time|decode_time)|time_to_first_token)_seconds_(?:count|sum))(?:\{.*\})?\s+([\d.eE+-]+)",
                    line,
                )
                if m:
                    data[m[1]] = data.get(m[1], 0) + float(m[2])
        log("snapshot", stage=stage, values=data, info=info)
    except Exception as e:
        log("missing_snapshot", stage=stage, error=type(e).__name__)


def worker():
    from rpent.cli.main import main

    snapshot("start")
    try:
        result = main()
        return result
    finally:
        snapshot("end")
        try:
            from rpent.utils.logging import get_output_dir

            root = Path(get_output_dir()) / "stateless"
            log("worker_dir", directory=str(root.parent))
            r = json.loads((root / "report.json").read_text())
            log(
                "report",
                **{
                    k: r.get(k)
                    for k in (
                        "stop_reason",
                        "elapsed_s",
                        "turns",
                        "cells",
                        "calls",
                        "requests",
                        "model",
                        "tokens",
                    )
                },
            )
            if (root / "async_observer.jsonl").exists():
                for line in (root / "async_observer.jsonl").read_text().splitlines():
                    v = json.loads(line)
                    log(
                        "verdict",
                        **{
                            k: v.get(k)
                            for k in (
                                "request_id",
                                "status",
                                "anomaly",
                                "triggered_interrupt",
                                "latency_s",
                            )
                        },
                    )
        except Exception as e:
            log("missing_report", error=type(e).__name__)


if __name__ == "__main__":
    raise SystemExit(worker())
