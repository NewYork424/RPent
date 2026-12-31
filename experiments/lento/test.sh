#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
client=$(mktemp -d)
python "$here/build.py" "$client"
cd "$client"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 RPENT_ABLATION=V3 RPENT_CONTINUOUS_PLANNER=1
export TRACE="$client/trace.jsonl" PYTHONPATH="$here/tests:$client:$client/RPent${PYTHONPATH:+:$PYTHONPATH}"
python trace_lib.py --robot libero --help >/dev/null
python "$here/tests/queue_cases.py"
python "$here/tests/continuity_cases.py"
python -m pytest -q --tb=short "$here/tests"
