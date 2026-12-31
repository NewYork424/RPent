#!/usr/bin/env bash
# Run as a non-root Linux user with the P1 agent environment activated.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${SIM_PYTHON:?Path to the LIBERO Python executable}"
: "${SIM_DEPS:?Directory containing RLinf and LIBERO}"
agent=$(command -v python)
run=$(realpath -m "${1:?Specify an output directory ending in fusion_main551}")
[[ ${run##*/} == fusion_main551 && $EUID -ne 0 ]] || exit 2
mkdir -p "$run"
cd "$run"
exec 9>run.lock
flock -n 9
cp "$here/plan.txt" .
export PYTHONNOUSERSITE=1 NO_PROXY=localhost,127.0.0.1
curl -fsS http://127.0.0.1:26863/v1/models | grep -q Lento-1.0
curl -fsS http://127.0.0.1:28434/health | grep -qi molmo3
client=$(mktemp -d)
"$agent" "$here/../build.py" "$client"
export PYTHONPATH="$client/RPent${PYTHONPATH:+:$PYTHONPATH}"
export RPENT_REGISTER_INIT=empty RPENT_CONTINUOUS_PLANNER=1 RPENT_ABLATION=V3
stop_sim() {
  if [[ -n ${sim:-} ]]; then
    kill -TERM "$sim" 2>/dev/null || true
    wait "$sim" || true
    sim=
  fi
}
trap stop_sim EXIT
while read -r task seed; do
  [[ ! -e end-$task-$seed ]] || continue
  mkdir -p interrupted
  for prior in V4-libero-r"$seed"-t"$task"-*; do
    if [[ -d $prior ]]; then mv "$prior" interrupted/; fi
  done
  out=$(mktemp -d "$run/V4-libero-r$seed-t$task-XXXXXXXX")
  export TRACE="$out/trace.jsonl"
  PYTHONPATH="$client/RPent:$SIM_DEPS/RLinf:$SIM_DEPS/LIBERO" LIBERO_TYPE=standard \
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=4 OMP_NUM_THREADS=2 \
    "$SIM_PYTHON" -u -m components.sim.libero.env_server --transport http --host 127.0.0.1 \
    --port 19158 --suite libero_10 --task "$task" --seed "$seed" --reset-protocol xr3 >"$out/env.log" 2>&1 &
  sim=$!
  until (echo >/dev/tcp/127.0.0.1/19158) 2>/dev/null; do kill -0 "$sim"; sleep 1; done
  curl -fsS http://127.0.0.1:26863/metrics > "$out/before26863"
  "$agent" -u "$client/trace_lib.py" --robot libero --suite libero_10 --task "$task" --seed "$seed" \
    --reset-protocol xr3 --planner stateless --stateless-backend api --no-async-observer --no-code-explanation \
    --max-tokens 384 --model-settings '{"omit_reasoning_effort":true,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}' \
    --model openai-chat:RLinf/Lento-1.0 --code-api lento --policy-mode code --no-am --no-map --no-allow-shm \
    --no-prefer-msgpack --planner-url http://127.0.0.1:26863/v1 --planner-model RLinf/Lento-1.0 \
    --grounder-url http://127.0.0.1:28434 --pointing-mode molmo --env-endpoint http://127.0.0.1:19158 \
    --output-dir "$out/agent" --max-cells 80 --max-turns 80 --planner-timeout-s 1200 --code-timeout-s 180 \
    </dev/null >"$out/agent.log" 2>&1
  stop_sim
  curl -fsS http://127.0.0.1:26863/metrics > "$out/after26863"
  "$agent" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["stop_reason"]=="host_error")' "$out/agent/stateless/report.json"
  echo 0 > "$out/rc"
  cp "$out/rc" "end-$task-$seed"
  "$agent" "$here/score4.py" "$run" > score.log
  "$agent" "$here/report4.py" "$run"
  "$agent" "$here/metrics.py" "$run"
done < plan.txt
cd ..
"$agent" "$here/summary.py"
"$agent" "$here/continuity.py"
