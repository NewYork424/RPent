#!/usr/bin/env bash

set -euo pipefail

RPENT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIBERO_ROOT="$(cd "${RPENT_ROOT}/.." && pwd)"

source "${RPENT_ROOT}/.venv/bin/activate"

export HF_HOME="${LIBERO_ROOT}/.cache/huggingface"
export PI05_CHECKPOINT_PATH="${LIBERO_ROOT}/checkpoints/pi05-libero"
export SAM3_CHECKPOINT_PATH="${LIBERO_ROOT}/checkpoints/sam3/sam3.pt"
export LIBERO_TYPE="${LIBERO_TYPE:-pro}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.ustc.edu.cn/pypi/web/simple}"

echo "RPent environment activated:"
echo "  RPENT_ROOT=${RPENT_ROOT}"
echo "  PI05_CHECKPOINT_PATH=${PI05_CHECKPOINT_PATH}"
echo "  SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH}"
echo "  LIBERO_TYPE=${LIBERO_TYPE}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
