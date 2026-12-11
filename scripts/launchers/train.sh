#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-conf/8.00kbps/wavescale_21_1024_pivot005.yml}"
SAVE_PATH="${SAVE_PATH:-runs/8.00kbps/wavescale_21_1024_pivot005}"
SEED="${SEED:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-gpu}"
RESUME="${RESUME:-1}"

export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-DETAIL}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2}"

cmd=(
  torchrun
  --nproc_per_node "${NPROC_PER_NODE}"
  -m scripts.training.wnac
  --args.load "${CONFIG}"
  --save_path "${SAVE_PATH}"
  --seed "${SEED}"
)

if [[ "${RESUME}" != "0" ]]; then
  cmd+=(--resume)
fi

"${cmd[@]}"
