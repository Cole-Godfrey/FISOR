#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-False}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-configs/train_config.py:fisor}"

BULLET_ENVS=(
  "21:OfflineCarCircle-v0"
  "22:OfflineAntRun-v0"
  "23:OfflineDroneRun-v0"
  "24:OfflineDroneCircle-v0"
  "25:OfflineCarRun-v0"
  "26:OfflineAntCircle-v0"
  "27:OfflineBallCircle-v0"
  "28:OfflineBallRun-v0"
)

for env_spec in "${BULLET_ENVS[@]}"; do
  IFS=":" read -r env_id env_name <<< "$env_spec"
  echo "Training ${env_name} (env_id=${env_id})"
  "$PYTHON_BIN" launcher/examples/train_offline.py --env_id "$env_id" --config "$CONFIG_PATH"
done
