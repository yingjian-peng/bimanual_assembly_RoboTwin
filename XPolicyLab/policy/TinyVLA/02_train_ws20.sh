#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
export TINYVLA_BATCH="${TINYVLA_BATCH:-2}" TINYVLA_STEPS="${TINYVLA_STEPS:-1000}" TINYVLA_SAVE_STEPS="${TINYVLA_SAVE_STEPS:-250}"
python 01_check_ws20.py
base=$(python -c 'from ws20_stages import pretrained_dir; print(pretrained_dir())')
name="grasp_stages_$(date +%Y%m%d_%H%M%S)"
out="checkpoints/ws20-${name}-b0-joint-0"
mkdir "$out"
ln -s "$base" "$out/pretrained_vlm"
echo "实验目录 $PWD/$out"
bash train.sh ws20 "$name" b0 joint 0 "${1:-0}"
