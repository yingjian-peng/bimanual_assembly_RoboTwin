#!/usr/bin/env bash
# From the repository root: bash RoboTwin/scripts/ws20/collect_ws20.sh OUTPUT_ROOT SEED ...
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 OUTPUT_ROOT SEED [SEED ...]" >&2
    exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
parent=${1%/}
# 兼容旧命令中的 .../ws20_15hz/grasp。
if [[ "$parent" == */ws20_15hz/grasp ]]; then
    parent=${parent%/grasp}
fi
shift
for seed in "$@"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed $seed" >&2; exit 2; }
done
mkdir -p "$parent"
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
dst="$(cd "$parent" && pwd)/${stamp}_grasp_$#"
mkdir "$dst"
echo "Batch: $dst"
cd "$root/RoboTwin"
export OPENBLAS_NUM_THREADS=1
record_options=()
if [[ ${WS20_NO_PREVIEW:-1} == 1 ]]; then
    record_options+=(--no-preview)
fi
for seed in "$@"; do
    dir="$dst/seed_$seed"
    if compgen -G "$dir/episode_*/episode_*.hdf5" >/dev/null; then
        echo "Already recorded seed $seed"
        continue
    fi
    mkdir -p "$dir"
    if ! python -u scripts/ws20/preview_b0.py --grasp --check --cable-seed "$seed" \
            --record "$dir" "${record_options[@]}" 2>&1 | tee "$dir/collect.log"; then
        grep -Eq '^本次失败，不重抓、不采集|^RuntimeError: 未找到通过检查的抓取轨迹' "$dir/collect.log" || exit 1
        echo "Rejected seed $seed"
    fi
done
shopt -s nullglob
episodes=("$dst"/seed_*/episode_*/episode_*.hdf5)
echo "Saved ${#episodes[@]} episodes from $# requested seeds in $dst"
