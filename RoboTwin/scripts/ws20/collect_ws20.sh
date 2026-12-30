#!/usr/bin/env bash
# From the repository root: bash RoboTwin/scripts/ws20/collect_ws20.sh OUTPUT SEED ...
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 OUTPUT SEED [SEED ...]" >&2
    exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
mkdir -p "$1"
dst="$(cd "$1" && pwd)"
shift
cd "$root/RoboTwin"
export OPENBLAS_NUM_THREADS=1
for seed in "$@"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed $seed" >&2; exit 2; }
    dir="$dst/seed_$seed"
    if compgen -G "$dir/episode_*/episode_*.hdf5" >/dev/null; then
        echo "Already recorded seed $seed"
        continue
    fi
    mkdir -p "$dir"
    if ! python -u scripts/ws20/preview_b0.py --grasp --check --cable-seed "$seed" \
            --record "$dir" 2>&1 | tee "$dir/collect.log"; then
        grep -Eq '^本次失败，不重抓、不采集|^RuntimeError: 未找到通过检查的抓取轨迹' "$dir/collect.log" || exit 1
        echo "Rejected seed $seed"
    fi
done
