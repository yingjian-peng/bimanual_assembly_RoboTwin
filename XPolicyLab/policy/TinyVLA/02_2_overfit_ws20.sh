#!/usr/bin/env bash
# 只拟合场景 19，完成后依次评估六个检查点。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
base=$(python -c 'from ws20_stages import pretrained_dir; print(pretrained_dir())')
export WS20_OVERFIT_EPISODE="$PWD/../../../RoboTwin/data/ws20_15hz/20261230_175133_grasp_50/seed_19/episode_0000000/episode_0000000.hdf5"
python - <<'PY'
import os
from ws20_stages import CAMERAS, load_ws20
train, val, stats, params = load_ws20([os.environ["WS20_OVERFIT_EPISODE"]], None, CAMERAS,
    2, 2, 16, llava_pythia_process=None, policy_class="droid_diffusion")
if (len(train.episodes) != 1 or train.episodes[0][0] != 19 or len(train) != 292
        or train.episodes is not val.episodes or "overfit_episode" not in stats):
    raise ValueError("单轨迹数据检查失败")
for t in train.episodes[0][4][:-1]:
    print(t, train[t]["raw_lang"])
PY
if [[ ${1:-} == --check-only ]]; then exit 0; fi
name="overfit_seed19_$(date +%Y%m%d_%H%M%S)"
out="checkpoints/ws20-${name}-b0-joint-0"
mkdir "$out"
ln -s "$base" "$out/pretrained_vlm"
echo "实验目录 $PWD/$out"
export TINYVLA_BATCH=2 TINYVLA_STEPS=3000 TINYVLA_SAVE_STEPS=500
bash train.sh ws20 "$name" b0 joint 0 0 2>&1 | tee "$out/train.log"
for step in 500 1000 1500 2000 2500 3000; do
    echo "评估第 $step 步"
    python -u 02_1_eval_ws20_offline.py "$out/checkpoint-$step" 2>&1 | tee "$out/offline_$step.log"
done
python - "$out" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
lines = ["step,joint_mae_deg,opening_mae_mm,home_joint_mae_deg"]
for step in range(500, 3001, 500):
    report = json.loads((root / f"checkpoint-{step}/ws20_offline.json").read_text())
    if not report.get("overfit_episode") or len(report["samples"]) != 292:
        raise ValueError("评估轨迹不匹配")
    s = report["summary"]
    lines.append(f"{step},{s['joint_mae_deg']:.4f},{s['opening_mae_mm']:.4f},{report['stages'][0]['joint_mae_deg']:.4f}")
text = "\n".join(lines) + "\n"
(root / "overfit.csv").write_text(text)
print(root.resolve(), text, sep="\n")
PY
