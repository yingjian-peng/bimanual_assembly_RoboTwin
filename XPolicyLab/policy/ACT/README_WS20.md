# WS20 · ACT 双臂抓取操作指南

[算法原理与应用](../../policy_guides/01_ACT.md) · [专家采集](../../../RoboTwin/README.md) · [仿真视角和碰撞排查](../../../RoboTwin/docs/WS20_SAPIEN操作指南.md)

目标是让双臂分别抓住 plug 和 socket，竖直提升并保持夹持回位。以下命令只使用本地数据和仿真环境。已有权重时先运行第 01 节，重新训练从第 02 节开始。

## 01 · 直接观察已训练的 ACT

在仓库内打开终端，执行以下命令。后面各节沿用这里设置的目录和变量。

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate RoboTwin
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
D=XPolicyLab/policy/ACT
DATA=RoboTwin/data/ws20_15hz/20261230_175133_grasp_50
RUN="$D/checkpoints/ws20_grasp_21_ep30"
python -u "$D/eval_ws20_closed_loop.py" "$RUN" --seed 19 --steps 300 --view right
```

先观察右腕 D435 与前臂的间隙，再按 `3` 看两侧夹爪是否对准工件。300 个控制步对应 20 秒仿真时间。正常运行按 `P` 暂停或继续，碰撞冻结后按 `P` 结束。按 `1/2/3/4/5` 切换斜俯视、正面、近景、左侧和右侧。右键旋转，中键平移，滚轮缩放。右侧三路小窗是相机观测。

| 想检查什么 | 修改命令 |
|---|---|
| 换一个工件姿态 | 将 `--seed 19` 换成 `--seed 20` |
| 判断动作融合是否影响闭合时机 | 保持 seed 不变，增加 `--first-only` |
| 仅看终端日志 | 增加 `--headless`，仍需要 GPU 和渲染环境 |

[闭环脚本](eval_ws20_closed_loop.py) 每个控制步用当前三张图和 14 维状态预测未来 15 步。默认将历史预测中对应当前时刻的动作取平均，最多融合 15 个结果。`--first-only` 只执行最新预测的第一步。

## 02 · 核对专家数据并训练

[训练脚本](train_ws20.py) 直接读取 HDF5，不需要 MP4 或额外转换。每条轨迹应包含 15 Hz 时间戳、六个有序阶段、头部及左右腕 RGB。14 维向量依次为左臂六关节、左爪开度、右臂六关节、右爪开度。角度单位为弧度，开度归一化到 0～1。`action[t]` 对应 `state[t+1]`，避免重复移位。

```bash
find "$DATA" -name 'episode_*.hdf5' | wc -l
python -c 'import torch, cv2, h5py, sapien, mplib; print(torch.cuda.get_device_name(0))'
RUN="$D/checkpoints/ws20_grasp_21_ep30_$(date +%Y%m%d_%H%M%S)"
python -u "$D/train_ws20.py" "$DATA" "$RUN" --epochs 30 --batch 8 --stride 5
```

当前批次实际有 21 条示范，17 条用于训练，验证集为 seed 19～22。至少需要两个不同 seed。脚本先校验每条轨迹，再按 seed 划分，仅使用训练集计算标准化参数。每隔 5 帧选择一个窗口起点，窗口内连续 15 帧。图像缩放到 320×180。训练将采样图像缓存在内存中，扩大数据集前检查可用内存。

输出目录必须是新目录。该入口不支持断点续训。重新打开终端后，把 `RUN` 指向实际实验目录。

| 文件 | 用途 |
|---|---|
| `run.json`、`dataset_stats.pkl` | 数据绝对路径、划分、超参数和标准化参数，评估时与权重一起保留 |
| `metrics.csv`、`loss_curves.png` | 比较训练与验证损失，查看显存占用 |
| `policy_best.ckpt`、`policy_last.ckpt` | 验证最佳与最后一代的权重，两个评估脚本默认加载前者 |
| `offline.json` | 训练结束时完整窗口的误差，关节单位是弧度 |

## 03 · 离线对比专家轨迹

[离线脚本](eval_ws20_offline.py) 用录制的观测预测动作，预测不会改变下一帧输入。重复执行会更新同名报告。

```bash
python -u "$D/eval_ws20_offline.py" "$RUN"
xdg-open "$RUN/offline_comparison/seed_19.png"
cat "$RUN/offline_comparison/summary.json"
```

先看两侧夹爪闭合时刻，再看接近与回程的关节曲线。需要逐帧定位时打开同名 CSV。`closing_midpoint.delta_frames` 为负表示预测提前，15 Hz 下每帧约 67 ms。

原有 30 代实验第 29 代的验证损失最低。下表为该实验的平均绝对误差，保持基线始终输出当前状态。

| 验证范围 | ACT 关节 / 开度 | 保持基线关节 / 开度 |
|---|---|---|
| 1168 帧的下一步 | 1.104° / 0.589 mm | 0.378° / 0.081 mm |
| 224 个完整 15 步窗口 | 1.023° / 0.533 mm | 3.150° / 0.701 mm |

相邻帧变化很小，保持基线在单步上有优势。完整窗口更能反映动作趋势，闭环还会累积执行误差。训练完成后用第 01 节最后一条命令测试新 `RUN`。

## 04 · 常见问题

- **找不到数据**　检查 `run.json` 中记录的 HDF5 路径。离线评估依赖原始数据，闭环使用实时渲染图像。
- **右臂相机干涉**　若显示 `ur3e_robotforearm_link / right_d435_link`，按 `5` 查看右腕，单击相机后按 `F` 聚焦。线缆推挤的 5 mm 阈值不适用于机械臂自碰撞。
- **运行结束没有成功提示**　用完步数不会自动判定抓取成功。记录两件工件抬升、四指接触力和回位角差，检查回程途中有没有掉件。单个 seed 的结果不能代表总体成功率。
