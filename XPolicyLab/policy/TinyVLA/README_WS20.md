# WS20 · TinyVLA 六阶段抓取操作指南

[数据与状态机](ws20_stages.py) · [数据检查](01_check_ws20.py) · [训练入口](02_train_ws20.sh) · [仿真闭环](03_eval_ws20_closed_loop.py)

[算法原理与应用](../../policy_guides/03_TinyVLA.md) · [离线对照脚本](02_1_eval_ws20_offline.py) · [仿真视角指南](../../../RoboTwin/docs/WS20_SAPIEN操作指南.md)

## 已有权重，直接仿真

在仓库内打开终端，以下示例使用本机保留的单轨迹 3000 步模型和独立 x₀ 实验头。测试其他检查点时，将 `RUN` 指向具体的 `checkpoint-步数` 子目录。后面各节均在仓库根目录执行。

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate RoboTwin_TinyVLA
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
D=XPolicyLab/policy/TinyVLA
EXP="$D/checkpoints/ws20-overfit_seed19_20261231_165524-b0-joint-0"
RUN="$EXP/checkpoint-3000"
python -u "$D/03_eval_ws20_closed_loop.py" "$RUN" --x0-head "$EXP/diagnostics/x0_probe_head.pt" --seed 19 --sampling-seed 0 --steps 450 --view right
```

按 `1～5` 切换视角，`P` 暂停或继续。碰撞冻结后按 `P` 会退出。先看终端的阶段指令，再看右侧三路画面和碰撞部件。只跑日志可加 `--headless`。若开局仍是 `Stay home.` 就出现大幅运动，优先做 02.1 的静止帧对照。诊断中的“开始闭合”来自指位变化，不能据此判断状态机已经进入阶段 3。

## 只验证，不训练

在仓库根目录运行以下命令。该检查只进行前向计算，动作头随机初始化，输出有限仅说明数据和模型接口可用。

```bash
conda activate RoboTwin_TinyVLA
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python XPolicyLab/policy/TinyVLA/01_2_check_forward.py
```

- 新的 WS20 训练默认使用 `WS20_PREDICTION=x0` 和 `WS20_CONDITIONING=stage`。前者令扩散模型预测干净动作，DDIM 用 FP32 重算去噪方向。后者分别汇总图像和图像后方的文本，排除补齐位置，再把由六条固定指令映射出的六维编码附加到 14 维状态。编码不含目标姿态、帧号或动作。输出仍为 16×14。固定指令映射不代表自由语言理解。
- 复现原结构时设置 `WS20_PREDICTION=epsilon` 和 `WS20_CONDITIONING=mean`。推理读取已保存的配置，无新字段的旧模型沿用原结构。新增阶段条件必须重新训练才有效。
- 只有上述旧模型配套的独立实验头需要 `--x0-head`。评估新检查点或原始噪声模型时删除该选项和文件路径。离线评估也接受同一选项，独立头的结果另存为同目录的 `x0_probe_head.offline.json`。
- 默认优先查找 `checkpoints/pretrained_vlm`，其次查找本地 WS20 实验的预训练目录。可设置 `WS20_PRETRAINED` 指向指定的绝对路径。实验通过符号链接复用基础权重，删除源目录前请核对依赖。

## 六个阶段如何切换

状态机只下发一条当前任务指令。TinyVLA 根据左右腕、全局三路 RGB 和 14 维关节状态生成动作。仿真每次执行预测序列的第一步，随后重新观测。切换指令时不沿用上个阶段的动作，不强制锁臂或闭爪。

| 阶段 | 短指令 | 含义 | 当前批次动作索引（含两端） | 切换条件 |
|---|---|---|---|---|
| 0 | Stay home. | 保持默认位姿 | 0–29 | 双臂在初始姿态 2° 内，夹爪开度至少 43 mm，保持 2 秒 |
| 1 | Move above the connectors. | 移到工件上方 | 30–89 | 两臂对准，TCP 离桌 90 ± 5 mm |
| 2 | Move down. | 向下移动 | 90–144 | 保持对准，两个 TCP 都进入同一候选抓取高度 ±2 mm |
| 3 | Close the grippers. | 闭合夹爪 | 145–156 | 两爪开度均小于 35 mm，四指各自法向力均大于 0.01 N |
| 4 | Lift the connectors. | 提起接插件 | 157–216 | 持续夹持，两个工件均抬升至少 45 mm，两个 TCP 离桌至少 85 mm |
| 5 | Return home. | 带件回位 | 217–291 | 持续夹持、工件抬升至少 45 mm，双臂各关节回到初始角度 2° 内 |

对准条件为双侧 TCP 与对应接插件轴心的水平距离不超过 4 mm，轴线夹角不超过 5°，夹爪开度至少 43 mm。候选抓取高度为 30、32、34 mm。阶段 1–5 需连续 3 个控制帧满足条件。提升和回位中连续 3 帧失去夹持会终止。每阶段默认最多 150 步，超时停止，不按专家帧号强行切换。这些是仿真初始阈值，尚待真实模型验证。状态机读取仿真工件位姿和接触力，策略本身不接收这些额外信息。

## 01 · 数据检查

本机直接使用 RoboTwin_TinyVLA。首次建环境时先按 01.1 准备，也可先用 RoboTwin_DP 完成数据检查。

```bash
conda activate RoboTwin_TinyVLA
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
python XPolicyLab/policy/TinyVLA/01_check_ws20.py
```

读取原始 WS20 HDF5，在本机生成 `data/ws20_stages.json`，当前批次包含 126 段。start 包含，stop 不包含。原始 stage 标记当前观测，action[t] 对应下一帧状态，因此以 stage[t+1] 给动作配文本，末帧沿用回位标签。训练时从源文件动态构造相同窗口，索引用于人工核对。每个 16 步窗口仅保留同阶段动作，短段重复末动作并用 is_pad 屏蔽补齐项。

按完整 seed 划分，17 条训练轨迹共 4,964 帧，验证 seed 19–22 共 1,168 帧。仅用训练集计算统计量。6,132 帧仍来自 21 条示范。图像按左腕、右腕、全局顺序缩放到 320×180，状态按左右臂各 6 个关节加 1 个反馈开度排列。动作使用训练集 min/max 归一化。

## 01.1 · TinyVLA 增量依赖

如果环境尚未创建，先执行 `conda create -n RoboTwin_TinyVLA --clone RoboTwin_DP`。已有环境可直接运行最后两条检查命令。不要同时安装上游的全量 requirements.txt。以下组合已在基于克隆环境的临时环境中验证导入和 BF16 计算，模型权重另用下一步检查。

```bash
conda activate RoboTwin_TinyVLA
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
DS_BUILD_OPS=0 python -m pip install --no-build-isolation -r XPolicyLab/policy/TinyVLA/requirements_ws20.txt
python -m pip check
python XPolicyLab/policy/TinyVLA/01_1_check_env.py
```

## 01.2 · 本地权重与六阶段前向检查

已有模型文件可以跳过下载。首次下载前取消当前终端的离线模式，使用以下命令获取 400M 预训练模型。模型文件约 715 MiB，基础模型与 WS20 训练输出分开保存。

```bash
conda activate RoboTwin_TinyVLA
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
unset HF_HUB_OFFLINE
python - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="lesjie/Llava-Pythia-400M",
    local_dir="XPolicyLab/policy/TinyVLA/checkpoints/ws20-grasp_stages-b0-joint-0/pretrained_vlm",
    allow_patterns=["*.json", "*.safetensors"],
)
PYTHON
```

将 `lesjie/Llava-Pythia-400M` 的 JSON 文件和 `model.safetensors` 放在本目录的 `checkpoints/ws20-grasp_stages-b0-joint-0/pretrained_vlm/`。在仓库根目录运行以下命令。

```bash
conda activate RoboTwin_TinyVLA
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
HF_HUB_OFFLINE=1 python -u XPolicyLab/policy/TinyVLA/01_2_check_forward.py
```

从第一条验证轨迹的每个阶段取首帧，检查六条指令的分词是否不同。先用专家动作计算损失，再仅用三路图像、状态和文本推理，检查输出形状为 (1, 16, 14) 且数值有限。加噪使用 FP32，避免 BF16 舍入导致 DDIM 最后一步出现 NaN。该检查不更新参数，不执行动作，也不能证明模型学会了抓取或遵循指令。

## 02 · 训练

启动器自动复用本地权重，每次创建独立的时间戳目录。首次建议先跑 10 个更新步，确认反向传播和保存正常。

```bash
TINYVLA_STEPS=10 TINYVLA_SAVE_STEPS=10 bash XPolicyLab/policy/TinyVLA/02_train_ws20.sh 0
```

默认训练命令如下。

```bash
bash XPolicyLab/policy/TinyVLA/02_train_ws20.sh 0
```

参数 0 是 GPU 编号。默认批大小 2，训练 1000 个更新步，每 250 步保存。可通过 TINYVLA_BATCH、TINYVLA_STEPS、TINYVLA_SAVE_STEPS 修改。更新步数和训练代数含义不同。

### 另建独立的 10000 步实验

下面的命令按时间创建新实验，复用原始预训练权重，保留旧检查点。每个完整检查点在本机约 2.3 GiB，四次保存建议预留至少 12 GiB。训练前确认 GPU 0 空闲，避免同时启动两个使用同一 DeepSpeed 端口的任务。

```bash
conda activate RoboTwin_TinyVLA
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
D=XPolicyLab/policy/TinyVLA
NAME="grasp_stages_10k_$(date +%Y%m%d_%H%M%S)"
OUT="$D/checkpoints/ws20-${NAME}-b0-joint-0"
python "$D/01_check_ws20.py" &&
mkdir "$OUT" &&
BASE=$(cd "$D" && python -c 'from ws20_stages import pretrained_dir; print(pretrained_dir())') &&
ln -s "$BASE" "$OUT/pretrained_vlm" &&
test -f "$OUT/pretrained_vlm/model.safetensors" &&
TINYVLA_BATCH=2 TINYVLA_STEPS=10000 TINYVLA_SAVE_STEPS=2500 bash "$D/train.sh" ws20 "$NAME" b0 joint 0 0 >"$OUT/train.log" 2>&1
```

末尾两个 0 分别是训练种子与 GPU 编号。日志重定向后终端不会滚动，在另一终端用 `tail -f 实验目录/train.log` 查看。训练完成后检查 `trainer_state.json` 的 `global_step`、`checkpoint-10000/adapter_model.safetensors` 和 `non_lora_trainables.bin`。新实验的离线与闭环命令都使用 `"$OUT/checkpoint-10000"`。

## 02.1 · 10000 步实验与离线对照

实验目录为 `checkpoints/ws20-grasp_stages_10k-b0-joint-0`。该实验从原始预训练模型独立训练，未续接 1000 步的优化器状态。目录中的 `pretrained_vlm` 是指向原实验预训练目录的相对符号链接，移动实验时需一起保留。批大小为 2，每 2500 步保存。训练器随机有放回抽样，10000 步约为 4.03 倍训练帧数。两次实验的余弦学习率周期随总步数变化。

从仓库根目录运行下列命令复测，结果写入各检查点的 `ws20_offline.json`。

```bash
conda activate RoboTwin_TinyVLA
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
D=XPolicyLab/policy/TinyVLA
python "$D/02_1_eval_ws20_offline.py" "$D/checkpoints/ws20-grasp_stages-b0-joint-0/checkpoint-1000"
python "$D/02_1_eval_ws20_offline.py" "$D/checkpoints/ws20-grasp_stages_10k-b0-joint-0/checkpoint-10000"
```

脚本核对动作头、归一化统计量和 DDIM 已知噪声还原。训练在 100 个时间步中随机选取一步预测噪声，推理使用同一噪声时间表的 10 步子序列。已知噪声测试仅验证调度器计算。

验证场景 19～22 各阶段取首、中、末三帧，共 72 帧，等权统计下一步 12 个关节与两个开度的平均绝对误差。保持当前关节角的对照值用于判断一步误差量级。另固定场景 19 的首帧，分别用采样种子 0～4 比较六条指令与保持指令的差异，再固定保持指令与种子 0 的结果对比。单帧对照不能证明语言理解能力。

### 本机复测结果

7500 步模型使用 FP16 时，场景 19 首帧在视觉投影层 `gpt_neox.mm_projector.2` 出现非有限值。WS20 加载与合并 LoRA 现优先使用 BF16，不支持时回退 FP32。本机已用 BF16 重测下表五个检查点。训练过程中未改变精度。旧 FP16 离线结果另存为 `ws20_offline_fp16.json`。

| 更新步数 | 单步关节 MAE | 开度 MAE | 换指令的平均变化 | 换采样种子的平均变化 |
|---|---:|---:|---:|---:|
| 1000（独立短实验） | 29.40° | 11.89 mm | 0.285° | 34.228° |
| 2500 | 24.59° | 10.28 mm | 0.127° | 14.425° |
| 5000 | 20.29° | 8.46 mm | 0.117° | 8.457° |
| 7500 | 15.91° | 6.82 mm | 0.099° | 5.465° |
| 10000 | 15.48° | 6.31 mm | 0.088° | 5.176° |

最后两列仅用场景 19 首帧。换指令取五个采样种子上的平均值，换种子取 1～4 分别相对种子 0 的平均值。72 帧上直接保持当前关节角的单步误差为 0.184°。这里每阶段等量抽样，不能与 ACT、DP 全帧报告直接排名。

10000 步训练用时 75 分 9 秒。场景 19、采样种子 0 的两次 BF16 闭环都停在阶段 0 第 4 步。1000 步模型右指撞桌，10000 步模型左下指推挤 plug 线缆 10.07 mm，超过 5 mm 限制。两次均未进入接近阶段。复查日志见 10000 步实验目录下的 `train.log`、`offline.log` 和 `sim19.log`。

## 02.2 · 单条专家轨迹过拟合实验

用于检查模型能否记住固定场景的动作。从仓库根目录运行 [单轨迹脚本](02_2_overfit_ws20.sh)。若只想核对数据，在命令末尾加 `--check-only`。

```bash
conda activate RoboTwin_TinyVLA
bash XPolicyLab/policy/TinyVLA/02_2_overfit_ws20.sh
```

脚本从原始预训练模型开始，在 GPU 0 上仅使用 seed 19 的 292 帧和全部六条指令。归一化统计量也只取这条轨迹。批大小为 2，训练 3000 步，每 500 步保存一次。六个检查点建议预留 16 GiB。每次新建带时间戳的 `checkpoints/ws20-overfit_seed19_*-b0-joint-0/`。

训练结束后依次对六个检查点评估同一条轨迹的全部 292 帧。查看实验目录下的 `overfit.csv`，先看默认位姿关节误差，再比较整条轨迹的关节与夹爪开度误差。各阶段结果保存在对应检查点的 `ws20_offline.json`。这次使用训练数据评估，不能据此判断新场景成功率。离线复测可将 02.1 中的路径换成具体检查点，脚本从实验统计文件识别训练轨迹。

## 03 · 仿真闭环

训练完成且环境具备 SAPIEN、mplib 等仿真依赖后，使用实际生成的 checkpoint 目录。下例假设已训练至 1000 步。

```bash
python XPolicyLab/policy/TinyVLA/03_eval_ws20_closed_loop.py \
    XPolicyLab/policy/TinyVLA/checkpoints/ws20-grasp_stages-b0-joint-0/checkpoint-1000 \
    --seed 20 --steps 450 --view close
```

复用 DP 脚本的仿真执行、三相机小窗和碰撞诊断，不加载 DP 权重。终端打印每次指令切换。当前测试覆盖真实数据边界、人工构造的阶段反馈及仿真接口。1000 步模型已跑过闭环，seed 19 在阶段 0 第 4 步右指撞桌。尚未统计多场景成功率。固定阶段顺序仍可能让模型依赖视觉位置判断任务，后续可用相同观测替换文本进行对照。


## 04 · 常见问题

| 现象 | 检查方法 |
|---|---|
| 大量 `embed_out` 新初始化提示 | 基础视觉语言模型不带 WS20 动作头。检查后续 LoRA 合并日志，再运行 02.1 逐项比对动作头 |
| 找不到 `dataset_stats.pkl` | 传入具体检查点，并保留上一级实验目录中的统计量。移动权重时一并检查 `pretrained_vlm` 链接，必要时用 `--base` 指定目录 |
| 时间到仍未切换阶段 | 先核对上方表格的双侧条件和连续帧数。`--timeout` 是单阶段步数上限，`--steps` 是整次运行上限 |
| 训练损失下降，机械臂仍乱动 | 先看离线误差和 `controls`。固定观测和噪声比较指令，再固定指令比较噪声。最后用相同场景和采样种子复测闭环 |
| 碰撞或掉件 | 在检查点的 `grasp_diagnostics/` 查看带时间戳的 CSV。字段含义见 [DP 抓取诊断](../DP/README_WS20.md)，两者共用仿真执行代码 |
