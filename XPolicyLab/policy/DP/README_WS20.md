# WS20 · Diffusion Policy 双臂抓取操作指南

[DP 原始说明](README.md) · [算法原理和工业案例](../../policy_guides/02_DP.md)

## 已有 100 代权重，直接运行

在仓库内打开终端，执行以下命令。以下步骤只使用仿真。要复现右爪接触 socket 的现场，用 seed 20。要和 ACT 对照，把场景种子改成 19，并保持采样种子为 0。

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate RoboTwin_DP
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
D=XPolicyLab/policy/DP
RUN="$D/checkpoints/ws20_grasp_21_ep100"
python -u "$D/05_eval_ws20_closed_loop.py" "$RUN" --seed 20 --sampling-seed 0 --steps 300 --view right
```

[仿真操作图解与快捷键](../../../RoboTwin/docs/WS20_SAPIEN操作指南.md) · [专家数据采集](../../../RoboTwin/README.md)

| 现场现象 | 优先检查 |
|---|---|
| 同一场景每次动作不同 | 固定 `--sampling-seed`。闭环的 `--seed` 控制场景，离线脚本的 `--seed` 控制扩散采样 |
| 还没碰到工件就停下 | 读终端的碰撞部件对，按 4 或 5 检查相机与前臂 |
| 夹爪闭合后工件仍在支座上 | 看 `grasp_diagnostics/` 中最新 CSV，比较两指受力、TCP 抬升和工件抬升，参考 05.1 |
| 想判断动作融合是否拖慢抬升 | 固定两个种子，再加 `--first-only` 做对照 |
| 准备重训 | 从 01 开始。下面重训命令使用新目录，评估示例默认读取已保留的历史实验 |

## 运行脚本与执行顺序

WS20 专用运行脚本统一使用两位数字前缀。按下表顺序运行，已有权重可以直接进入 04 或 05。

| 顺序 | 脚本文件名 | 用途 | 状态 |
|---|---|---|---|
| 01 | `01_check_env.py` | 检查 Python 环境、CUDA、DP 依赖和仿真依赖 | 已通过 |
| 02 | `02_check_dataset.py` | 适配 WS20 数据，核对三路相机、14 维状态与动作、时间对齐和数据划分 | 全量检查通过 |
| 03 | `03_train_ws20.py` | 训练 DP，保存权重、归一化统计与训练配置 | 已续训至 100 代 |
| 04 | `04_eval_ws20_offline.py` | 在验证集上对比专家轨迹与模型预测 | 已完成 4 条验证轨迹 |
| 04.1 | `04_1_diagnose_ws20.py` | 诊断归一化、观测响应、采样波动及去噪误差 | 已完成 |
| 05 | `05_eval_ws20_closed_loop.py` | 在 SAPIEN 中使用实时观测进行闭环推理 | 已复测 seed 20，抓取未完成 |

原有算法源码保留在 `diffusion_policy/`。通用入口 `train.py`、`train.sh` 和 `eval.sh` 沿用原名。WS20 训练产物保存到 `checkpoints/<实验名称>/`。

## 01 · 环境检查

在仓库根目录运行 [01_check_env.py](01_check_env.py)。检查只导入依赖、加载本地策略和数据集模块，并在 GPU 上执行小规模矩阵计算，不启动训练或仿真。

```bash
conda activate RoboTwin_DP
export PYTHONNOUSERSITE=1
python XPolicyLab/policy/DP/01_check_env.py
```

如果本机还没有该环境，先执行 `conda create -n RoboTwin_DP --clone RoboTwin`，再激活新环境。在从 RoboTwin 克隆的 RoboTwin_DP 环境中，补装以下依赖后，策略和数据集导入、RTX 5070 Ti 的 CUDA 计算及 `pip check` 均已通过。保留 NumPy 1.26.4 和 PyTorch 2.11.0+cu128，避免直接运行原始 install.sh 覆盖版本。

```bash
python -m pip install diffusers==0.11.1 huggingface_hub==0.25.2 zarr==2.18.3 numcodecs==0.13.1 numba==0.60.0 hydra-core==1.3.2 omegaconf==2.3.0 dill==0.3.8 wandb==0.32.0
python -m pip check
```

## 02 · 数据适配与验证

在仓库根目录运行 [02_check_dataset.py](02_check_dataset.py)。默认读取 `RoboTwin/data/ws20_15hz/20261230_175133_grasp_50`，也可在脚本名后指定其他批次目录。脚本只读 HDF5，逐帧解码后释放图像，不生成数据副本。

```bash
conda activate RoboTwin_DP
export PYTHONNOUSERSITE=1
python XPolicyLab/policy/DP/02_check_dataset.py --full
```

省略 `--full` 时仅抽检每条轨迹首、中、尾的图像窗口。两种模式都检查 15 Hz 时间戳、六个抓取阶段、状态与动作维度、数值范围和相邻帧对齐。

- 三路相机依次为头部、左腕和右腕。每路输入连续 3 帧 RGB，缩放至 320×180，像素映射至 [0, 1]。
- 14 维向量按左臂 6 关节、左夹爪、右臂 6 关节、右夹爪排列。关节单位为弧度，夹爪范围为 [0, 1]。
- 以时刻 t 为当前帧，观测覆盖 t−2 至 t，动作窗口覆盖 t−2 至 t+5。DP 从窗口取 `action[2:8]` 共 6 步。原始记录的 `action[t]` 已对应 `state[t+1]`，无需再次移位。越界位置复制本条轨迹首帧或末帧。
- 沿用 ACT 的划分规则，按 seed 升序将最后五分之一（向下取整，至少一个）留作验证。同一 seed 的窗口始终在同一集合。

默认批次全量检查通过。共 21 条轨迹、6,132 帧，三路共 18,396 张图像。训练集 17 条、4,964 帧，验证集 4 条、1,168 帧（seed 19、20、21、22），与 ACT 的 ws20_grasp_21_ep30 记录一致。

## 03 · 训练 DP

在仓库根目录执行以下命令。输出目录必须是新目录，避免覆盖已有实验。

```bash
conda activate RoboTwin_DP
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
DP30="XPolicyLab/policy/DP/checkpoints/ws20_grasp_21_ep30_$(date +%Y%m%d_%H%M%S)"
python -u XPolicyLab/policy/DP/03_train_ws20.py \
    RoboTwin/data/ws20_15hz/20261230_175133_grasp_50 \
    "$DP30" \
    --epochs 30 --batch 8 --stride 5
```

每隔 5 帧取一个窗口，窗口内部仍为连续帧。三路 ResNet18 独立编码，条件 U-Net 学习预测噪声。训练集拟合状态和动作的归一化参数。验证使用固定噪声和 EMA 权重。显存不足时可将 batch 降至 4，并更换输出目录。

`run.json` 记录配置和数据划分，`metrics.csv` 记录逐代去噪损失。验证损失最低的权重保存为 `policy_best.pt`，最后一代保存为 `policy_last.pt`，两者均包含归一化参数。去噪损失不能直接与 ACT 的动作误差比较。

### 从第 30 代继续到第 100 代

在仓库根目录执行。第二个位置参数是新输出目录，`--resume` 指向只读的来源实验。`--epochs` 指目标总代数，以下命令新增 70 代。同一终端优先使用刚训练的 `$DP30`，未设置时读取历史 30 代实验。后续评估新模型时，把示例中的历史目录换成新生成的目录。

```bash
conda activate RoboTwin_DP
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
python -u XPolicyLab/policy/DP/03_train_ws20.py \
    RoboTwin/data/ws20_15hz/20261230_175133_grasp_50 \
    "XPolicyLab/policy/DP/checkpoints/ws20_grasp_21_ep100_$(date +%Y%m%d_%H%M%S)" \
    --resume "${DP30:-XPolicyLab/policy/DP/checkpoints/ws20_grasp_21_ep30}" \
    --epochs 100 --batch 8 --stride 5 --save-every 10
```

旧实验只有末代 EMA 权重，首次续训以它初始化模型，重新开始 AdamW 和 EMA 计数，保留原有日志及历史最佳权重。该实验与从头连续训练 100 代存在差异。

从第 40 代起，每 10 代及训练结束时更新 `policy_last.pt` 和滚动断点 `resume.pt`。完整断点包含训练模型、EMA、优化器、更新次数、历史最佳权重及 PyTorch CPU/GPU 随机状态。保存期间建议留出 8 GiB 可用空间。若中断，指定 `--resume` 为已有完整断点的实验目录，并为输出选择另一个新目录。恢复以最后成功写入的断点为准。若首个断点尚未写入，仍从原 ep30 目录开始。

## 04 · 离线轨迹对比

本次训练共 30 代，验证去噪损失从 0.99265 降至 0.03669，最低值出现在第 30 代。使用该轮 EMA 权重和验证集录制的三路图像、历史关节状态进行预测，预测结果不回写仿真。

```bash
conda activate RoboTwin_DP
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
python -u XPolicyLab/policy/DP/04_eval_ws20_offline.py \
    XPolicyLab/policy/DP/checkpoints/ws20_grasp_21_ep30
xdg-open XPolicyLab/policy/DP/checkpoints/ws20_grasp_21_ep30/offline_comparison/
```

默认扩散采样随机种子为 0，批大小为 32。每次运行会更新同名结果。每条轨迹的 PNG 和 CSV 对比下一帧专家动作与 DP 预测，蓝色为专家，橙色为 DP。先看最下排左右夹爪在 Close 阶段的闭合时机，再看 Approach 阶段关节曲线是否偏离。

`summary.json` 中的 `next_frame` 使用全部验证帧，可与 ACT 的同名指标对照。`six_steps` 每隔 5 帧取一个完整的六步窗口，排除末尾需要补齐的窗口。ACT 的窗口长 15 步，两者的多步误差不宜直接排名。`hold` 表示假设关节和夹爪一直保持当前状态。夹爪按归一化值乘 80 mm 换算。

本次 1,168 帧单步平均绝对误差为关节 11.112°、夹爪 9.671 mm。相同验证集上 ACT 为 1.104°、0.589 mm。DP 在 232 个完整六步窗口上的误差为 11.796°、9.840 mm。静止阶段也有明显偏差。建议先在同一静止观测上重复采样，再对比训练轨迹与验证轨迹的预测误差，排查采样波动与拟合问题。

## 04.1 · 预测误差排查

在 RoboTwin_DP 环境、仓库根目录执行以下命令。结果写入权重目录的 `diagnosis.json`，包含每个样本的 seed、阶段和帧号。不会修改权重。

```bash
PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 python -u XPolicyLab/policy/DP/04_1_diagnose_ws20.py \
    XPolicyLab/policy/DP/checkpoints/ws20_grasp_21_ep30
```

对每条轨迹的六个阶段各取一个符合训练步幅的中间窗口，共 102 个训练窗口和 24 个验证窗口。各阶段等权，和 04 的全帧统计口径不同。以下为第 30 代权重的单步诊断结果。

| 对照实验 | 关节 | 夹爪 |
|---|---:|---:|
| 训练窗口 MAE | 11.05° | 9.44 mm |
| 验证窗口 MAE | 10.22° | 12.31 mm |
| seed 19 第 15 帧重复 32 次，各维标准差的均值 | 7.01° | 7.38 mm |
| 上述 32 次预测取均值后相对专家的 MAE | 7.21° | 8.11 mm |
| 全部抽样窗口 DDPM MAE | 10.90° | 9.99 mm |
| 相同初始噪声、100 步 DDIM MAE | 19.94° | 11.43 mm |

- 状态与动作归一化往返最大绝对误差约 1.2×10⁻⁷（原始单位）。固定噪声时，缓存观测特征与直接调用策略的首步输出一致。
- 保持噪声不变，将同一轨迹的观测错开三个阶段。只替换图像时关节预测平均变化 7.68°，只替换状态时变化 13.60°。这说明两路输入都会影响预测，尚不能证明模型学会了定位工件。
- 给专家动作加已知噪声，在扩散步 90 用真实噪声还原，关节误差低于 0.001°。换成网络估计的噪声后误差为 12.22°。这是单个噪声等级的重建测试，不能当成完整逆扩散轨迹的误差。
- 当前权重在训练样本上也有明显误差。下一步建议固定一条训练轨迹做小样本拟合实验，每隔固定更新步数测量相同窗口的实际动作 MAE 和静止帧波动，确认能否学准后再扩大训练。

## 第 100 代复测

第 30 代 EMA 权重重新初始化优化器后续训 70 代。最低验证损失 0.010282 出现在第 100 代。使用与第 30 代一致的验证轨迹（seed 19–22）、采样种子 0、批大小 32，共 1,168 帧和 232 个完整六步窗口。

| 指标 | DP 30 代 | DP 100 代 | ACT 30 代 |
|---|---:|---:|---:|
| 单步关节 MAE | 11.112° | 1.051° | 1.104° |
| 单步夹爪 MAE | 9.671 mm | 0.457 mm | 0.589 mm |
| 六步关节 MAE | 11.796° | 1.113° | 未按六步评估 |
| 六步夹爪 MAE | 9.840 mm | 0.566 mm | 未按六步评估 |

seed 19 第 15 帧重复采样 32 次，关节和夹爪平均标准差分别降至 0.646° 和 0.277 mm。四条轨迹的双爪闭合中点均与专家同帧或提前一帧。闭合阶段夹爪 MAE 仍有 1.890 mm。六步保持当前状态的基线为 1.331° 和 0.309 mm，DP 的关节预测优于该基线，夹爪误差仍较高。下一步用 seed 19 闭环检查接近过程的相机干涉、夹爪闭合和双件抬升。

```bash
conda activate RoboTwin_DP
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
D=XPolicyLab/policy/DP
RUN="$D/checkpoints/ws20_grasp_21_ep100"
python "$D/04_eval_ws20_offline.py" "$RUN" --seed 0 --batch 32
python "$D/04_1_diagnose_ws20.py" "$RUN"
xdg-open "$RUN/offline_comparison/seed_19.png"
```

## 05 · SAPIEN 仿真闭环推理

在仓库根目录运行。默认加载实验目录中的 `policy_best.pt`，场景种子 19 与此前 ACT 测试一致。

```bash
conda activate RoboTwin_DP
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
python -u XPolicyLab/policy/DP/05_eval_ws20_closed_loop.py \
    XPolicyLab/policy/DP/checkpoints/ws20_grasp_21_ep100 \
    --seed 19 --sampling-seed 0 --steps 300 --view right
```

策略使用实时三路图像和双臂状态，开局用首帧补满 3 帧历史。每步重新预测 6 步动作，对重叠预测按目标时刻取平均。`--first-only` 可关闭融合。300 步对应 20 秒仿真时间，实际耗时受 100 步扩散采样和渲染影响。

按 1～5 切换斜俯视、正面、近景、左侧、右侧，P 暂停或继续。沿用 ACT 闭环的 5 mm 线缆推挤阈值和刚体碰撞检查。发生碰撞时冻结现场，按 P 退出。步数用完后仍需根据工件抬升和接触情况判断抓取效果。

### 05.1 · 抓取阶段诊断

使用上面的闭环命令，将场景改成 `--seed 20` 即可复测。诊断默认开启，只读仿真状态，不向策略提供工件位置，不改变碰撞规则。每次运行在权重目录下的 `grasp_diagnostics/` 新建带场景种子、采样种子和时间戳的 CSV。每秒仿真时间记录 30 次，每次左右臂各一行，包含碰撞停止帧。终端的 `155.1` 表示第 155 个控制步的第 1 个物理子步。

| 字段 | 含义 |
|---|---|
| `center_axis_mm`、`radial_x/y/z_mm` | 两胶垫几何中点到当前接插件轴线的最短距离及世界系分量，向量由轴线指向中点 |
| `tcp_height_mm`、`height_minus_nominal_mm` | TCP 离桌高度及相对默认抓取高度 30 mm 的差。专家也可采用 32、34 mm |
| `tilt_deg` | 工具 Z 轴与当前接插件 Z 轴的夹角，平行为 0° |
| `yaw_vs_sleeve_deg` | 工具 X 轴相对护套出线方向绕接插件轴的角度，按 180° 对称折算。专家也会为避障调整腕角 |
| `drift_x/y/z_mm`、`drift_xy_mm`、`peak_xy_mm`、`drift_deg` | TCP 相对闭合基准的世界系位移、水平位移、水平峰值及三维旋转角 |
| `opening_mm`、`up_N`、`down_N`、`lift_mm` | 实际开度、上下指胶垫法向力和工件抬升量 |

左右夹爪独立跟踪。任一胶垫法向力超过 0.01 N 时标记首次接触。单侧两指平均行程首次超过 2 mm 时，以前一物理帧的 TCP 为基准，到行程回落至 1 mm 或工件抬升超过 5 mm 时结束。此为诊断窗口，可能包含下降末段和初始抬升。窗口外漂移为 NaN。碰撞时先写入 `stop_reason`，再冻结现场。先看闭合起点是否已偏心，再看漂移方向、接触力与偏心变化是否一致。

#### seed 20 复测（100 代，采样种子 0，融合窗口 6）

无窗口运行复现第 155 步第 2 子步左上刚性指体与 plug 相交。左臂第 133 步开始闭合时偏心 0.50 mm、倾角 0.15°。停止时 TCP 相对基准横移 4.88 mm、上移 6.51 mm，plug 只上移 0.66 mm，双指法向力为 1.34 N 和 0 N。右臂 TCP 上移 7.38 mm，socket 上移 0.90 mm。两臂均出现工具上移而工件未同步跟随的现象，不能仅凭此确定漂移是唯一原因。

### 05.2 · 上提时允许轻擦

DP 闭环默认使用 `--lift-tolerance-mm 0.5`。设为 `0` 可恢复原来的严格检查。此实验参数按模拟胶垫厚度限制在 0～1.7 mm，不代表实物允许的变形量。

每只手单独判断。当平均单指行程超过 2 mm 且TCP 比最近 0.2 秒窗口的最低点高至少 0.5 mm、距窗口最高点回落不超过 0.5 mm 时，若刚性指体与本臂的接插件网格相交，沿该指张开方向虚拟外移 0.5 mm 重新检查。若相交消失则记录“上提轻擦”并继续，否则冻结。复查完立即恢复查询网格，仿真中不实际移动手指。该距离表示指定方向的退让量，与面板上的 FCL 局部深度含义不同。

放行只改变停止判据，不产生额外物理支撑力。观察两指法向力与工件抬升，避免把空提误认为成功。下降、静止闭合、相机自碰撞、其他刚体以及专家采集的判据保持原样。

### 05.3 · 刚性指体参与接触求解

DP 闭环在独立的 PhysX 抓取场景中开启 `rigid_fingers=True`。每指保留原有的滑动驱动、等效质量和胶垫，并按 PGI 的 CAD 轮廓增加 7 个凸分块。凸分块只与接插件进行动力学接触，受力可改变指位和接插件运动。手臂仍按给定的关节轨迹移动。FCL 保留原始三角网格检查和 05.2 的上提复查。ACT 和专家采集沿用原有默认配置。

`ws20.json` 中的 `rigid_finger` 静摩擦系数 0.30、动摩擦系数 0.20 是未标定的试验值。CSV 的 `up_N/down_N` 为每指作用于接插件的平均法向力总量，`rigid_up_N/rigid_down_N` 为指体贡献，`pad_up_N/pad_down_N` 为胶垫贡献。指体分量超过 0.01 N 会打印“刚性指体受力”。这些值是仿真接触冲量换算的结果。

从仓库根目录执行 `python RoboTwin/scripts/ws20/check_finger_contact.py` 可做无渲染对照。上下指各平移 3 mm，距刚性指面 1 mm 且位于胶垫范围外的自由球应移动约 2 mm。关闭刚性分块时自由球应保持静止。此测试只验证接触响应，不衡量夹持成功率。

独立测试另用 plug 和 socket 的实际 CAD 凸分块，在无重力、无线缆和支座的环境下验证上下指。启用指体后，两种工件的 X 向位移幅值为 2.67～3.08 mm，关闭时均为 0 mm。

第 100 代 seed 20、采样种子 0 的无窗口复测在第 157 步第 1 子步停止，FCL 检测到右上指与 socket 相交。右上指胶垫法向力 1.27 N、刚性指体法向力 0 N，右下指为 0 N，socket 抬升约 0.81 mm。此处 FCL 原始网格与 PhysX 凸分块、离散求解的接触结果仍有差异，尚未完成抓取。
