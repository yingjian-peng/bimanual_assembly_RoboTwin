# 双臂装配项目的策略训练与推理

[返回工程首页](../README.md) · [五种机器人策略学习与工业复现指南](policy_guides/README.md) · [仿真与数据采集](../RoboTwin/README.md)

**WS20 双臂抓取操作指南**　[ACT](policy/ACT/README_WS20.md) · [Diffusion Policy](policy/DP/README_WS20.md) · [TinyVLA](policy/TinyVLA/README_WS20.md)

本项目将仿真和策略分开维护。RoboTwin 负责创建场景、执行专家动作、记录示范和判断任务是否成功。XPolicyLab 负责将示范转换成训练数据、训练策略，并在评估时根据观测预测动作。

目前已在原目录结构下完成 ALOHA 双臂抓瓶实验。后续目标是让 UR3 和 UR3e 分别夹持轴与空心轴，协同完成插装。当前抓瓶权重只用于验证仿真流程，尚未适配这套真机。

## 从双臂抓瓶实验开始

本机基线使用 `demo_test` 配置下的 50 条 `pick_dual_bottles` 示范。每条示范包含头部、右腕、左腕三路彩色图像，以及双臂和夹爪的状态与动作。预览视频只显示头部画面，训练使用三路图像。

| 环节 | 输入与输出 | 代码入口 |
| --- | --- | --- |
| 采集 | 专家在仿真中执行抓瓶动作，每次成功示范保存为一个 HDF5 文件 | [采集脚本](../RoboTwin/collect_data.sh) |
| 转换 | 解码三路图像，缩放至 640 × 480，整理关节状态和目标动作 | [转换程序](policy/ACT/detr/process_data.py) |
| 训练 | 根据当前图像和状态，学习预测接下来 50 步的动作，每步 14 维 | [训练脚本](policy/ACT/train_demo.sh) |
| 推理 | 策略接收新观测并预测动作，仿真环境执行动作后返回下一次观测 | [模型接口](policy/ACT/model.py) · [执行循环](policy/ACT/deploy.py) |

这里的 14 维对应左右臂各 6 个关节和各 1 个夹爪。更换机器人时还要核对关节顺序、夹爪开合方向和数值范围。

### 检查本机数据

从工程根目录执行以下命令。请先激活已安装训练依赖的环境。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
ls RoboTwin/data/demo_test/pick_dual_bottles/aloha_agilex/data/*.hdf5 | wc -l
cd XPolicyLab/policy/ACT
cat TASK_CONFIGS.json
```

本机基线应有 50 个原始文件，索引中的 `num_episodes` 应为 50，`camera_names` 应包含 `cam_head`、`cam_right_wrist` 和 `cam_left_wrist`。新克隆的仓库不包含这些数据和索引。

### 复用已转换的数据训练

在上一步的 ACT 目录中，确认索引所指的训练数据存在后，可按以下参数重新训练。每次使用独立的输出目录，避免覆盖原实验。

```bash
EPOCHS=1000 SAVE_FREQ=500 \
ACT_RUN_DIR="checkpoints/act_$(date +%Y%m%d_%H%M%S)" \
bash train_demo.sh demo_test pick_dual_bottles aloha_agilex joint 0 0
```

最后两个参数依次为随机种子和显卡编号。每 500 轮保存一次阶段权重，另存验证损失最低的 `policy_best.ckpt` 和最后一轮的 `policy_last.ckpt`。推理时保留同一次训练生成的 `dataset_stats.pkl`，用于状态和动作的归一化与还原。

### 目录调整后的限制

当前 `RoboTwin/` 与 `XPolicyLab/` 在同一级。重新转换数据前，需要将 [ACT 转换程序](policy/ACT/detr/process_data.py) 的原始数据路径指向 `RoboTwin/data/`，将[公共数据工具](utils/process_data.py) 的机器人配置路径指向 `RoboTwin/env_cfg/`。仿真评估入口仍有脚本按旧的嵌套目录寻找策略服务。以上路径适配完成前，请保留已有的转换数据和训练结果。

<a id="-deployment-flow"></a>

## 推理与新策略接入

[策略服务](setup_policy_server.py) 加载指定策略的模型。环境客户端通过 [通信模块](client_server/) 发送观测、获取动作并执行。每个回合开始时应重置策略，避免上一回合的动作序列影响新任务。

保留的策略包括 [ACT](policy/ACT/)、[DP](policy/DP/)、[SmolVLA](policy/SmolVLA/)、[TinyVLA](policy/TinyVLA/) 和 [Pi_05](policy/Pi_05/)。目前仅用 ACT 验证了抓瓶流程。

开发新策略时，从 [自研策略模板](templates/demo_policy/) 开始。

1. 在本目录运行 `bash scripts/create_policy.sh 新策略名`，脚本会在 `policy/` 下创建新目录并自动填写 `deploy.yml` 中的策略名。已有目录不会被覆盖。
2. 按 [模型基类](model_template.py) 实现观测更新、动作预测和重置接口。让 `deploy.yml` 中的 `policy_name` 与目录名一致。
3. 离线读取图像时使用 `decode_image_bit`。服务传给模型的图像已经是 RGB，避免重复交换颜色通道。
4. 新增机器人时，核对[仿真机器人配置](../RoboTwin/env_cfg/robot/_robot_info.json)和[训练维度配置](utils/robot/_robot_info.json)。先验证动作维度、相机顺序和回合重置，再进入仿真评估。

<a id="official-lerobot-conversion"></a>

## 数据管理与格式转换

| 文件位置 | 管理方式 |
| --- | --- |
| `policy/` 下的源码、训练脚本和部署配置 | 纳入 Git |
| `templates/`、`scripts/`、`utils/`、`client_server/`、`tests/` | 纳入 Git |
| `RoboTwin/data/` 下的示范、`RoboTwin/eval_result/` 下的评估结果 | 本机保存 |
| `policy/ACT/processed_data/`、`policy/ACT/TASK_CONFIGS.json` | 本机保存 |
| `policy/DP/data/`、`policy/TinyVLA/data/` 下的转换数据和阶段索引 | 本机生成，不提交 |
| ACT、DP、TinyVLA 各自的 `checkpoints/` | 本机保存预训练模型、训练断点、归一化统计量、曲线、诊断 CSV 和评估报告 |
| 各策略的 `README_WS20.md`、依赖清单和 `policy_guides/` | 纳入 Git，记录复现命令和关键结果 |

新克隆的仓库不包含示范和权重。训练前按 [RoboTwin 说明](../RoboTwin/README.md) 采集 HDF5 或复制已有批次。直接评估时，请在本机恢复对应实验目录并检查数据路径。TinyVLA 的预训练目录可能是符号链接，迁移时需要一并复制目标文件。

三个闭环入口共用 RoboTwin 的相机显示和碰撞检查。TinyVLA 还调用 DP 的仿真脚本。提交涉及这些接口的修改时，一并核对 `RoboTwin/scripts/ws20/ws20_frames.py`、`RoboTwin/envs/custom/_ws20_contact.py`、`RoboTwin/envs/custom/_ws20_grip.py` 与 `RoboTwin/assets/custom/b0/ws20.json`。提交前用 `git diff --cached --stat` 核对范围。

其他策略如需 LeRobot 数据，可参考 [2.1 版转换工具](scripts/transform_lerobot_v21_format.py)和 [3.0 版转换工具](scripts/transform_lerobot_v30_format.py)。使用前核对目标策略要求的版本、相机字段和输入路径。ACT 抓瓶实验直接使用转换后的 HDF5 数据。

## 来源与许可

本模块基于 [XPolicyLab 社区原项目](https://github.com/XPolicyLab/XPolicyLab) 修改，保留 [Apache 2.0 许可证](LICENSE)。研究引用请参阅 [XPolicyLab 原论文](https://arxiv.org/abs/2608.09892)。各策略及其第三方组件的许可证见对应目录。
