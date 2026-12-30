# RoboTwin 官方任务与 ALOHA 抓瓶基线

[返回 WS20 仿真首页](../README.md) · [完整目录索引](../README.md#文件结构)

本页命令在 `RoboTwin/` 目录执行。这里的安装脚本、相机预设和采集参数用于官方任务。WS20 使用独立的场景和采集脚本。

## 如何阅读仿真环境代码

[官方示例](../envs/official/) 中保留四个任务。建议先读任务的 `load_actors`、`play_once` 和 `check_success`，依次了解场景创建、专家动作和成功判定。

| 任务 | 可借鉴的动作 |
| --- | --- |
| [双臂抓瓶](../envs/official/pick_dual_bottles.py) | 两臂分别抓住物体并移动到目标位置，作为训练与评估基线 |
| [调整瓶子](../envs/official/adjust_bottle.py) | 根据物体初始姿态选择机械臂，抓取并调整方向 |
| [交接方块](../envs/official/handover_block.py) | 两臂交接物体，利用功能点对齐目标后放置 |
| [双臂抬锅](../envs/official/lift_pot.py) | 两臂抓住同一物体的不同接触点，协同抬升。需要额外的 `060_kitchenpot` 模型 |

上述官方任务采集和评估时只填任务名，例如 `pick_dual_bottles`，无需添加目录前缀。自定义任务请避开官方任务名和公共模块名，重名时优先加载公共模块和官方任务。

四个任务共用[任务基类](../envs/_base_task.py)、[全局配置](../envs/_GLOBAL_CONFIGS.py)、[相机](../envs/camera/)、[机器人与规划器](../envs/robot/)和[场景工具](../envs/utils/)。[模型工具](../envs/model_utils.py)用于枚举物体模型编号。

新增轴孔装配任务时，在[自定义任务目录](../envs/custom/)中创建 `shaft_hole_assembly.py`，定义同名任务类，使用 `from envs._base_task import Base_Task` 导入基类，补充[任务指令](../description/task_instruction/)和[物体描述](../description/objects_description/)，再更新[评估任务清单](../env_cfg/eval/all_tasks.yml)与[最大执行步数](../env_cfg/task_config/_eval_step_limit.yml)。[指令生成器](../description/utils/generate_episode_instructions.py)会根据每条轨迹的物体和动作信息填充模板。

## 先回放一条已有示范

以下命令均从本目录执行。先激活已配置的仿真环境。如果本机已有抓瓶数据，可以直接查看第 0 条轨迹，无需重新采集。

```bash
python visualize_data.py 0
```

[回放工具](../visualize_data.py) 同步显示左腕、头部、右腕三路图像，以及双臂关节角度和夹爪状态。空格暂停或继续，`a` 和 `d` 逐帧后退和前进，`r` 重播，`q` 或 Esc 退出。查看其他任务时使用 `--file` 指定 HDF5 文件。

此前录制的 50 条抓瓶示范都包含额外的前置相机数据（`cam_third_view`）。当前采集配置已关闭该视角，修改配置不会改变历史文件。回放工具和 ACT 转换程序只使用头部与双腕三路图像。

预览录像只显示头部画面。要判断两侧腕部相机有没有记录到抓取过程，请回放 HDF5 文件。

## 准备仿真环境

- **已有环境**。运行 `python scripts/test_render.py`，出现 `Render Well` 表示渲染测试通过。该测试不检查机器人模型和运动规划配置。
- **首次安装**。先查看[依赖清单](../scripts/requirements.txt)和[安装脚本](../scripts/_install.sh)。脚本使用同级目录中的 XPolicyLab，还会修改环境里的 SAPIEN 和 MPLib 文件。建议在独立环境中执行 `bash scripts/_install.sh`。清单固定了 PyTorch 2.4.1，原抓瓶实验使用 Python 3.11 和 PyTorch 2.7.1 CUDA 12.8，已有可用环境时无需重新安装。
- **首次下载资源**。缺少官方机器人和物体模型时，可用 `bash scripts/_download_assets.sh` 下载并解压完整资源。抓瓶任务使用 `aloha-agilex` 和 `001_bottle` 的 13、16 号模型。
- **移动工程后**。如运动规划配置仍指向旧目录，在本目录运行 `python scripts/update_embodiment_config_path.py`。该脚本会从模板重新生成本机配置，运行前先检查是否手动修改过生成文件。

## 采集双臂抓瓶示范

[任务代码](../envs/official/pick_dual_bottles.py) 在桌面两侧随机放置瓶子，再按预设的抓取和移动步骤控制双臂。成功判定检查两个瓶子的功能点是否都到达指定区域，并达到要求的高度。

建议首次只采一条，使用新配置名隔离实验。下面的命令会在目标文件已存在时保留原文件。

```bash
cp -n env_cfg/task_config/demo_test.yml env_cfg/task_config/grasp_trial.yml
```

打开 `env_cfg/task_config/grasp_trial.yml`，将 `episode_num` 改为 `1`。希望观察仿真窗口时，将 `render_freq` 改为 `10`。保存后运行以下命令。

```bash
bash collect_data.sh pick_dual_bottles grasp_trial 0
```

三个参数依次为任务名、配置文件名（省略扩展名）和显卡编号。[采集程序](../scripts/collect_data.py) 先搜索成功的随机种子并记录运动轨迹，再回放轨迹写入数据。写入阶段会关闭实时窗口，窗口关闭后可通过终端日志确认进度。

```bash
python visualize_data.py --file data/grasp_trial/pick_dual_bottles/aloha_agilex/data/episode_0000000.hdf5
```

### 选择采集配置

[配置目录](../env_cfg/task_config/)中的四种预设都启用头部和双腕相机，关闭额外前置相机。它们使用独立的数据目录。

- `demo_one` 只采一条，适合调试。已有同名轨迹时，建议复制配置并换名。
- `demo_test` 对应本项目的 50 条抓瓶基线。保留该名称以匹配已有数据和 ACT 任务索引。
- `demo_clean` 是评估脚本的默认配置，使用固定背景和光照。
- `demo_randomized` 增加背景、光照、桌高和杂物变化，需准备相应资源。

[机器人资源映射](../env_cfg/task_config/_embodiment_config.yml)中的 `aloha-agilex` 对应模型目录。[环境配置](../env_cfg/aloha_agilex.yml)中的 `aloha_agilex` 对应[关节维度表](../env_cfg/robot/_robot_info.json)和数据目录名。新增机器人时，同步核对[策略侧维度表](../../XPolicyLab/utils/robot/_robot_info.json)。

[相机配置](../env_cfg/task_config/_camera_config.yml)保留 `D435`（320 × 240）和 `Large_D435`（640 × 480）。本地多任务评估默认使用 0 号显卡。

### 抓瓶基线参数

[原实验配置](../env_cfg/task_config/demo_test.yml) 保留了 50 条示范的采集设置。

| 参数 | 当前值 | 含义 |
| --- | --- | --- |
| `episode_num` | 50 | 目标成功轨迹数 |
| `render_freq` | 0 | 关闭实时窗口 |
| `save_freq` | 15 | 每隔 15 个仿真步保存一次观测 |
| `collect_data` | `true` | 回放并写入示范 |
| `collect_head_camera`、`collect_wrist_camera` | `true` | 启用头部和双腕三台模拟 D435 |
| `collect_front_camera`、`third_view` | `false` | 关闭额外的固定前置视角 |

## 官方任务的文件管理与训练衔接

采集结果位于 `data/<配置名>/<任务名>/<机器人名>/`。其中 `data/` 保存训练用的 HDF5 文件，`video/` 保存预览视频，`seed.txt` 记录成功种子。更改任务或相机设置后使用新配置名，避免复用旧种子和轨迹。

| 内容 | 保存位置 | 管理方式 |
| --- | --- | --- |
| 任务、机器人控制和规划代码 | [envs/](../envs/) | Git |
| 相机、机器人及采集配置 | [env_cfg/](../env_cfg/) | Git |
| 任务描述与指令生成 | [description/](../description/) | Git |
| 采集、评估和资源工具 | [scripts/](../scripts/) | Git |
| 自研装配模型 | [assets/custom/b0/](../assets/custom/b0/) 和 [dual_arm_model/](../../dual_arm_model/) | Git，共用一套模型 |
| 官方下载资源 | `assets/embodiments/`、`assets/objects/` 等 | 本机 |
| 示范、视频及评估结果 | `data/` 下的实验目录、`eval_result/` | 本机 |

数据检查通过后，按 [XPolicyLab 说明](../../XPolicyLab/README.md) 准备训练。两个模块现为同级目录，部分转换和评估脚本仍使用旧路径。已有实验的转换数据和模型权重请保留，直到新目录下的流程完成验证。
