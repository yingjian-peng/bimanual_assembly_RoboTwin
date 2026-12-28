# 双臂装配项目的仿真与专家示范采集

[工程首页](../README.md) · [策略训练与推理](../XPolicyLab/README.md)

本目录基于 RoboTwin 2.0，负责搭建仿真场景、控制双臂、采集专家示范和判断任务是否成功。当前基线是 ALOHA 双臂抓瓶。自定义平台采用左 UR3、右 UR3e 和双 PGI-140-80 夹爪，用于 WS20 航空接插件装配，目前支持第一版整机预览、三支柱卡扣取放试验和双臂抓取运动学回放。

## 文件结构

下图列出主要目录和常用入口。标注“本机”的内容由下载或实验生成，不随 Git 仓库分发。

```text
RoboTwin/
├── assets/                         # 仿真资源
│   ├── _download.py                # 官方资源下载程序
│   ├── custom/b0/                  # 自定义第一版双臂平台
│   │   ├── scene.json              # 模型路径、相机参数和 WS20 摆位
│   │   ├── ws20.json               # ABS 座接触参数和 WS20 待测参数
│   │   ├── cable.py                # 铝合金头、柔性粗护套和细线缆
│   │   ├── clips.py                # ABS 支撑座的三支柱接触与回弹
│   │   ├── collision.py            # 夹指和 WS20 原网格碰撞检查
│   │   └── __init__.py             # SAPIEN 资源加载入口 load_b0
│   ├── embodiments/                # 机器人模型与安装配置（本机）
│   └── objects/                    # 物体模型与抓取点（本机）
├── data/
│   ├── decode_image_bit.py         # 图像解码
│   ├── process_stuck.py            # 轨迹处理
│   └── demo_test/                  # 双臂抓瓶基线数据（本机）
├── description/
│   ├── objects_description/        # 物体描述
│   ├── task_instruction/           # 任务指令模板
│   └── utils/                      # 按轨迹生成指令
├── env_cfg/
│   ├── aloha_agilex.yml            # 当前机器人环境配置
│   ├── robot/                      # 机械臂与夹爪动作维度
│   ├── task_config/                # 采集预设、相机参数和机器人资源路径
│   └── eval/                       # 评估任务清单与远程服务配置
├── envs/
│   ├── _GLOBAL_CONFIGS.py          # 全局路径和常量
│   ├── _base_task.py               # 仿真任务基类
│   ├── camera/camera.py            # 相机创建与图像采集
│   ├── robot/
│   │   ├── robot.py                # 机器人加载与控制
│   │   └── planner.py              # 运动规划
│   ├── utils/                      # 动作、物体、坐标变换与数据保存
│   ├── model_utils.py              # 枚举物体模型编号
│   ├── official/                   # RoboTwin 官方参考任务
│   │   ├── adjust_bottle.py        # 调整瓶子姿态
│   │   ├── handover_block.py       # 双臂交接方块
│   │   ├── lift_pot.py             # 双臂协同抬锅
│   │   └── pick_dual_bottles.py    # 双臂抓瓶基线任务
│   └── custom/                     # 本项目自定义任务
│       ├── ws20_grasp.py           # B0 双臂抓取公母头、提升与带件回程
│       ├── _ws20_contact.py        # 抓取干涉检查与线缆接触
│       └── _ws20_grip.py           # 夹爪指令、夹持受力和滑移判定
├── eval_result/                    # 策略评估结果与视频（本机）
├── scripts/
│   ├── _install.sh                 # 安装仿真依赖
│   ├── _download_assets.sh         # 下载、解压资源并更新路径
│   ├── ws20/                       # WS20 仿真调试与录制
│   │   ├── preview_b0.py           # B0 预览、卡扣试验与双臂抓取入口
│   │   ├── ws20_record.py          # 三路图像、关节状态、下一帧目标和预览视频
│   │   └── ws20_frames.py          # 预览面板和坐标轴
│   ├── test_render.py              # 渲染测试
│   ├── collect_data.py             # 搜索成功种子、回放并保存示范
│   ├── create_object_data.py       # 制作自定义物体数据
│   ├── eval_policy.sh              # 策略评估入口
│   └── eval_policy_xpolicylab.py   # 对接 XPolicyLab 的仿真评估
├── collect_data.sh                 # 专家示范采集入口
├── visualize_data.py               # 同步回放三路图像和双臂状态
├── LICENSE                         # MIT 许可证
└── README.md                       # 本文档
```

## 如何阅读仿真环境代码

[官方示例](envs/official/) 中保留四个任务。建议先读任务的 `load_actors`、`play_once` 和 `check_success`，依次了解场景创建、专家动作和成功判定。

| 任务 | 可借鉴的动作 |
| --- | --- |
| [双臂抓瓶](envs/official/pick_dual_bottles.py) | 两臂分别抓住物体并移动到目标位置，作为训练与评估基线 |
| [调整瓶子](envs/official/adjust_bottle.py) | 根据物体初始姿态选择机械臂，抓取并调整方向 |
| [交接方块](envs/official/handover_block.py) | 两臂交接物体，利用功能点对齐目标后放置 |
| [双臂抬锅](envs/official/lift_pot.py) | 两臂抓住同一物体的不同接触点，协同抬升。需要额外的 `060_kitchenpot` 模型 |

上述官方任务采集和评估时只填任务名，例如 `pick_dual_bottles`，无需添加目录前缀。自定义任务请避开官方任务名和公共模块名，重名时优先加载公共模块和官方任务。

四个任务共用[任务基类](envs/_base_task.py)、[全局配置](envs/_GLOBAL_CONFIGS.py)、[相机](envs/camera/)、[机器人与规划器](envs/robot/)和[场景工具](envs/utils/)。[模型工具](envs/model_utils.py)用于枚举物体模型编号。

新增轴孔装配任务时，在[自定义任务目录](envs/custom/)中创建 `shaft_hole_assembly.py`，定义同名任务类，使用 `from envs._base_task import Base_Task` 导入基类，补充[任务指令](description/task_instruction/)和[物体描述](description/objects_description/)，再更新[评估任务清单](env_cfg/eval/all_tasks.yml)与[最大执行步数](env_cfg/task_config/_eval_step_limit.yml)。[指令生成器](description/utils/generate_episode_instructions.py)会根据每条轨迹的物体和动作信息填充模板。

## 预览自定义平台 B0

在 RoboTwin 虚拟环境中进入本目录，执行 `python scripts/ws20/preview_b0.py` 打开 SAPIEN 界面。加上 `--check` 可检查整机加载和三路 RGB 渲染后退出。

运行 `python scripts/ws20/preview_b0.py --wrist` 查看右腕总成。该模式单独显示全开夹爪、胶垫、打印支架和 D435。两套预览共用 `dual_arm_model/modules/wrist_finish.png`。镜头与指根螺钉使用外观贴图，不参与碰撞或标定。

平台后方设有深蓝色哑光背景板，近似实验用粘毛布的外观，仅用于渲染。默认光照固定。运行 `python scripts/ws20/preview_b0.py --light-seed 42` 可随机调整环境光和主光亮度、冷暖色调及主光方位。相同种子可复现，调整范围见 `scene.json` 的 `lighting`。每次加载只采样一次，三路相机全程共用同一组光照。

[场景配置](assets/custom/b0/scene.json)直接引用 [第一版模型](../dual_arm_model/) 的 `dual_pgi.urdf`、`pregrasp.json`、[共用 RGB 参数](../dual_arm_model/d435_rgb.json) 和四份 WS20 零件 URDF。平台和夹爪坐标系取自整机 URDF，公母头和支撑座坐标系取自各零件 URDF 的根连杆。整机已包含桌面、双臂、夹爪、相机及支架。调用 `from assets.custom.b0 import load_b0` 后，向 `load_b0(scene)` 传入空场景，返回整机、相机字典和 WS20 分件字典。不要重复加载官方桌面和机器人。

- 两臂按关节名恢复预抓取位姿，CAD 零位两指基面间距 48 mm，装上两片胶垫后净开度 44.6 mm。头部和双腕相机采用 D435 标称 RGB 参数，未做实机标定。
- `platform_xy_m` 以双臂基座中点为原点，单位为米。沿用左公右母的摆放约定。两座底面圆心的 XY 暂取旧程序竖直抓取时的 TCP 投影，假设夹爪与接插件同轴，未实测旧夹具的横向偏移。座间距 300 mm。座底贴合 B0 桌面，世界系 Z 为 755 mm，平台系 Z 为 −145 mm。旧抓取高度不参与摆位。

### 双臂抓取与带件回程

自定义任务 [ws20_grasp](envs/custom/ws20_grasp.py) 使用 B0 独立场景。按以下顺序阅读代码。

1. `setup_demo()` 加载平台、工件和相机，调用 `settle_cables()` 初始化线缆。
2. `play_once()` 调用 `plan_grasp()`，根据线缆方向选择候选腕角和抓取高度。
3. `_attempt()` 执行下表的六阶段规划。修改动作顺序、下降和回程轨迹时从这里入手。
4. [接触检查模块](envs/custom/_ws20_contact.py) 中的 `MeshCheck.verify()` 用原网格检查接近间隙、线缆接触与刚性干涉。
5. [夹持计算](envs/custom/_ws20_grip.py) 中的 `Physics.advance()` 推进独立 PhysX 场景，将求解后的工件、支柱和夹指姿态同步到回放场景。
6. `check_success()` 返回本次规划的检查结果。任务成功只表示仿真轨迹通过检查，尚未验证实物夹持稳定性。

B0 当前由 [preview_b0.py](scripts/ws20/preview_b0.py) 启动，尚未接入官方 `collect_data.sh` 和策略评估流程。

在 RoboTwin 目录运行 `python scripts/ws20/preview_b0.py --grasp`。程序先求解轨迹并检查干涉，再打开窗口播放。结束时保留最后一帧，点击 `Replay` 重播。加上 `--check` 只验证轨迹和相机。此入口只用于仿真，默认不保存数据。

| 阶段 | 动作 |
|---|---|
| 1 | 双臂从默认关节角开始，胶垫间净开度 44.6 mm |
| 2 | 通过关节空间五次时间插值到达各自工件正上方，TCP 离桌 130 mm |
| 3 | 工具 +Z 竖直向下，沿工件轴线下降，首选 TCP 离桌 30 mm，下降行程 100 mm |
| 4 | 向四个限力直线关节发令，双爪同步闭合，检查实际接触力 |
| 5 | 保持姿态提升 40 mm，支柱随工件退出而回弹 |
| 6 | 经上方接近点返回默认臂姿，保持夹紧，检查两端面相向及轴线偏差 |

公母头绕各自座中心的竖直轴独立随机旋转 0–360°，支撑座固定。省略种子时程序打印本次种子，加 `--cable-seed 7` 可复现。线缆随接插件转动后在重力下求平衡。如果初始落线与场景相交，仅在初始化时重新选择无穿透的落线方向，保留接插件角度。

抓取前按护套方向选择腕角。夹紧后先竖直提升至安全点，再用 3 秒按五次插值将两臂的 12 个关节平滑送回默认角度，夹爪保持闭合。回程期间线缆受重力下垂，手腕不再跟随线尾摆动。到位后停留 1 秒观察线缆回弹。首选抓取高度 30 mm，胶垫沿高度覆盖约 31.0–58.4 mm（胶垫前沿距指端 1 mm），回程端面间距约 150 mm。若该高度找不到可行轨迹，再试 32 和 34 mm。定位键相位尚未校准。候选参数见 [ws20.json](assets/custom/b0/ws20.json)。

- 全程按 30 Hz 检查双臂、平台、座和金属头的刚性干涉，排除固定装配、相邻连杆及规定的配合接触。离散检测可能漏掉帧间碰撞。
- 接近和下降时，胶垫到对应金属头至少留 2 mm。闭合前及闭合过程中，每帧每根线与机械臂接触的单元长度合计暂限 20 mm，接触修正引起的最大节点位移暂限 2 mm。
- 在 `ws20.json` 的 `grasp_preview.gripper.command` 中调整位置、速度和力度。默认 `position=260` 对应未计胶垫的标称目标开度 20.8 mm，`velocity=50` 对应单指约 28.6 mm/s，`force=50` 暂按单指限力 12 N 估算。速度和力度换算均未实测标定。
- 两爪同步执行 `SimDHGripper.grasp_gripper()`。四块胶垫各用一个 PhysX D6 直线关节驱动，共用同侧两指的平均行程限制预压。[胶垫](../dual_arm_model/pgi_pad.json)实测长 27.4 mm、宽 18.5 mm，单侧有效厚度按裸爪和带垫最大开度差推算为 1.7 mm，等效驱动刚度 40 N/mm。力限按物理步长换算成冲量，接触力读数为一帧内法向冲量之和除以帧时长。
- `read_set_position()` 和 `read_current_position()` 分别返回目标与实际开度指令值。`get_gripper_feedback()` 返回 0 运动中、1 未夹住、2 夹住、3 夹持失稳。

### WS20 夹持受力与失稳判定

- 仅在闭合前允许更换候选路径。开始闭合后，空夹、滑落、碰撞或回位验收失败均终止本次任务，不重新规划。失败后停住手腕，继续仿真约 1 秒供回放，界面末帧显示 FAIL。Replay 只重放原轨迹，失败时跳过录制，`--check` 返回非零退出码。
- 每帧检查两爪。双指法向力均达到 1 N 时记下接头相对工具的位置。相对位移超过 3 mm，或连续 3 帧任一指法向力不超过 0.01 N，判定失稳。闭合结束时两侧均应压住工件。带件回位还须通过原有同轴检查，横向误差上限 0.1 mm，相向轴点积不大于 −0.99999。
- `grasp_preview.physics` 设置每帧 40 个物理子步、滑移阈值、失联帧数和失败后的观察时间。闭合至回程期间，两个金属头各按 45 g 动态刚体求解，六根支柱由带扭簧的转动关节驱动。工件由重力、线缆静载和接触力推动。支柱法向力之和不等于轴向拔出阻力。
- 机械臂沿规划轨迹运动。PhysX 接触场景包含胶垫、金属头、座和桌面。其余刚性指体和机械臂通过原网格做干涉检查。动态头部和支柱使用 CAD 分段凸包近似，端面孔洞与细纹不适合直接用于插接。胶垫由刚性接触面与弹性驱动近似，材料与关节参数均待实测。
- 胶垫静摩擦系数暂取 0.70，参考 Festo《Info 139》第 5 页的橡胶夹指与未润滑铝件摩擦系数。动摩擦系数 0.50 为试算值，参考[轮胎橡胶与钢板滑动试验图 13](https://www.jstage.jst.go.jp/article/shigentosozai/122/3/122_3_119/_pdf#page=6)的量级。材料、接触压力和表面状态不同，实机使用前需测量。参数见 `ws20.json` 的 `grasp_preview.pad` 和各自的 `connector`。

### WS20 接插件刚性头与柔性线缆

公母头均以插接端面为基准。RoboTwin 加载时将原 STL 中 25 mm 的细线段沿轴向延长至 200 mm，保留 20 mm 粗护套和约 55.1 mm 的刚性金属头。原 URDF 和 STL 不变。渲染与 FCL 检查保留原 CAD 表面。直接用其他软件打开原 URDF 时仍是单个刚体。

[ws20.json](assets/custom/b0/ws20.json) 的 `cable` 为公母头共用的试算参数。粗护套 `sleeve` 分 4 个单元，细线缆 `wire` 分 20 个单元。弯曲刚度 `EI_Nm2` 暂取 0.00035 和 0.0014 N·m²，粗段更软，细段更硬。粗护套暂按 PVC 建模，线密度估为 125 g/m。两段刚度和阻尼均待实测。可通过水平悬置时的线尾下垂和卸载后的振动校准。

细线缆参考 [JOCA RVVP 12×0.2 mm²](https://joca-cable.com/electrical-cable/rvvp/) 的线密度 82.5 g/m，保留 CAD 外径 8 mm。从护套末端量起每根长 200 mm，估重 16.5 g，连同粗护套共 220 mm、19 g。离散杆模型直接使用线密度，实物型号和质量待核对。

线尾自由放置，`scene.json` 中的 `wire_direction` 给出零角度参考方向。离散杆考虑重力、惯性、弯曲和阻尼。桌面用无摩擦水平面近似，遇到夹具、桌架或座的网格时，按局部接触法向迭代求解线缆形状。从护套到首个触台节点的线重作为竖直力施加在护套根部，未求解线缆扭转、接触摩擦及完整的双向耦合。

采用内倾支架和 1 mm 胶垫退距后，种子 `357` 在本机通过六阶段检查，横向偏差 0.051 mm。单次仿真结果不代表实机精度。

### 正面展示视频

抓取窗口默认使用正面机位，点击 `Front` 可以恢复构图。展示相机独立于三路 D435。安装支持 libx264 的 FFmpeg 并加入 PATH，或将环境变量 `FFMPEG` 设为可执行文件路径。在 RoboTwin 目录运行以下命令。

```bash
python scripts/ws20/preview_b0.py --grasp --cable-seed 357 --check --showcase data/ws20/B0_WS20_front_1080p30.mp4
```

仅在轨迹通过检查时输出 1920×1080、30 FPS 的 H.264 视频。画面不含面板与坐标轴，覆盖抓取、提升和带件回位。已有同名文件时请另选文件名。此选项与下方三视角数据录制相互独立。

### 保存单次 WS20 专家示范

```bash
python scripts/ws20/preview_b0.py --grasp --cable-seed 357 --check --record data/ws20
```

仅在规划通过后回放采集。每次在指定目录下新建一个编号目录，保存三视角拼接视频 `preview.mp4` 和 HDF5。三路相机在同一仿真姿态下渲染，按头部、左腕、右腕排序。HDF5 中的 `vision` 保存各路原尺寸 JPEG 序列，`state` 为当前关节角（rad）与归一化夹爪行程（按未加垫的 0–80 mm 标称开度换算），`action` 为下一帧目标。时间戳单位为秒，阶段编号从 0 开始。闭合耗时随指令和接触位置变化，N 帧对应 N−1 组状态和动作。B0 的训练配置及部署接口需另行接入。

### WS20 三支柱弹性卡扣

在本目录运行 `python scripts/ws20/preview_b0.py --pull-test`。双臂保持默认姿态，公母头竖直提起 25 mm，停留后原路放回。加上 `--check` 可在无窗口模式检查网格、初始预紧、卸载回弹和重新装入。

每个 ABS 座保留固定底板，三个支柱各有独立的等效扭簧和阻尼。加载时按 CAD 根部截面与网格连通性分件，跨根部的圆角三角面随支柱运动。公座 6,746 面、母座 6,920 面，切分前后逐面核对，不缩放或简化网格。支柱按刚性分段绕等效轴偏转，根部接缝不用于分析局部应力。

- 接插件与支柱的初始过盈产生预紧。调用 `parts.update_clips(dt)` 时，每根支柱独立用 FCL 搜索避免表面相交的最小张角。无接触时，按 `c·dθ/dt + k·θ = 0` 回弹。时间单位为秒，角度单位为弧度。当前只验证了默认朝向下的轴向取放。
- [ws20.json](assets/custom/b0/ws20.json) 中两座的 `holder.clip` 可分别调整。等效转轴位于根部下方 4 mm、距座轴 15 mm 处。试算刚度 0.5 N·m/rad，阻尼 0.015 N·m·s/rad，搜索上限 6°。这些参数均待实测。默认位置两座底板与工件端面在同一平面，表面相交检查会报告这两对接触。
- 四根夹指各保留 1,180 面，公头 49,164 面，母头 36,740 面。检查覆盖原网格视觉与碰撞面，排除同座切分接缝。设置关节角后调用 `sync_fingers(scene, robot)`。其余机械臂和桌面不在此检查范围。
- 接插件位移由试验指定，支柱按接触约束响应。独立的 `--grasp` 流程通过 PhysX 接触求解座与金属头的摩擦，配对静摩擦系数 0.40、动摩擦系数 0.30。恢复系数 0.05 仅赋给 PhysX 座材质。当前无夹爪力反馈，不能据此预测实际插拔力或 ABS 连续形变。

### B0 坐标系

`WS20 frames` 面板有三个复选框，每个框同时控制一组坐标轴。所有实体均不透明。红、绿、蓝依次代表 X、Y、Z 正方向，`Axis transparency` 仅调整坐标轴透明度。

| 复选框 | 控制对象 | 原点 |
|---|---|---|
| Platform + both grippers | 平台、左夹爪、右夹爪 | 双臂基座中点、左右 PGI 的 TCP |
| Both holders | 公座、母座 | 各支撑座底面圆心，+Z 竖直向上 |
| Plug + socket | 公头、母头 | 各插接端面圆心 |

公头、母头各自的 XY 平面与插接端面重合，+Z 垂直端面、由工件内部指向外部。两者在原始 CAD 中均以 X = 0 为插接端面，外法线为 CAD +X。默认插接端朝下，故两者的 +Z 均指向平台 −Z。绕轴零位暂沿用 CAD 定义。

平台原点在世界系为 (0, 0, 900) mm。+X 从左基座指向右基座，−Y 指向桌面工作区，+Z 垂直台面向上。

左、右夹爪 TCP 分别与 UR3、UR3e 的零工具偏移末端系 `tool0` 同向。B0 中各自沿局部 +Z 平移 167.5 mm，X、Y 偏移和相对旋转均为零。这个距离是模型名义值，已包含在 URDF 中。运行 `python scripts/ws20/preview_b0.py --check` 可核对下列默认位姿。

| 对象 | 平台系原点位置（mm） | 各轴方向（按 X、Y、Z 顺序，取近似值） |
|---|---|---|
| 左夹爪 | (−100, −400, 100) | −Z、+Y、+X |
| 右夹爪 | (100, −400, 100) | +Z、+Y、−X |
| 公座 | (−150, −342, −145) | +X、+Y、+Z |
| 母座 | (150, −342, −145) | +X、+Y、+Z |
| 公头 | (−150, −342, −140) | −X、+Y、−Z |
| 母头 | (150, −342, −140) | −X、+Y、−Z |

## 先回放一条已有示范

以下命令均从本目录执行。先激活已配置的仿真环境。如果本机已有抓瓶数据，可以直接查看第 0 条轨迹，无需重新采集。

```bash
python visualize_data.py 0
```

[回放工具](visualize_data.py) 同步显示左腕、头部、右腕三路图像，以及双臂关节角度和夹爪状态。空格暂停或继续，`a` 和 `d` 逐帧后退和前进，`r` 重播，`q` 或 Esc 退出。查看其他任务时使用 `--file` 指定 HDF5 文件。

本机已有的 50 条抓瓶示范都包含额外的前置相机数据（`cam_third_view`）。当前采集配置已关闭该视角，修改配置不会改变历史文件。回放工具和 ACT 转换程序只使用头部与双腕三路图像。

预览录像只显示头部画面。要判断两侧腕部相机有没有记录到抓取过程，请回放 HDF5 文件。

## 准备仿真环境

- **已有环境**。运行 `python scripts/test_render.py`，出现 `Render Well` 表示渲染测试通过。该测试不检查机器人模型和运动规划配置。
- **首次安装**。先查看[依赖清单](scripts/requirements.txt)和[安装脚本](scripts/_install.sh)。脚本使用同级目录中的 XPolicyLab，还会修改环境里的 SAPIEN 和 MPLib 文件。建议在独立环境中执行 `bash scripts/_install.sh`。清单固定了 PyTorch 2.4.1，原抓瓶实验使用 Python 3.11 和 PyTorch 2.7.1 CUDA 12.8，已有可用环境时无需重新安装。
- **首次下载资源**。缺少官方机器人和物体模型时，可用 `bash scripts/_download_assets.sh` 下载并解压完整资源。抓瓶任务使用 `aloha-agilex` 和 `001_bottle` 的 13、16 号模型。
- **移动工程后**。如运动规划配置仍指向旧目录，在本目录运行 `python scripts/update_embodiment_config_path.py`。该脚本会从模板重新生成本机配置，运行前先检查是否手动修改过生成文件。

## 采集双臂抓瓶示范

[任务代码](envs/official/pick_dual_bottles.py) 在桌面两侧随机放置瓶子，再按预设的抓取和移动步骤控制双臂。成功判定检查两个瓶子的功能点是否都到达指定区域，并达到要求的高度。

建议首次只采一条，使用新配置名隔离实验。下面的命令会在目标文件已存在时保留原文件。

```bash
cp -n env_cfg/task_config/demo_test.yml env_cfg/task_config/grasp_trial.yml
```

打开 `env_cfg/task_config/grasp_trial.yml`，将 `episode_num` 改为 `1`。希望观察仿真窗口时，将 `render_freq` 改为 `10`。保存后运行以下命令。

```bash
bash collect_data.sh pick_dual_bottles grasp_trial 0
```

三个参数依次为任务名、配置文件名（省略扩展名）和显卡编号。[采集程序](scripts/collect_data.py) 先搜索成功的随机种子并记录运动轨迹，再回放轨迹写入数据。写入阶段会关闭实时窗口，窗口关闭后可通过终端日志确认进度。

```bash
python visualize_data.py --file data/grasp_trial/pick_dual_bottles/aloha_agilex/data/episode_0000000.hdf5
```

### 选择采集配置

[配置目录](env_cfg/task_config/)中的四种预设都启用头部和双腕相机，关闭额外前置相机。它们使用独立的数据目录。

- `demo_one` 只采一条，适合调试。已有同名轨迹时，建议复制配置并换名。
- `demo_test` 对应本项目的 50 条抓瓶基线。保留该名称以匹配已有数据和 ACT 任务索引。
- `demo_clean` 是评估脚本的默认配置，使用固定背景和光照。
- `demo_randomized` 增加背景、光照、桌高和杂物变化，需准备相应资源。

[机器人资源映射](env_cfg/task_config/_embodiment_config.yml)中的 `aloha-agilex` 对应模型目录。[环境配置](env_cfg/aloha_agilex.yml)中的 `aloha_agilex` 对应[关节维度表](env_cfg/robot/_robot_info.json)和数据目录名。新增机器人时，同步核对[策略侧维度表](../XPolicyLab/utils/robot/_robot_info.json)。

[相机配置](env_cfg/task_config/_camera_config.yml)保留 `D435`（320 × 240）和 `Large_D435`（640 × 480）。本地多任务评估默认使用 0 号显卡。

### 抓瓶基线参数

[原实验配置](env_cfg/task_config/demo_test.yml) 保留了 50 条示范的采集设置。

| 参数 | 当前值 | 含义 |
| --- | --- | --- |
| `episode_num` | 50 | 目标成功轨迹数 |
| `render_freq` | 0 | 关闭实时窗口 |
| `save_freq` | 15 | 每隔 15 个仿真步保存一次观测 |
| `collect_data` | `true` | 回放并写入示范 |
| `collect_head_camera`、`collect_wrist_camera` | `true` | 启用头部和双腕三台模拟 D435 |
| `collect_front_camera`、`third_view` | `false` | 关闭额外的固定前置视角 |

## 文件管理与训练衔接

采集结果位于 `data/<配置名>/<任务名>/<机器人名>/`。其中 `data/` 保存训练用的 HDF5 文件，`video/` 保存预览视频，`seed.txt` 记录成功种子。更改任务或相机设置后使用新配置名，避免复用旧种子和轨迹。

| 内容 | 保存位置 | 管理方式 |
| --- | --- | --- |
| 任务、机器人控制和规划代码 | [envs/](envs/) | Git |
| 相机、机器人及采集配置 | [env_cfg/](env_cfg/) | Git |
| 任务描述与指令生成 | [description/](description/) | Git |
| 采集、评估和资源工具 | [scripts/](scripts/) | Git |
| 自研装配模型 | [assets/custom/b0/](assets/custom/b0/) 和 [dual_arm_model/](../dual_arm_model/) | Git，共用一套模型 |
| 官方下载资源 | `assets/embodiments/`、`assets/objects/` 等 | 本机 |
| 示范、视频及评估结果 | `data/` 下的实验目录、`eval_result/` | 本机 |

数据检查通过后，按 [XPolicyLab 说明](../XPolicyLab/README.md) 准备训练。两个模块现为同级目录，部分转换和评估脚本仍使用旧路径。已有实验的转换数据和模型权重请保留，直到新目录下的流程完成验证。

## 来源与许可

本模块基于 [RoboTwin 官方工程](https://github.com/RoboTwin-Platform/RoboTwin) 修改，保留 [MIT 许可证](LICENSE)。研究引用见 [RoboTwin 2.0 论文](https://arxiv.org/abs/2506.18088)及[工程首页的版本记录](../README.md)。

| 原工程序号 | 仿真任务（★ 表示当前保留） |
| --- | --- |
| 1–5 | ★扶正并抓起瓶子、用锤敲方块、按颜色排方块、按大小排方块、按闹钟 |
| 6–10 | 按铃、小桶倒球进大桶、双臂抓滚筒、★交接方块并放到垫上、交接麦克风 |
| 11–15 | 挂马克杯、★双臂抬锅、移罐到锅旁、放药瓶到垫上、移走扑克牌 |
| 16–20 | 移动订书机到垫上、打开笔记本电脑、打开微波炉、双臂抓不同瓶子、★双臂各抓一瓶 |
| 21–25 | 放到物体左侧、放到物体右侧、面包装篮、一臂持锅另一臂放面包、汉堡薯条放托盘 |
| 26–30 | 罐子入篮再提篮、双罐入盒、容器放盘上、双鞋定向装盒、空杯放杯垫 |
| 31–35 | 风扇朝向机器人放置、鼠标放垫上、物体入篮再移篮、物体放秤上、物体放支架 |
| 36–40 | 手机放支架、鞋放垫上、按订书机、瓶子入垃圾桶、一臂开抽屉另一臂放物体 |
| 41–45 | 转正二维码牌、双臂持扫码器和物体扫码、摇瓶、水平摇瓶、叠三个方块 |
| 46–50 | 叠两个方块、叠三个碗、叠两个碗、盖章、按开关 |
