# WS20 双臂仿真与专家数据采集

[WS20 仿真窗口操作指南（鼠标、快捷键、碰撞排查）](docs/WS20_SAPIEN操作指南.md)

[工程首页](../README.md) · [文件结构](#文件结构) · [抓取流程](#双臂抓取与带件回程) · [批量采集与 ACT 试训](#ws20-双臂抓取回程与-act-试训) · [官方任务与抓瓶基线](docs/official.md)

当前任务是让左侧 UR3 抓取公头，右侧 UR3e 抓取母头，双臂提升后带件回到默认位姿。仿真轨迹以 30 Hz 更新，三路相机和专家数据以 15 Hz 采样。当前流程止于带件回程，插接和真机闭环仍待验证。

## 从这里开始

在本目录打开终端，使用已配置的 Miniconda 环境。以下命令只做仿真预览，不保存数据。

```bash
conda activate RoboTwin
python scripts/ws20/preview_b0.py --grasp --cable-seed 106
```

| 想做什么 | 从哪里入手 |
| --- | --- |
| 启动仿真、选择预览或录制模式 | [preview_b0.py](scripts/ws20/preview_b0.py) 的 `main()` |
| 修改双臂速度、夹爪指令、抓取高度、提升量 | [ws20.json](assets/custom/b0/ws20.json) 的 `grasp_preview` |
| 修改桌面高度、工件摆放或光照 | [scene.json](assets/custom/b0/scene.json)，由 [load_b0()](assets/custom/b0/__init__.py) 加载 |
| 修改机器人几何、初始关节角或相机分辨率 | 上级目录的 [整机 URDF](../dual_arm_model/dual_pgi.urdf)、[初始姿态](../dual_arm_model/pregrasp.json)、[D435 参数](../dual_arm_model/d435_rgb.json) |
| 修改六阶段动作、起始静止时间、轨迹和采样频率 | [ws20_grasp.py](envs/custom/ws20_grasp.py) 的 `_attempt()`、`INITIAL_HOLD_S`、`FPS`、`CAMERA_FPS` |
| 修改右侧三路小窗、坐标轴和 Replay | [ws20_frames.py](scripts/ws20/ws20_frames.py) 的 `CameraViews` 和 `WS20Frames` |
| 查看图像、状态和下一步动作如何对齐 | [ws20_record.py](scripts/ws20/ws20_record.py) 的 `record()` |
| 批量采集与训练 | [collect_ws20.sh](scripts/ws20/collect_ws20.sh) 逐个运行种子，[train_ws20.py](../XPolicyLab/policy/ACT/train_ws20.py) 读取 HDF5 |

## 文件怎样串起来

```text
scripts/ws20/collect_ws20.sh                 批量模式按种子调用下方入口
└── scripts/ws20/preview_b0.py              单次运行从这里开始
    ├── envs/custom/ws20_grasp.py           加载场景、规划、检查抓取结果
    │   ├── assets/custom/b0/               场景配置、线缆、支撑座和碰撞几何
    │   ├── ../dual_arm_model/              共用的机器人模型、材质和相机参数
    │   └── envs/custom/_ws20_*.py          干涉检查与夹持物理计算
    ├── scripts/ws20/ws20_frames.py         交互预览
    ├── scripts/ws20/showcase.py            场景外观和可选的正面展示视频
    └── scripts/ws20/ws20_record.py         录制通过检查的示范
        └── episode_XXXXXXX.hdf5            由 ../XPolicyLab/policy/ACT/train_ws20.py 读取
```

批采示例将数据写入 `data/ws20_15hz/<年月日>_<时分秒>_grasp_<计划采集次数>/seed_<种子>/`。每个种子目录下有 `collect.log`，成功轨迹的 `episode_XXXXXXX/` 中有 HDF5 和可选的三视角 `preview.mp4`。首个参数指定父目录。批次名使用北京时间，例如 `20261230_174804_grasp_10` 表示计划采集 10 次，实际成功条数以结束时的统计为准。相机采样率变更时，同步检查 ACT 的 `FPS`、`CHUNK` 和训练数据目录。

**整理文件时保留这几个边界。** `data/` 下还有两个 Python 工具，`assets/` 下也有自定义场景源码。官方任务使用的 `env_cfg/`、`description/`、`assets/embodiments/` 和 `assets/objects/` 与 WS20 分开管理。共享模型和 ACT 代码分别位于与 `RoboTwin/` 同级的 `dual_arm_model/` 和 `XPolicyLab/` 中，单独复制 `RoboTwin/` 会缺少依赖。

## 预览自定义平台 B0

WS20 预览和录制按零件区分材质。头部支架的立柱与横梁采用 40×40 mm 铝型材外观，连接 D435 的打印座为白色 ABS。双臂梯形安装座为铝板，下方四根支撑为 30×30 mm 铝型材。截面尺寸取自现有 STL。机器人外观由 [共享材质配置](../dual_arm_model/materials/materials.json) 和 [零件映射](../dual_arm_model/materials/robot_materials.json) 控制，调用 `load_b0()` 即生效。[showcase.py](scripts/ws20/showcase.py) 负责背景和 WS20 工件等场景外观。

头部相机与左右腕部相机均从 [d435_rgb.json](../dual_arm_model/d435_rgb.json) 读取配置。头部采用 1280×720，双腕共用 `wrist_resolution`，当前为 640×360，视场角不变。删除该字段可恢复三路同分辨率。

共享 URDF 已采用桌面至双臂支撑板下表面的实测净高 159.5 mm。工作面、支撑板下表面和平台原点的世界高度依次为 755、914.5 和 989.5 mm。头部相机支架随安装座升高。

在 RoboTwin 虚拟环境中进入本目录，执行 `python scripts/ws20/preview_b0.py` 打开 SAPIEN 界面。右侧三个小窗从上到下依次显示头部、左腕、右腕相机的实时画面，抓取和 Replay 时同步更新。小窗等比缩放显示，原始分辨率保持为头部 1280×720、双腕各 640×360。加上 `--check` 可检查整机加载和三路 RGB 渲染后退出。

运行 `python scripts/ws20/preview_b0.py --wrist` 查看右腕总成。该模式单独显示全开夹爪、胶垫、打印支架和 D435。两套预览共用 `dual_arm_model/modules/wrist_finish.png`。镜头与指根螺钉使用外观贴图，不参与碰撞或标定。

平台后方设有深蓝色哑光背景板，近似实验用粘毛布的外观，仅用于渲染。默认光照固定。运行 `python scripts/ws20/preview_b0.py --light-seed 42` 可随机调整环境光和主光亮度、冷暖色调及主光方位。相同种子可复现，调整范围见 `scene.json` 的 `lighting`。每次加载只采样一次，三路相机全程共用同一组光照。

[场景配置](assets/custom/b0/scene.json)直接引用 [第一版模型](../dual_arm_model/) 的 `dual_pgi.urdf`、`pregrasp.json`、[共用 RGB 参数](../dual_arm_model/d435_rgb.json) 和四份 WS20 零件 URDF。平台和夹爪坐标系取自整机 URDF，公母头和支撑座坐标系取自各零件 URDF 的根连杆。整机已包含桌面、双臂、夹爪、相机及支架。调用 `from assets.custom.b0 import load_b0` 后，向 `load_b0(scene)` 传入空场景，返回整机、相机字典和 WS20 分件字典。不要重复加载官方桌面和机器人。

- 两臂按关节名恢复预抓取位姿，CAD 零位两指基面间距 48 mm，装上两片胶垫后净开度 44.6 mm。头部和双腕相机采用 D435 标称 RGB 参数，未做实机标定。
- `platform_xy_m` 以双臂基座中点为原点，单位为米。沿用左公右母的摆放约定。两座底面圆心的 XY 暂取旧程序竖直抓取时的 TCP 投影，假设夹爪与接插件同轴，未实测旧夹具的横向偏移。座间距 300 mm。座底贴合桌面，世界系 Z 为 755 mm，平台系 Z 为 −234.5 mm。旧抓取高度不参与摆位。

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
| 1 | 双臂在默认关节角静止 2 秒，胶垫间净开度 44.6 mm |
| 2 | 通过关节空间五次时间插值到达各自工件正上方，TCP 离桌 80 mm |
| 3 | 工具 +Z 竖直向下，沿工件轴线下降，首选 TCP 离桌 30 mm，对应下降行程 50 mm |
| 4 | 向四个限力直线关节发令，双爪同步闭合，检查实际接触力 |
| 5 | 保持姿态慢速竖直提升至 TCP 离桌 80 mm，支柱随工件退出而回弹 |
| 6 | 从慢速提升终点直接返回默认臂姿，保持夹紧一秒并检查滑落 |

公母头绕各自座中心的竖直轴独立随机旋转 0–360°，支撑座固定。省略种子时程序打印本次种子，加 `--cable-seed 7` 可复现。线缆随接插件转动后在重力下求平衡。如果初始落线与场景相交，仅在初始化时重新选择无穿透的落线方向，保留接插件角度。

首次播放、Replay 和新录制的轨迹共用同一段起始静止动作。轨迹以 30 Hz 更新，三路相机每两步同步采集一次（15 Hz）。前 30 组样本的目标关节状态与当前状态相同，三路相机持续采图。

慢速下降起点和慢速提升终点分别由 `ws20.json` 的 `grasp_preview.approach_m` 和 `grasp_preview.lift_end_height_m` 控制，均为指尖 TCP 到桌面的垂直距离，单位为米。

双臂运动速度由 `ws20.json` 中的 `grasp_preview.arm_speed_scale` 控制，默认 0.75。接近用时 4 秒。按首选抓取高度 30 mm 计算，下降约 3.03 秒，提升约 3.33 秒。抓取前分别计算左右夹爪朝向，见下方腕角选择说明。慢速提升结束后，用 4 秒按五次插值将两臂的 12 个关节平滑送回默认角度，夹爪保持闭合。回程期间线缆受重力下垂，手腕不再跟随线尾摆动。到位后停留 1 秒观察线缆回弹。首选抓取高度 30 mm，胶垫沿高度覆盖约 31.0–58.4 mm（胶垫前沿距指端 1 mm），回程端面间距约 150 mm。若该高度找不到可行轨迹，再试 32 和 34 mm。定位键相位尚未校准。候选参数见 [ws20.json](assets/custom/b0/ws20.json)。

- **腕角选择**。每个夹爪的目标 XY 取自对应接插件的实际位姿。用接插件中心指向护套末端的向量在平台 XY 平面上的投影计算工具绕自身 Z 轴的角度。左右腕各自以护套轴线确定的初始角为基准，按 `wrist_step_deg`（5°）独立搜索。最大相对偏转 `wrist_max_offset_deg` 为 90°，包含 −90° 和 +90° 两端。同臂自碰撞会排除当前高度下该侧的相同腕角。线缆推挤超限时优先调整相关侧，保留后续复查机会。若仍无可行轨迹，再按 `alternative_heights_m` 尝试其他高度。日志中的角度是工具目标朝向，具体关节角由逆运动学求解。
- 候选仅在闭合前切换。所有候选都失败时，预览打印原因并以非零状态退出，批采脚本跳过该种子。不会保存失败示范。
- 全程按 30 Hz 检查双臂、平台、座和金属头的刚性干涉，排除固定装配、相邻连杆及规定的配合接触。离散检测可能漏掉帧间碰撞。
- 接近和下降时，胶垫到对应金属头至少留 2 mm。闭合前及闭合过程中，每帧每根线与机械臂接触的单元长度合计暂限 20 mm，接触修正引起的最大节点位移暂限 2 mm。
- 在 `ws20.json` 的 `grasp_preview.gripper.command` 中调整位置、速度和力度。默认 `position=260` 对应未计胶垫的标称目标开度 20.8 mm，`velocity=37.5` 对应单指约 21.4 mm/s，`force=50` 暂按单指限力 12 N 估算。速度和力度换算均未实测标定。
- 两爪同步执行 `SimDHGripper.grasp_gripper()`。四块胶垫各用一个 PhysX D6 直线关节驱动，共用同侧两指的平均行程限制预压。[胶垫](../dual_arm_model/pgi_pad.json)实测长 27.4 mm、宽 18.5 mm，单侧有效厚度按裸爪和带垫最大开度差推算为 1.7 mm，等效驱动刚度 40 N/mm。力限按物理步长换算成冲量，接触力读数为一帧内法向冲量之和除以帧时长。
- `read_set_position()` 和 `read_current_position()` 分别返回目标与实际开度指令值。`get_gripper_feedback()` 返回 0 运动中、1 未夹住、2 夹住、3 夹持失稳。

### WS20 夹持受力与失稳判定

- 仅在闭合前允许更换候选路径。开始闭合后，空夹、滑落或碰撞均终止本次任务，不重新规划。失败后停住手腕，继续仿真约 1 秒供回放，界面末帧显示 FAIL。Replay 只重放原轨迹，失败时跳过录制，`--check` 返回非零退出码。
- 每帧检查两爪。双指法向力均达到 1 N 时记下接头相对工具的位置。相对位移超过 3 mm，或连续 3 帧任一指法向力不超过 0.01 N，判定失稳。闭合结束时两侧均应压住工件。带件回程期间继续检查双爪夹持稳定性。
- `grasp_preview.physics` 设置每帧 40 个物理子步、滑移阈值、失联帧数和失败后的观察时间。闭合至回程期间，两个金属头各按 45 g 动态刚体求解，六根支柱由带扭簧的转动关节驱动。工件由重力、线缆静载和接触力推动。支柱法向力之和不等于轴向拔出阻力。
- 机械臂沿规划轨迹运动。PhysX 接触场景包含胶垫、金属头、座和桌面。其余刚性指体和机械臂通过原网格做干涉检查。动态头部和支柱使用 CAD 分段凸包近似，端面孔洞与细纹不适合直接用于插接。胶垫由刚性接触面与弹性驱动近似，材料与关节参数均待实测。
- 胶垫静摩擦系数暂取 0.70，参考 Festo《Info 139》第 5 页的橡胶夹指与未润滑铝件摩擦系数。动摩擦系数 0.50 为试算值，参考[轮胎橡胶与钢板滑动试验图 13](https://www.jstage.jst.go.jp/article/shigentosozai/122/3/122_3_119/_pdf#page=6)的量级。材料、接触压力和表面状态不同，实机使用前需测量。参数见 `ws20.json` 的 `grasp_preview.pad` 和各自的 `connector`。

### WS20 接插件刚性头与柔性线缆

公母头均以插接端面为基准。RoboTwin 加载时将原 STL 中 25 mm 的细线段沿轴向延长至 200 mm，保留 20 mm 粗护套和约 55.1 mm 的刚性金属头。原 URDF 和 STL 不变。渲染与 FCL 检查保留原 CAD 表面。直接用其他软件打开原 URDF 时仍是单个刚体。

[ws20.json](assets/custom/b0/ws20.json) 的 `cable` 为公母头共用的试算参数。粗护套 `sleeve` 分 4 个单元，细线缆 `wire` 分 20 个单元。弯曲刚度 `EI_Nm2` 暂取 0.00035 和 0.0014 N·m²，粗段更软，细段更硬。粗护套暂按 PVC 建模，线密度估为 125 g/m。两段刚度和阻尼均待实测。可通过水平悬置时的线尾下垂和卸载后的振动校准。

细线缆参考 [JOCA RVVP 12×0.2 mm²](https://joca-cable.com/electrical-cable/rvvp/) 的线密度 82.5 g/m，保留 CAD 外径 8 mm。从护套末端量起每根长 200 mm，估重 16.5 g，连同粗护套共 220 mm、19 g。离散杆模型直接使用线密度，实物型号和质量待核对。

线尾自由放置，`scene.json` 中的 `wire_direction` 给出零角度参考方向。离散杆考虑重力、惯性、弯曲和阻尼。桌面用无摩擦水平面近似，遇到夹具、桌架或座的网格时，按局部接触法向迭代求解线缆形状。第 5 步慢速抬升至离桌 80 mm 后，从第 6 步带件回程开始，允许线缆接触夹爪、机械臂、工件、桌面、支架和其他线缆段。接触时先根据上一帧线缆在对方局部坐标系中的位置选择接触面，随后按当前网格复查和修正。刚性零件间的干涉检查和夹持失稳判定保持不变。每帧最多修正 8 次，最后一次仍须通过网格相交检查。求解不收敛或仍有穿透时，该轨迹不采集。可用 `python -B scripts/ws20/preview_b0.py --grasp --check --cable-seed 1379427900` 复查双指接触场景。

从护套到首个触台节点的线重作为竖直力施加在护套根部，未求解线缆扭转、接触摩擦及完整的双向耦合。

### 正面展示视频

抓取窗口默认使用正面机位，点击 `Front` 可以恢复构图。展示相机独立于三路 D435。安装支持 libx264 的 FFmpeg 并加入 PATH，或将环境变量 `FFMPEG` 设为可执行文件路径。在 RoboTwin 目录运行以下命令。

```bash
python scripts/ws20/preview_b0.py --grasp --cable-seed 357 --check --showcase data/ws20/B0_WS20_front_1080p30.mp4
```

仅在轨迹通过检查时输出 1920×1080、30 FPS 的 H.264 视频。画面不含面板与坐标轴，覆盖抓取、提升和带件回位。已有同名文件时请另选文件名。此选项与下方三视角数据录制相互独立。

### 保存单次 WS20 专家示范

```bash
python scripts/ws20/preview_b0.py --grasp --cable-seed 357 --check --record data/ws20_15hz/single
```

仅在规划通过后回放采集。每次在指定目录下新建一个编号目录，保存三视角拼接视频 `preview.mp4` 和 HDF5。三路相机在同一仿真姿态下渲染，按头部、左腕、右腕排序。HDF5 中的 `vision` 保存各路原尺寸 JPEG 序列，`state` 为当前关节角（rad）与归一化夹爪行程（按未加垫的 0–80 mm 标称开度换算），`action` 为下一帧目标。时间戳单位为秒，阶段编号从 0 开始。闭合耗时随指令和接触位置变化，按 15 Hz 取样后的 N 帧对应 N−1 组状态和动作。下方 ACT 试训读取包含完整回程的六阶段示范。完整回程的策略部署接口仍待接入。

### 回放已录制的示范

在 `RoboTwin/` 下运行 `python visualize_data.py`，默认打开 `data/ws20_15hz/` 下最近修改的示范，包含单次和批量录制。其他目录可用 `python visualize_data.py --file 路径/episode_0000000.hdf5` 指定。没有 WS20 示范时，若存在官方抓瓶第 0 条轨迹，则回放该轨迹。

画面从左到右为左腕、头部、右腕，显示时等比缩放。下方显示当前状态、下一步目标、差值、录制时间和抓取阶段。空格暂停或继续，A / D 逐帧后退或前进，R 重播，Q 或 Esc 退出。

### WS20 双臂抓取回程与 ACT 试训

在仓库根目录运行。使用 Python 3.10、可用的 NVIDIA Vulkan 和 CUDA 环境。本机的 `RoboTwin` 环境使用 PyTorch 2.11.0+cu128，配套 torchvision 0.26.0+cu128。另建环境时先安装匹配的 PyTorch 和 torchvision，再运行 `python -m pip install -r RoboTwin/scripts/ws20/requirements.txt`。首次训练需缓存或下载 ResNet-18 预训练权重。

```bash
conda activate RoboTwin
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
bash RoboTwin/scripts/ws20/collect_ws20.sh RoboTwin/data/ws20_15hz 2 106 126 357 665
python XPolicyLab/policy/ACT/train_ws20.py RoboTwin/data/ws20_15hz/20261230_174804_grasp_5 \
  XPolicyLab/policy/ACT/checkpoints/ws20_grasp_15hz_trial --epochs 30 --batch 8
```

- [批采脚本](scripts/ws20/collect_ws20.sh) 使用 `--grasp --check`，执行抓取、提升、携带工件返回默认臂姿并保持一秒。按种子保存日志和 HDF5，批采默认不生成视频，设置 `WS20_NO_PREVIEW=0` 可另存三视角预览视频。每次运行新建批次目录，训练时将示例路径替换为批采打印的实际目录。
- [训练入口](../XPolicyLab/policy/ACT/train_ws20.py) 读取 15 Hz 数据，请与旧的 30 Hz 数据分目录存放。仅使用标记为 `ws20_grasp` 且阶段编号依次覆盖 0–5 的仿真 HDF5。按头、左腕、右腕顺序将 RGB 等比缩至 320×180。14 维向量按左臂六关节、左爪、右臂六关节、右爪排列。夹爪标签来自仿真反馈，不能直接用作实机闭合指令。
- 至少需要两个不同摆放种子。按数值排序，最大的约 20% 种子留作验证，至少一个。仅用训练集计算归一化统计量。默认每隔 5 帧取一个起点，预测连续 15 帧（1 秒）的绝对目标。试训把选中的图像缓存在内存中。
- 训练输出目录须为新目录。`run.json` 记录划分和参数，`metrics.csv`、`loss_curves.png` 记录损失，`policy_best.ckpt` 按验证总损失选择。重新载入后仅输入当前图像与状态，`offline.json` 对比 ACT 和保持当前姿态的整段平均绝对误差。离线误差不能据此换算为闭环抓取成功率。

#### 仅采集 ACT 所需数据

在仓库根目录激活 RoboTwin 环境后，使用以下命令跳过预览视频。单次录制也可以在 `--record` 后的目录参数之外加上 `--no-preview`。

```bash
PYTHONNOUSERSITE=1 WS20_NO_PREVIEW=1 bash RoboTwin/scripts/ws20/collect_ws20.sh RoboTwin/data/ws20_15hz 2 106 126 665
```

`PYTHONNOUSERSITE=1` 避免用户目录的包覆盖环境内的 NumPy。关闭预览仅省去拼接和 MP4 编码，HDF5 仍包含三路 JPEG、时间戳、阶段和关节数据。ACT 递归读取指定目录下的 `episode_*/episode_*.hdf5`，无需视频或 CSV。若合并使用 `single/` 和带时间戳的批次目录，可将两者的父目录作为训练输入，先检查种子没有重复且任务版本一致。

每个文件的 `state/` 和 `action/` 下都有 `left_arm_joint_states`、`left_ee_joint_states`、`right_arm_joint_states`、`right_ee_joint_states` 四个数组。按此顺序拼接后每行 14 维，臂关节单位为 rad，夹爪为归一化开度。动作标签来自下一采样时刻的仿真状态。训练脚本按 `--stride` 抽取窗口，将缩放后的三路图像缓存在内存中。增大步长可降低内存占用，同时减少训练样本数。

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

平台原点在世界系为 (0, 0, 989.5) mm。+X 从左基座指向右基座，−Y 指向桌面工作区，+Z 垂直台面向上。

左、右夹爪 TCP 分别与 UR3、UR3e 的零工具偏移末端系 `tool0` 同向。B0 中各自沿局部 +Z 平移 167.5 mm，X、Y 偏移和相对旋转均为零。这个距离是模型名义值，已包含在 URDF 中。运行 `python scripts/ws20/preview_b0.py --check` 可核对下列默认位姿。

| 对象 | 平台系原点位置（mm） | 各轴方向（按 X、Y、Z 顺序，取近似值） |
|---|---|---|
| 左夹爪 | (−100, −400, 100) | −Z、+Y、+X |
| 右夹爪 | (100, −400, 100) | +Z、+Y、−X |
| 公座 | (−150, −342, −234.5) | +X、+Y、+Z |
| 母座 | (150, −342, −234.5) | +X、+Y、+Z |
| 公头 | (−150, −342, −229.5) | −X、+Y、−Z |
| 母头 | (150, −342, −229.5) | −X、+Y、−Z |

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
│   ├── process_stuck.py            # 旧版 PKL 轨迹删除与种子重排，WS20 不使用
│   ├── ws20_15hz/                  # WS20 采集目录示例，首次录制时生成
│   └── demo_test/                  # 双臂抓瓶基线数据（本机）
├── docs/official.md                # 官方任务、环境准备与抓瓶基线
├── description/
│   ├── objects_description/        # 物体描述
│   ├── task_instruction/           # 任务指令模板
│   └── utils/                      # 按轨迹生成指令
├── env_cfg/
│   ├── aloha_agilex.yml            # 官方抓瓶环境配置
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
├── outputs/ws20/                   # 调试截图（本机）
├── scripts/
│   ├── _install.sh                 # 安装仿真依赖
│   ├── _download_assets.sh         # 下载、解压资源并更新路径
│   ├── ws20/                       # WS20 仿真调试与录制
│   │   ├── collect_ws20.sh         # 按随机种子批量采集
│   │   ├── requirements.txt        # WS20 环境依赖
│   │   ├── showcase.py             # 场景外观、独立正面视频与腕部预览
│   │   ├── preview_b0.py           # B0 预览、卡扣试验与双臂抓取入口
│   │   ├── ws20_record.py          # 三路图像、关节状态、下一帧目标和预览视频
│   │   └── ws20_frames.py          # 三路相机小窗、回放面板和坐标轴
│   ├── requirements.txt            # 官方任务依赖
│   ├── update_embodiment_config_path.py  # 更新官方机器人资源路径
│   ├── test_render.py              # 渲染测试
│   ├── collect_data.py             # 搜索成功种子、回放并保存示范
│   ├── create_object_data.py       # 制作自定义物体数据
│   ├── eval_policy.sh              # 策略评估入口
│   └── eval_policy_xpolicylab.py   # 对接 XPolicyLab 的仿真评估
├── collect_data.sh                 # 官方任务采集入口
├── visualize_data.py               # WS20 与官方抓瓶 HDF5 回放
├── LICENSE                         # MIT 许可证
└── README.md                       # 本文档
```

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
