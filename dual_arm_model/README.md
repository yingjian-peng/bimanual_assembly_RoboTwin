# UR3 + UR3e 双臂机器人平台

**当前版本 04.2**　共用 URDF 已按两台控制器的 DH 参数更新 12 个关节原点，预抓取目标不变，默认关节角已重算。基座和动力学仍待辨识。B0 快照只作历史对照。

本平台用于 WS20 航空接插件的双臂协同装配。左臂为 UR3，右臂为 UR3e，两臂各配一套大寰 PGI-140-80 二指夹爪和一台腕部 D435 相机，工作台上方另设一台固定 D435 相机。

第一版（B0）是未经实机参数辨识与校准的初始整机模型。按照《参数辨识与校准指导》完成实机参数辨识、校准和平台联调后，将校准后的整机模型另存为第二版，保留第一版用于对比。当前工程的 MuJoCo 预览仅用于检查外观和姿态，尚未验证动力学、碰撞、相机成像和力控插接。真机试验前须完成整站风险评估与安全检查。

[双臂平台模型文件第一版](双臂平台模型文件第一版.md) · [参数辨识与校准指导](参数辨识与校准指导.md) · [整机 URDF](dual_pgi.urdf)

![双臂在平台坐标系下相向预抓取](mujoco_preview/platform.png)

## 模型和参数从哪里来

| 部件 | 几何来源及项目文件 | 参数依据 |
|---|---|---|
| 左 [UR3](modules/ur3/) 与右 [UR3e](modules/ur3e/) | 从原 PyBullet Ubuntu 工程的 dualarm_description 迁入。visual 为 DAE，collision 为 STL。视觉网格分别保留 68,588 和 131,817 个三角面 | [UR 官方 ROS 2 描述库](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/tree/rolling/config) 的运动学、质量、质心、惯量、关节限制及初始姿态已[本地归档](references/official/ur/)。倾斜安装关系来自自制平台 |
| [工作台与双臂安装座](modules/platform/) | 课题组自制平台，沿用原整机的 base_desk 和 base_connector | 中空工作台采用暂定质量。中央安装座按铝合金有效体积估算 |
| [二指夹爪](modules/pgi/) | 两端均使用整机 URDF 指定的 PGI 本体和夹指。[原腕部装配体](modules/wrist_camera/pgi_v2/)中的夹爪分件留作 CAD 对照 | [大寰 PGI-140-80 规格书](https://www.dh-robotics.com/wp-content/uploads/2022/01/PGI-Series.pdf)及[原项目操作手册](references/official/pgi_manual.pdf)。[PGIA 本体图](references/official/gripper/body.pdf)只供尺寸比对，[共用指尖图](references/official/gripper/finger.pdf)用于核对安装接口 |
| 眼在手上，左右腕部支架 | 实物打印所用 D435支架.STL 转换为[内倾安装板](modules/wrist_camera/d435_bracket_inward.stl)，相机朝夹持区内倾约 23.20°。旧版 pgi_v2 装配仅供对照 | 拓竹 A1 打印，切片预设为 PLA Basic。单块支架与 2 颗螺丝实测合重 13.8 g |
| 眼在手外，[固定支架](modules/camera_stand/) | 原 base_camera.stl 拆出的立柱、横梁和打印安装座。两端整机使用三件组合网格，独立支架预览和估算使用分件 | 按现有 4040 型材截面和 ABS 打印件估算。固定总成不随机械臂运动 |
| 三台 [RealSense D435](modules/d435/D435_Solid.stl) | 从 [RealSense D400 官方 CAD](https://dev.realsenseai.com/docs/stereo-depth-camera-d400/#cad-files) 中的 D435_Solid.SLDPRT 导出，三台共用一个 STL | [官方 ROS D435 宏](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/urdf/_d435.urdf.xacro) 提供惯性参数。[D400 数据表 3-52](https://www.realsenseai.com/wp-content/uploads/2025/09/Intel-RealSense-D400-Series-Datasheet-October-2025.pdf#page=69)用于质量交叉核对。惯量异常见台账 |
| [WS20 插头](modules/ws20_plug/)与[插座](modules/ws20_socket/) | 课题组原 WS20 插头、插座装配体拆分导出。各目录的 connector.urdf 和 holder.urdf 分别引用同名 STL，网格保留原装配坐标 | 四件独立加载，便于分别摆放和移动。公母对应关系以实物针孔为准 |

当前整机使用 `base_desk_159_5.stl`。工作面高度保持 755 mm，四根立柱从底板顶面（760 mm）延伸至支撑板下表面（914.5 mm），工作面至支撑板下表面净高为 159.5 mm。原始 `base_desk.stl` 供 B0 快照使用。

## 平台的 6 个核心坐标系

日常控制和视觉定位以 `platform_frame` 为统一参考。原点取两臂基座中心的中点，与 `base_desk_link` 原点重合，当前世界坐标为 (0, 0, 989.5) mm。历史 B0 快照的原点高度为 900 mm。+X 从左臂指向右臂，−Y 指向桌面工作区，+Z 垂直台面向上。

| 坐标系 | 模型或仿真中的名称 | 相对平台的位姿 |
|---|---|---|
| 平台 | `platform_frame` | 固定，作为参考基准 |
| 左夹爪 TCP | `left_pgi_tool_Link` | 随左 UR3 运动 |
| 右夹爪 TCP | `right_pgi_tool_Link` | 随右 UR3e 运动 |
| 头部 D435 | `head_camera` | 固定，眼在手外 |
| 左腕 D435 | `left_camera` | 随左 UR3 运动，眼在手上 |
| 右腕 D435 | `right_camera` | 随右 UR3e 运动，眼在手上 |

两侧夹爪 TCP 分别与对应机械臂的 `tool0` 同向，B0 中沿各自局部 +Z 平移 167.5 mm。表中相机名称沿用 RoboTwin 的 RGB 相机命名。视觉定位以对应图像的光学坐标系为准，使用深度数据时需核对深度光心与 RGB 光心之间的变换。

左右两套实物的出线接口均位于从指尖看向法兰、相机在上时的左侧。共用 URDF 中两套末端安装方向相同。原有 `left_pgi_tool_Link` 和 `right_pgi_tool_Link` 仍为指尖 TCP。两侧 TCP 只保留坐标系，URDF 不再引用标记用的 `pgi_tool_Link.stl`，避免它出现在相机图像中或产生接触。`left_pgi_grip_center` 和 `right_pgi_grip_center` 沿对应 TCP 的 −Z 后退 14.7 mm，即距法兰 152.8 mm，表示对称开合时未压缩胶垫的几何中点。两个参考系均无新增质量、碰撞体或自由度。

### 需要标定的固定关系

- **双臂基座**　分别标定左、右机械臂基座相对平台的位姿。
- **夹爪 TCP**　分别校准左右夹爪 TCP 相对各自 `tool0` 的偏移。
- **腕部相机**　通过眼在手上的手眼标定，确定各腕部相机光学坐标系相对各自 `tool0` 的位姿。
- **头部相机**　通过眼在手外的标定，确定头部相机光学坐标系相对平台的位姿。

安装关系保持不变时，可复用上述标定结果。运行时结合两臂实时关节角和正运动学，更新夹爪 TCP 与腕部相机在平台系下的位姿。拆装或移位后复核受影响的变换。

WS20 公头、母头、公座和母座的坐标系由装配任务单独管理，不计入平台的 6 个核心坐标系。

## 两个引擎共用的模型

MuJoCo 和 RoboTwin 的 SAPIEN 均从 [dual_pgi.urdf](dual_pgi.urdf) 加载整机几何、安装关系、关节和惯性参数。修改整机时只维护这一份 URDF。初始关节角来自 [pregrasp.json](pregrasp.json)，RGB 光心、视场、分辨率和安装连杆来自 [d435_rgb.json](d435_rgb.json)。

MuJoCo 在内存中转换为 MJCF，保留 12 个机械臂关节、4 个夹指滑动关节和两条夹指联动约束。在 MuJoCo 的 Joint 面板拖动同侧任一夹指，另一指同步移动。两指共用一个开合量，两臂合计 14 个独立运动输入。跨引擎传递关节状态时按名称映射，两个引擎的关节顺序不同。预览仅执行前向计算，未启用碰撞或执行器。RoboTwin 的胶垫、接插件、线缆和接触求解属于任务场景。

## 共享材质与跨仿真器导出

| 要调整的内容 | 修改位置 |
|---|---|
| 线性 RGB、金属度、粗糙度 | [materials.json](materials/materials.json) |
| 网格与材质名称对应关系、UR3 黑环位置（网格局部坐标，mm） | [robot_materials.json](materials/robot_materials.json) |
| 相机与夹爪贴图、UV 分区 | [wrist_finish.png](modules/wrist_finish.png) 和 [wrist_finish.py](wrist_finish.py) |
| 头部 1280×720、双腕 640×360、视场角与光心 | [d435_rgb.json](d435_rgb.json) |

修改后重新加载场景。[SAPIEN 适配器](materials/sapien_adapter.py) 在 RoboTwin 的 `load_b0()` 中执行。[MuJoCo 适配器](materials/mujoco_adapter.py) 通过 Pillow 生成贴图，用高光和光泽度近似金属度与粗糙度。两端共用原始模型、材质定义和分区规则。带 `atlas` 的部件优先使用贴图，配置中的 RGB 供通用版回退。UR3e 的黑环取自 DAE，左臂 UR3 的黑环按网格局部范围近似。光照与渲染器会影响最终观感。

**在其他仿真器中使用**　从仓库根目录运行下列命令，导出只需 Python 和 NumPy。每次修改材质或几何后重新导出。

```bash
python -m dual_arm_model.materials.export_urdf --zip
```

解压 `dual_arm_model/outputs/dual_pgi_portable.zip`，在目标软件中打开 `portable/dual_pgi.urdf`，保留旁边的 `visual/` 和 `modules/`。支持多个 visual 及 URDF 颜色的加载器可直接显示黑环、型材槽、白色 ABS 和梯形铝板。若导入器提供材质来源选项，选择 URDF 颜色。可选的 PyBullet 检查命令为 `python dual_arm_model/preview.py --portable --check`。

通用版按颜色拆分视觉网格，保留原始关节、惯量和碰撞定义。标准 URDF 颜色无法保留金属度、粗糙度和镜头细节。包内的 `materials.json` 可由目标渲染器按同名材质读取，`d435_rgb.json` 和 `pregrasp.json` 供设置传感器与初始姿态，均需目标程序主动读取。坐标系连杆没有显式惯量，PyBullet 会给出默认质量警告，动力学使用前需核查。原始 `dual_pgi.urdf` 保持建模源文件的用途，导出目录由脚本生成，勿手工维护。

## 查看平台

从仓库根目录运行，鼠标左键旋转、右键平移、滚轮缩放。

```powershell
conda activate mujoco_env
cd .\dual_arm_model\mujoco_preview
python platform_preview.py
```

| 目的 | 在 mujoco_preview 内运行 |
|---|---|
| 查看全零位或保存当前默认姿态图 | `python platform_preview.py --zero` 或 `python platform_preview.py --render platform.png` |
| 单独查看全开末端总成 | `python wrist_frames.py`，按 1–4 分别切换法兰、指尖 TCP、胶垫几何中点、D435 RGB 光学坐标系，T 切换透明度。红绿蓝分别为 +X、+Y、+Z |
| 整机简洁预览（无环境布景） | `python preview.py dual`，可加 `--zero` |
| 查看带垫整机 | `python platform_preview.py --pads`，使用[共用胶垫尺寸](pgi_pad.json)，未压缩净开度 0–76.6 mm，仅此模式限制预览滑块至胶垫初触。默认仍为裸爪 |
| 查看单个模块 | `python preview.py wrist`，可替换为 platform、ur3、ur3e、pgi、wrist_pgi、wrist_bracket、wrist_d435、head、camera_stand 或 d435 |
| 查看接插件 | `python preview.py ws20_plug` 或 `python preview.py ws20_socket`。名称末尾加 `_connector` 或 `_holder` 可只看本体或座 |
| 检查所有独立模块 | `python preview.py --check` |

### 相机视锥

运行 `python platform_preview.py` 即可同时显示头部和双腕三台 D435 的 RGB 视锥。交互预览与导出图片均使用 MuJoCo 原生 `mjVIS_CAMERA`，视锥不透明度为 5%。

三台相机按 [RealSense 官方 D435 模型](https://github.com/realsenseai/realsense-ros/blob/960306819f45006ca3f903aa046bed32c509679a/realsense2_description/urdf/_d435.urdf.xacro) 的标称外参定位。以本地 `D435_Solid.stl` 为参考，+X 沿外壳长边，+Y 向上，+Z 朝镜头前方。深度原点为 (17.5, 0, −4.3) mm，RGB 光心为 (32.5, 0, −4.3) mm。RGB 相对深度沿 +X 偏移 15 mm，轴向退距由 4.2 mm 与 0.1 mm 相加得到。

预览显示 RGB 视锥，采用[官方标称视场](https://www.realsenseai.com/wp-content/uploads/2025/09/Intel-RealSense-D400-Series-Datasheet-October-2025.pdf#page=67)水平 69°、垂直 42°。视锥长度仅用于展示，未考虑遮挡、有效测距和实测内外参。腕部视锥随夹爪姿态变化。

### 预抓取初始姿态

MuJoCo 通过原生 `mjFRAME_SITE` 显示平台坐标轴，红、绿、蓝分别表示 +X、+Y、+Z。安装座与立柱保持不透明，平台坐标轴向外延长。

| 机械臂 | 平台系 TCP 位置（mm） | 绕平台 Y 轴旋转 | URDF 各自 base_link 系 TCP 位置（mm） |
|---|---|---|---|
| 左 UR3 | −100, −400, 100 | +89.999° | 400, 80.603, 60.392 |
| 右 UR3e | 100, −400, 100 | −89.999° | 400, −80.603, 60.392 |

[预抓取配置](pregrasp.json)保存平台原点（m）、两侧 TCP 目标变换和 12 个关节角（rad）。MuJoCo 与 PyBullet 预览启动时加载，直接导入 URDF 的其他软件需单独加载关节角。保留[官方参考角](references/official/ur/initial_positions.yaml)用于参数对照。整机预览默认不加载接插件及支撑座。

旧控制程序的 174 mm 与当前模型的 176 mm 均为估测值。本次使用 URDF 的基座安装变换和双 PGI 参考 TCP（沿 tool0 的 +Z 偏移 167.5 mm），选择双肘外展的逆解。基座或 TCP 实测更新后，在本目录运行 `python solve_pregrasp.py` 重新求解（需 NumPy、SciPy）。这些坐标仅适用于模型预览，尚未校准至实机控制器。

在 dual_arm_model 目录用 `conda run -n pybullet_env python preview.py --check` 检查 URDF 安装关系。这个同名脚本使用 PyBullet 和整机默认关节角。用 `python references/official/ur/compare.py` 在终端复核机械臂参数，需要 NumPy、SciPy 和 PyYAML。脚本不会覆盖初始台账。

## WS20 零件坐标系

平台和双夹爪坐标系定义在 [整机 URDF](dual_pgi.urdf) 中。四个 WS20 零件各自使用独立 URDF，根连杆定义零件坐标系，`visual` 和 `collision` 的 `origin` 将原始 CAD 网格对齐到该坐标系。

| 零件 | 根连杆原点 | +Z 方向 |
|---|---|---|
| [公头](modules/ws20_plug/connector.urdf)、[母头](modules/ws20_socket/connector.urdf) | 插接端面圆心 | 垂直端面向外 |
| [公座](modules/ws20_plug/holder.urdf)、[母座](modules/ws20_socket/holder.urdf) | 底面圆心 | 垂直底面向上 |

## WS20 后续任务约定

1. 每轮重置时，在双臂可达的台面区域内随机放置两座。两座不重叠，底面完整落在台面内，并预留进爪和提起空间。
2. 在各自座的局部坐标系内小范围随机放置公头和母头，检查稳定性与穿透。
3. 单轮内两座固定，模拟双面胶粘牢的效果。两个接插件可独立抓取并与座自然分离。下一轮重新采样。

以上为后续仿真约定。实物校准时优先核对腕部安装、负载和三路相机外参，保留本次记录作为比较基准。
