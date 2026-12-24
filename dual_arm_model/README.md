# UR3 + UR3e 双臂机器人平台

本平台用于 WS20 航空接插件双臂协同装配研究。左臂为 UR3，右臂为 UR3e，两侧都使用大寰 PGI-140-80 二指夹爪。每侧腕部各装一台 D435，工作台上方另装一台固定 D435。

**[双臂平台模型文件第一版](双臂平台模型文件第一版.md)** 记录整机各部件及 WS20 公母头与支撑座的初始参数。[整机 URDF](dual_pgi.urdf) 是当前装配与动力学参数的依据。MuJoCo 窗口用于静态检查外观和姿态，尚未验证动力学、碰撞、相机成像或力控插接。

**[实测、参数辨识与精细校准方法](双臂平台实测、参数辨识与精细校准方法.md)** 涵盖双臂基座与 TCP、三路 RGB-D 视野、手眼标定、负载辨识、碰撞与插接验收。实测结果另存第二版。

![两臂采用 UR ROS 2 初始关节角的整机预览](mujoco_preview/platform.png)

## 模型和参数从哪里来

| 部件 | 几何来源及项目文件 | 参数依据 |
|---|---|---|
| 左 [UR3](modules/ur3/) 与右 [UR3e](modules/ur3e/) | 从原 PyBullet Ubuntu 工程的 dualarm_description 迁入。visual 为 DAE，collision 为 STL。视觉网格分别保留 68,588 和 131,817 个三角面 | [UR 官方 ROS 2 描述库](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/tree/rolling/config) 的运动学、质量、质心、惯量、关节限制及初始姿态已[本地归档](references/official/ur/)。倾斜安装关系来自自制平台 |
| [工作台与双臂安装座](modules/platform/) | 课题组自制平台，沿用原整机的 base_desk 和 base_connector | 中空工作台采用暂定质量。中央安装座按铝合金有效体积估算 |
| [二指夹爪](modules/pgi/) | URDF 沿用自绘 PGI 分件。MuJoCo 整机采用自绘 PGI装配体2 导出的[高精度腕部组件](modules/wrist_camera/pgi_v2/) | [大寰 PGI-140-80 规格书](https://www.dh-robotics.com/wp-content/uploads/2022/01/PGI-Series.pdf)及[原项目操作手册](references/official/pgi_manual.pdf)。[PGIA 本体图](references/official/gripper/body.pdf)只供尺寸比对，[共用指尖图](references/official/gripper/finger.pdf)用于核对安装接口 |
| 眼在手上，左右腕部支架 | 课题组视觉夹爪模型中的 PGI装配体2，保留[安装板](modules/wrist_camera/pgi_v2/wrist_bracket.stl)与[装配变换](modules/wrist_camera/pgi_v2/parts.json) | 拓竹 A1 打印，ABS、内部填充 30%。材料密度参考 [Bambu ABS 技术表](https://store.bblcdn.com/s7/default/23b4cf2b83d5470bb96d19970b5f3ae8/Bambu_ABS_Technical_Data_Sheet_V3.pdf) |
| 眼在手外，[固定支架](modules/camera_stand/) | 原 base_camera.stl 拆出的立柱、横梁和打印安装座。URDF 使用三件组合网格，预览和估算使用分件 | 按现有 4040 型材截面和 ABS 打印件估算。固定总成不随机械臂运动 |
| 三台 [RealSense D435](modules/d435/D435_Solid.stl) | 从 [RealSense D400 官方 CAD](https://dev.realsenseai.com/docs/stereo-depth-camera-d400/#cad-files) 中的 D435_Solid.SLDPRT 导出，三台共用一个 STL | [官方 ROS D435 宏](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/urdf/_d435.urdf.xacro) 提供惯性参数。[D400 数据表 3-52](https://www.realsenseai.com/wp-content/uploads/2025/09/Intel-RealSense-D400-Series-Datasheet-October-2025.pdf#page=69)用于质量交叉核对。惯量异常见台账 |
| [WS20 插头](modules/ws20_plug/)与[插座](modules/ws20_socket/) | 课题组原 WS20 插头、插座装配体拆分导出。各目录仅含 connector.stl 和 holder.stl，保留原装配坐标 | 四件独立存放，尚未写入整机 URDF。公母对应关系以实物针孔为准 |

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
| 只看工作台和双臂 | `python preview.py dual`，可加 `--zero` |
| 查看单个模块 | `python preview.py wrist`，可替换为 platform、ur3、ur3e、pgi、wrist_pgi、wrist_bracket、wrist_d435、head、camera_stand 或 d435 |
| 查看接插件 | `python preview.py ws20_plug` 或 `python preview.py ws20_socket`。名称末尾加 `_connector` 或 `_holder` 可只看本体或座 |
| 检查所有独立模块 | `python preview.py --check` |

整机预览默认不加载接插件及支撑座。两臂使用[官方初始配置](references/official/ur/initial_positions.yaml)，与实机控制器保存的 Home 位可能不同。整机、双臂、单臂和 PyBullet 检查均以此姿态为起点。全零位仅用于显式对照。

在 dual_arm_model 目录用 `conda run -n pybullet_env python preview.py --check` 检查 URDF 安装关系。这个同名脚本使用 PyBullet 和整机默认关节角。用 `python references/official/ur/compare.py` 在终端复核机械臂参数，需要 NumPy、SciPy 和 PyYAML。脚本不会覆盖初始台账。

## WS20 后续任务约定

1. 每轮重置时，在双臂可达的台面区域内随机放置两座。两座不重叠，底面完整落在台面内，并预留进爪和提起空间。
2. 在各自座的局部坐标系内小范围随机放置公头和母头，检查稳定性与穿透。
3. 单轮内两座固定，模拟双面胶粘牢的效果。两个接插件可独立抓取并与座自然分离。下一轮重新采样。

以上为后续仿真约定。实物校准时优先核对腕部安装、负载和三路相机外参，保留本次记录作为比较基准。
