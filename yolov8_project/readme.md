# YOLOv8 视觉抓取工程文件说明

本工程用于实现“菜品视觉识别 → 相机三维定位 → 手眼标定 → 机械臂联动 → 夹爪控制”的完整流程。项目按功能拆分为多个阶段目录。

## Ubuntu 22.04 快速开始

本工程已按 Linux 路径和 Ubuntu 串口命名方式整理。建议始终从工程根目录运行：

```bash
cd /home/peng/yolov8_project
conda activate admittance_env
hash -r
unset PYTHONPATH
export PATH="$CONDA_PREFIX/bin:$PATH"
which python
python check_environment.py
```

本工程脚本不使用 ROS2。若终端此前执行过 `source /opt/ros/humble/setup.bash`，保留 ROS 的 `PYTHONPATH` 可能让 Python 优先加载系统目录中的同名包；`unset PYTHONPATH` 可以确保优先使用 `admittance_env` 中安装的依赖。

如果 `which python` 仍然不是 `/home/peng/miniconda3/envs/admittance_env/bin/python`，直接使用该绝对路径运行，或重新初始化 Conda：

```bash
source /home/peng/miniconda3/etc/profile.d/conda.sh
conda activate admittance_env
hash -r
export PATH="$CONDA_PREFIX/bin:$PATH"
unset PYTHONPATH
```

如果自检提示缺少 `torch`，先按本机 CPU/CUDA 配置安装 PyTorch，再安装工程依赖：

```bash
python -m pip install torch torchvision
python -m pip install -r requirements-ubuntu22.04.txt
python -m pip install ur-rtde
```

Ubuntu 下 RealSense 还需要系统已安装 librealsense 和对应 USB udev 规则。若实时脚本提示 `could not initialize udev monitor`，优先检查 D435 是否插入、`realsense-viewer` 是否能发现相机，以及当前用户是否有 USB 设备访问权限。机械臂 RTDE 需要机器人与本机网络互通；夹爪串口通常是 `/dev/ttyUSB0` 或 `/dev/ttyACM0`。

常用入口：

```bash
python path01_vision/scripts/prepare_dataset.py
python path01_vision/scripts/train.py
python path01_vision/scripts/realsense_dish_pose.py
python path02_handeye/scripts/test_rtde_connection.py
python path03_vision_arm_linkage/scripts/object_to_base.py
python path04_gripper_test/scripts/test_gripper_rtu.py --port /dev/ttyUSB0
```

如果当前 shell 中的 `python` 被 PlatformIO 或系统 Python 抢先，可以使用工程自带启动器：

```bash
bash run_ubuntu.sh path01_vision/scripts/realsense_dish_pose.py
```

## 一、目录总览

```text
/home/peng/yolov8_project
├─ .vscode/                    VS Code 工程配置
├─ path01_vision/              D435 图像采集、数据集制作、YOLOv8 训练与识别
├─ path02_handeye/             相机内参、机械臂位姿采集及手眼标定
├─ path03_vision_arm_linkage/  视觉识别结果转换为机械臂坐标并执行运动
├─ path04_gripper_test/        DH 夹爪 Modbus-RTU 通信测试
├─ path05/                     已验证的单目标抓取放置完整流程
├─ path06/                     双固定放置点抓取验证（点1/点2轮换）
├─ readme.md                   本工程文件说明
└─ 各目录下的 README.md        对应阶段的详细使用说明
```

## 二、各目录及文件作用

### 1. `.vscode/`

| 文件 | 作用 |
|---|---|
| `c_cpp_properties.json` | C/C++ 插件的编译器、头文件和 IntelliSense 配置。 |
| `launch.json` | VS Code 调试启动配置。 |
| `settings.json` | 项目级编辑器和 Python 开发设置。 |

### 2. `path01_vision/`：视觉识别

用于使用 Intel RealSense D435 采集图像、准备 YOLO 数据集、训练菜品检测模型，并输出菜品在相机坐标系下的三维坐标。

| 文件或目录 | 作用 |
|---|---|
| `README.md` | 视觉模块的详细操作流程和注意事项。 |
| `classes.txt` | 菜品类别名称列表，类别顺序必须与标注文件一致。 |
| `scripts/capture_d435_images.py` | 连接 D435，实时采集并保存彩色图像；同时预留深度数据保存目录。 |
| `scripts/prepare_dataset.py` | 检查标注文件，并将原始图像和标签划分为训练集、验证集。 |
| `scripts/train.py` | 根据 `dataset/dish/data.yaml` 训练 YOLOv8 模型。 |
| `scripts/realsense_dish_pose.py` | 加载模型进行实时检测，结合深度图计算目标在相机坐标系下的 XYZ 坐标。 |
| `dataset/dish/images/` | YOLOv8 训练和验证图像。 |
| `dataset/dish/labels/` | 与图像对应的 YOLO 格式标注文件。 |
| `dataset/dish/data.yaml` | 数据集路径、类别数量和类别名称配置。 |
| `raw_d435/images/` | D435 采集的原始彩色图像。 |
| `raw_d435/labels/` | 原始图像的人工标注文件。 |
| `raw_d435/depth_npy/` | 深度数组预留目录。 |
| `models/yolov8n.pt` | YOLOv8 基础预训练模型。 |
| `models/best.pt` | 当前训练得到的最佳菜品检测模型。 |
| `runs/` | YOLOv8 训练结果、评估曲线和预测可视化文件。 |

### 3. `path02_handeye/`：手眼标定

用于采集相机图像、机械臂位姿和标定板数据，计算相机与机械臂之间的坐标变换，并对标定结果进行验证。

| 文件或目录 | 作用 |
|---|---|
| `README.md` | 手眼标定的完整操作说明。 |
| `config/handeye_windows.yaml` | 相机、机械臂、棋盘格、采样和求解参数配置；文件名保留以兼容已有数据。 |
| `scripts/common.py` | 公共工具函数，包括配置读取、棋盘格处理、位姿变换和矩阵读写。 |
| `scripts/test_rtde_connection.py` | 测试与 UR 机械臂 RTDE 接口的连接。 |
| `scripts/capture_samples.py` | 采集手眼标定样本，包括图像、棋盘格角点和机械臂位姿。 |
| `scripts/solve_handeye.py` | 根据采样数据计算手眼变换矩阵并输出结果。 |
| `scripts/validate_handeye.py` | 使用验证样本评估手眼标定误差。 |
| `data/intrinsics/` | 相机内参和畸变参数（NPZ/YAML）。 |
| `data/poses/` | 标定采样时记录的机械臂和目标位姿。 |
| `data/images/` | 手眼标定采集的图像。 |
| `data/results/` | 手眼标定结果、变换矩阵和目标位姿结果。 |
| `data/validation/` | 手眼标定验证数据、逐样本误差和验证结论。 |

### 4. `path03_vision_arm_linkage/`：视觉与机械臂联动

用于将视觉检测得到的目标坐标从相机坐标系转换到机械臂基座坐标系，并根据目标选择结果控制 UR 机械臂运动。

| 文件或目录 | 作用 |
|---|---|
| `README.md` | 视觉联动模块的使用方法和安全说明。 |
| `scripts/object_to_base.py` | 检测目标并将相机坐标转换为 TCP/基座坐标，主要用于坐标验证和显示。 |
| `scripts/select_and_move_to_object.py` | 检测多个目标、选择目标、规划目标位姿，并通过 RTDE/URScript 控制机械臂移动。 |
| `models/best.pt` | 联动流程使用的 YOLOv8 菜品检测模型。 |
| `calibration/handeye_result.yaml` | 手眼标定矩阵的 YAML 格式结果。 |
| `calibration/handeye_result.txt` | 手眼标定结果的文本摘要。 |
| `calibration/handeye_result_numpy.py` | 可被 Python 直接导入的手眼变换矩阵。 |
| `.ultralytics/` | Ultralytics 的本地缓存和运行设置。 |

### 5. `path04_gripper_test/`：夹爪通信测试

用于在 Ubuntu 或 Windows 下通过串口 Modbus-RTU 测试 DH 夹爪的初始化、开合、速度、力度和状态反馈。

| 文件 | 作用 |
|---|---|
| `README.md` | 夹爪测试环境和运行说明。 |
| `requirements.txt` | 夹爪测试所需的 Python 依赖。 |
| `scripts/test_gripper_rtu.py` | 连接指定串口，读写 DH 夹爪寄存器，执行初始化、打开、关闭和状态读取。 |

### 6. `path05/`：已验证的完整抓取流程

`path05/scripts/grasp_cycle.py` 已在实体机械臂上完成视觉识别、坐标转换、抓取、放置和回零的完整验证，作为后续扩展的稳定基线。

### 7. `path06/`：双固定放置点验证

`path06/scripts/grasp_cycle.py` 基于 `path05` 增加两个机器人 base 坐标系下的固定放置点，并按点 1 → 点 2 → 点 1 的顺序轮换：

| 放置点 | X (m) | Y (m) |
|---|---:|---:|
| 1 | -0.350 | -0.310 |
| 2 | -0.490 | -0.310 |

当前版本仍使用键盘 `m` 逐次触发一次抓取周期，适合先放置两个菜品做两次实体验证；动作执行期间新的触发会被忽略。固定点验证通过后，可运行 `path06/ui_app.py` 使用 PyQt 点菜界面，一次最多选择两道菜品。

运行 PyQt UI 的环境需要使用 `opencv-python-headless`，避免普通 `opencv-python` 自带的 Qt 与 PyQt5 冲突。UI 进程与硬件进程通过 multiprocessing 隔离，旧的键盘窗口入口如果需要 `cv2.imshow`，请保留普通 OpenCV 的独立环境运行，不要与 UI 环境混用。

运行方式：

```bash
python path06/scripts/grasp_cycle.py
```

## 三、推荐执行顺序

1. 在 `path01_vision` 中采集并标注图像，运行数据集整理和 YOLOv8 训练。
2. 将训练得到的 `best.pt` 放入视觉模块和联动模块的 `models/` 目录。
3. 在 `path02_handeye` 中完成相机内参和手眼标定，并检查验证误差。
4. 将有效的手眼结果复制到 `path03_vision_arm_linkage/calibration/`。
5. 先运行 `object_to_base.py` 验证坐标转换，再运行 `select_and_move_to_object.py` 做机械臂联动。
6. 机械臂运动确认安全后，再在 `path04_gripper_test` 中测试夹爪通信和动作。
7. 在实体机械臂上运行 `path06/scripts/grasp_cycle.py`，先验证两个固定放置点的轮换。

## 四、重要说明

- 运行前请确认 Python 环境、D435 相机、UR 机械臂网络连接和夹爪串口配置正确。
- 修改模型、相机内参或手眼标定结果后，应重新验证坐标和机械臂运动范围。
- 机械臂联动脚本涉及真实运动，首次运行应降低速度并保持急停可用。
- `__pycache__/`、`.ultralytics/` 和 `runs/` 多为运行产生的缓存或结果文件，不是核心源代码。
