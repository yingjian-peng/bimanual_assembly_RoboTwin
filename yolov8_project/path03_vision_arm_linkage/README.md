# path03_vision_arm_linkage: 视觉与机械臂联动

这个文件夹用于把前两部分结果串起来：

```text
path01_vision  -> YOLOv8 菜品识别模型
path02_handeye -> D435 相机到 UR5 TCP 的手眼矩阵
path03_vision_arm_linkage -> 实时输出目标相对于机械臂末端 TCP 的位置
```

## 1. 当前文件

```text
path03_vision_arm_linkage
├── models
│   └── best.pt                    # 兼容旧目录保留；脚本默认直接读取 path01_vision/models/best.pt
├── calibration
│   ├── handeye_result_numpy.py     # 兼容旧目录保留；脚本默认直接读取 path02_handeye/data/results/handeye_result_numpy.py
│   ├── handeye_result.yaml
│   └── handeye_result.txt
├── scripts
│   └── object_to_base.py           # 识别目标并转换到 TCP/base 坐标
└── README.md
```

## 2. 坐标转换关系

YOLO + D435 先得到目标点在相机坐标系下的位置：

```text
p_camera = [Xc, Yc, Zc, 1]^T
```

手眼标定结果提供：

```text
T_camera_to_tcp
```

它的含义是：

```text
把相机坐标系下的点转换到 TCP 坐标系
```

目标相对于机械臂末端 TCP 的位置：

```text
p_tcp = T_camera_to_tcp @ p_camera
```

这是当前脚本在图像窗口中显示的主结果。后续机械臂固定在观察姿态时，可以主要使用 `p_tcp` 的 `x/y` 偏移，让末端在安全高度上方做水平平移，移动到目标正上方。

UR RTDE 实时读取当前 TCP 位姿，得到：

```text
T_base_tcp_current
```

目标点在机器人 base 坐标系下的位置：

```text
p_base = T_base_tcp_current @ p_tcp
```

脚本 [object_to_base.py](/home/peng/yolov8_project/path03_vision_arm_linkage/scripts/object_to_base.py) 同时计算 `p_tcp` 和 `p_base`，但图像窗口只显示 `p_tcp`，终端会打印 `camera/tcp/base` 三组坐标用于调试。

## 3. 运行前检查

进入环境：

```bash
conda activate admittance_env
hash -r
export PATH="$CONDA_PREFIX/bin:$PATH"
unset PYTHONPATH
cd /home/peng/yolov8_project/path03_vision_arm_linkage
```

确认依赖：

```bash
python -c "import cv2, pyrealsense2, ultralytics, rtde_receive; print('ok')"
```

确认文件存在：

```text
/home/peng/yolov8_project/path01_vision/models/best.pt
/home/peng/yolov8_project/path02_handeye/data/results/handeye_result_numpy.py
```

## 4. 运行实时识别和 TCP 坐标转换

默认机器人 IP 是：

```text
192.168.1.102
```

运行：

```bash
python scripts/object_to_base.py
```

窗口中会显示：

```text
菜品名称 置信度
tcp=(x, y, z)m
```

终端也会周期性打印：

```text
hongshaorou conf=0.91 camera=(...)m tcp=(...)m base=(...)m
```

启动后，`object_to_base.py` 会先读取当前 TCP 姿态，并设置一个公共初始位置：

```text
base XYZ = (-0.40, 0.20, 0.45) m
```

程序不会自动移动。窗口中先按一次 `m`，才会通过 URScript 发送到该初始位置；按 `q` 可以在移动前退出。初始位置只指定 XYZ，末端的 `rx/ry/rz` 默认保持程序启动时读取到的当前姿态方向。

发送移动指令后，程序会等待 TCP 到达初始位置附近，再开始输出目标坐标；如果在等待时间内没有到达，识别会保持暂停，需要再次按 `m` 重试。

初始位姿到达后，窗口中的第二次 `m` 会将当前置信度最高的目标移动到目标的 base `x/y` 位置，但 TCP 的 `z` 固定保持为初始高度 `0.45 m`，用于先移动到目标上方的安全位置。程序同样会等待 TCP 到达目标位置附近。

## 5. 默认参数

当前长期运行参数固定写在脚本顶部，不通过命令行覆盖：

```text
机器人 IP：192.168.1.102
RTDE：30004
URScript：30002
相机：640 x 480 @ 30 FPS
初始位姿：(-0.40, 0.20, 0.45) m
目标移动高度：0.45 m
有效识别置信度：> 0.80
```

`select_and_move_to_object.py` 也使用同一套固定机器人、相机、模型、手眼矩阵和运动参数。后续如果设备确实不变，不需要修改命令行；需要改参数时直接修改脚本顶部常量。

脚本默认使用以下两个上游结果：

```text
模型：
/home/peng/yolov8_project/path01_vision/models/best.pt

手眼矩阵：
/home/peng/yolov8_project/path02_handeye/data/results/handeye_result_numpy.py
```

如果重新训练模型或重新进行手眼标定，更新上游文件后，`path03` 下次启动会直接读取新结果，不需要再复制文件。

## 6. 注意事项

- 图像窗口只显示 `tcp` 坐标，因为后续抓取阶段主要使用目标相对于末端的 `x/y` 偏移。
- `base` 坐标仍会在终端打印，主要用于调试、验证以及后续生成绝对运动目标。
- 相机必须固定在机械臂末端，且和手眼标定时的安装关系一致，不能重新拧动相机。
- 如果重新安装相机或改变夹具，必须重新做手眼标定。
- 当前脚本输出的是检测框中心区域深度中位数对应的三维点，不是完整菜品几何中心。
- 如果目标表面反光、黑色、透明或深度缺失，`tcp` 和 `base` 坐标都会不稳定。
- 当前工程默认机械臂处于固定观察姿态，这样 `tcp` 坐标的 `x/y` 方向才更适合作为后续水平平移抓取的参考。
