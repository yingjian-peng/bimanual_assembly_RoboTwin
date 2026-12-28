# path02_handeye: UR5 + D435 眼在手上标定

这个文件夹用于在 Ubuntu 22.04 + `admittance_env` conda 环境下完成 UR5 机械臂和 Intel RealSense D435 相机的眼在手上标定。脚本也保留 Windows 可用的路径处理。

参考来源：

```text
/home/peng/yolov8_project/path02_handeye
```

区别是：这里不依赖 ROS2，不使用 ROS2 service，不需要 `rclpy`。采集过程改成 OpenCV 窗口键盘操作，机械臂位姿通过 UR RTDE 读取。

## 1. 默认配置

默认配置文件：

```text
config/handeye_windows.yaml
```

当前默认标定板参数：

```text
棋盘格方格数: 12 x 9
OpenCV 内角点: 11 x 8
方格边长: 0.010 m
```

默认 UR IP：

```text
192.168.1.102
```

如果你的 UR5 IP 不一样，优先修改：

```text
config/handeye_windows.yaml
```

也可以在命令行里临时覆盖：

```bash
python scripts/capture_samples.py --robot-ip 192.168.1.102
```

采集前建议先单独测试 RTDE：

```bash
python scripts/test_rtde_connection.py
```

## 2. 环境检查

打开终端：

```bash
conda activate admittance_env
hash -r
export PATH="$CONDA_PREFIX/bin:$PATH"
unset PYTHONPATH
cd /home/peng/yolov8_project/path02_handeye
```

检查基础依赖：

```bash
python -c "import cv2, pyrealsense2, yaml; print('camera/cv/yaml ok')"
```

检查 UR RTDE：

```bash
python -c "import rtde_receive; print('ur-rtde ok')"
```

如果提示找不到 RTDE 客户端，在 `admittance_env` 中安装：

```bash
python -m pip install ur-rtde
```

脚本同时兼容 `ur-rtde` 的 `rtde_receive` 模块和 Universal Robots 官方 RTDE Python Client Library 的 `rtde` 模块。

## 3. 数据目录

脚本会自动创建：

```text
data
├── images
│   ├── raw
│   ├── annotated_capture
│   └── annotated_solve
├── poses
│   └── samples.csv
├── intrinsics
│   ├── camera_intrinsics.npz
│   └── camera_intrinsics.yaml
├── results
│   ├── handeye_result.yaml
│   ├── handeye_result_numpy.py
│   ├── handeye_result.txt
│   └── target_poses_in_camera.csv
└── validation
    ├── images
    │   ├── raw
    │   ├── annotated_capture
    │   └── annotated_eval
    ├── poses
    │   └── validation_samples.csv
    └── results
        ├── validation_result.yaml
        ├── validation_result.txt
        └── validation_per_sample.csv
```

## 4. 第一步：采集标定样本

连接 D435，确认 UR5 控制器在线，然后运行：

```bash
conda activate admittance_env
cd /home/peng/yolov8_project/path02_handeye
python scripts/capture_samples.py
```

窗口快捷键：

```text
s  保存当前有效样本
d  删除最后一组样本
q  退出
```

保存一组样本时，程序会同时保存：

- 棋盘格原始图像
- 棋盘格角点可视化图像
- 当前 UR TCP 位姿 `[x, y, z, rx, ry, rz]`
- 当前彩色相机内参
- `T_base_tcp` 齐次矩阵

建议采集：

```text
12 到 20 组标定样本，最低不要少于 10 组
```

采集姿态建议：

- 标定板固定不动，相机随 UR5 末端移动。
- 每次采样前机械臂停稳。
- 不要只平移，要有明显旋转变化。
- 棋盘格要完整出现在画面里。
- 姿态覆盖左上、右上、左下、右下、近距离、远距离。
- 图像要清晰，避免强反光和运动模糊。

## 5. 第二步：求解手眼矩阵

采集完成后运行：

```bash
python scripts/solve_handeye.py
```

默认使用 OpenCV 的 `TSAI` 方法。如果要换方法：

```bash
python scripts/solve_handeye.py --calibration-method PARK
```

可选方法：

```text
TSAI
PARK
HORAUD
ANDREFF
DANIILIDIS
```

最重要的结果文件：

```text
data/results/handeye_result_numpy.py
```

里面包含：

```python
T_camera_to_tcp = np.array([...])
T_tcp_to_camera = np.array([...])
```

坐标含义：

```text
T_camera_to_tcp:
    把相机坐标系下的点变换到 TCP 坐标系

T_tcp_to_camera:
    把 TCP 坐标系下的点变换到相机坐标系
```

## 6. 第三步：采集验证样本

验证样本必须是新的姿态，不要和标定样本混用。

运行：

```bash
python scripts/capture_samples.py --validation
```

快捷键仍然是：

```text
s  保存当前有效验证样本
d  删除最后一组验证样本
q  退出
```

建议采集：

```text
8 到 15 组验证样本
```

## 7. 第四步：验证手眼结果

运行：

```bash
python scripts/validate_handeye.py
```

验证结果输出到：

```text
data/validation/results
```

重点看：

```text
translation_error_mean_mm
translation_error_max_mm
rotation_error_mean_deg
rotation_error_max_deg
```

一般经验：

```text
平移误差均值 1 到 3 mm：很好
平移误差均值 3 到 5 mm：基本可用
平移误差均值大于 5 mm：建议重新采集更好的样本
```

旋转误差通常希望平均在 `1` 到 `2 deg` 左右。

## 8. 和视觉识别坐标的关系

`path01_vision` 的实时识别脚本输出的是目标点在 D435 相机坐标系下的位置：

```text
p_camera = [X, Y, Z, 1]^T
```

手眼标定完成后，可以用：

```text
p_tcp = T_camera_to_tcp @ p_camera
```

如果当前 UR5 的 TCP 位姿是 `T_base_tcp_current`，那么目标点在机器人基座坐标系下的位置是：

```text
p_base = T_base_tcp_current @ T_camera_to_tcp @ p_camera
```

也就是说，最终机器人要抓取或移动到目标附近，一般需要用：

```text
相机坐标 -> TCP 坐标 -> 机器人 base 坐标
```

## 9. 固定工作流

以后每次重新标定，按这个顺序做：

```bash
conda activate admittance_env
cd /home/peng/yolov8_project/path02_handeye

python scripts/capture_samples.py
python scripts/solve_handeye.py
python scripts/capture_samples.py --validation
python scripts/validate_handeye.py
```

完成后，把确认过的：

```text
data/results/handeye_result_numpy.py
```

作为视觉定位和机械臂坐标转换使用的手眼矩阵来源。
