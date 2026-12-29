# 右腕 UR3e D435 眼在手上标定

相机刚性安装在右腕，随 UR3e 法兰移动。03–06 期间棋盘板固定在工作台上，不能移动。最终求出彩色相机到右臂当前 TCP 的变换 `T_TCP_C`。

先看[环境和棋盘格约定](../README.md)。以下命令在 `right_camera` 内执行，使用[本机配置](config/config.json)。

- `config/` 保存设备配置、检测报告和出厂内参。
- `data/` 只保存采集样本，包括图像和对应的机械臂位姿记录。
- `results/` 保存外参求解结果和验证报告。

## 01　检查连接

```bash
python 01_check_camera.py
```

只连接当前一台 D435。程序以 640×480、30 FPS 开流，预览 30 秒，按 q 可提前结束。无桌面时仅采集。随后读取设备参数，自动绑定序列号并保存 `config/config.json` 和 `config/camera.json`，最后关闭相机。保留机械臂配置。已有序列号不匹配时停止保存，重新检测前请先归档旧报告。

## 02　离线整理出厂标定参数

```bash
python 02_camera_intrinsics.py
```

无需连接设备。程序读取 `config/config.json` 和第 01 步的 `config/camera.json`，核对设备和流配置，校验内参、畸变、深度尺度及外参。将两组内参矩阵 K 和深度到彩色的变换矩阵 T_C_D 连同原始参数保存到 `config/factory.json`。已有文件不会覆盖。

## 03　采集 18 组标定样本

示教器已设置 TCP。标定、验证和使用外参时保持同一 TCP，无需在本地填写偏移。

```bash
python 03_capture_calibration.py
```

手动移动右臂，让棋盘格始终完整可见，覆盖至少两条不平行的旋转轴。程序仅读取 RTDE。停稳后按空格采集，按 q 暂停，重新运行可续采。每组在 `data/calibration/<时间戳>/` 保存 color.png、depth.png、corners.png 和 sample.json。检查各组坐标轴是否从同一物理角点出发、方向一致。重投影误差仅记录。移走无效样本后可补采。

## 04　求解眼在手上外参

```bash
python 04_solve_extrinsics.py
```

直接读取示教器当前 TCP 位姿，利用 `T_B_TCP @ T_TCP_C @ T_C_P = T_B_P` 中棋盘板相对基座固定的条件求解。将相机到当前 TCP 的 `T_TCP_C`、棋盘板到基座的 `T_B_P` 和拟合误差保存到 `results/extrinsics.json`。

## 05　另采 12 组验证样本

```bash
python 05_capture_validation.py
```

保持棋盘板、相机安装和 TCP 设置不变，手动选择 12 个新姿态。操作同 03，样本保存到 `data/validation/`。

## 06　独立验证

```bash
python 06_validate_extrinsics.py
```

对每组验证数据计算 `T_B_TCP @ T_TCP_C @ T_C_P`，与 04 保存的 `T_B_P` 比较。最大平移误差 ≤ 1 mm 且最大旋转误差 ≤ 0.5° 时通过。结果写入 `results/validation_report.json`。该检查衡量固定板位姿的一致性，绝对定位精度还需独立测量基准。新一轮标定前请归档原有样本、外参和报告。
