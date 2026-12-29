# 固定头部 D435 标定

先看[环境和棋盘格约定](../README.md)。以下命令在 `head_camera` 内执行，只使用[本机配置](config/config.json)和本机 data 目录。

## 01　检查连接

```bash
python 01_check_camera.py
python 01_check_camera.py --list
# 将本机序列号填入 config/config.json 后再开流
python 01_check_camera.py --live --seconds 30 --preview
```

首条可离线执行。--list 枚举所有设备。--live 只开启本机并保存 config/camera.json。无桌面时去掉 --preview。

## 02　获取本机出厂内参

以下三条命令任选其一。直接读取需要安装 pyrealsense2，使用报告时无需连接设备。

```bash
python 02_camera_intrinsics.py --live                 # 直接读取本机 D435
python 02_camera_intrinsics.py                        # 使用本目录第 01 步的 config/camera.json
python 02_camera_intrinsics.py --report ../cameras.json  # 使用三机联检报告
```

程序核对本机序列号、分辨率和帧率，将彩色和深度各自的 K、畸变模型与系数、深度尺度以及深度到彩色的 T_C_D 保存到 `data/intrinsics/factory.json`。已有文件不会覆盖。此步无需棋盘格或机械臂。

## 03　验证内参与深度

```bash
python 03_validate_rgbd.py capture --live
# 选出棋盘图和同一距离的平面靶深度图，替换示例路径和距离
python 03_validate_rgbd.py rgb rgb_check/*.png
python 03_validate_rgbd.py depth depth_400mm/*.png --distance-m 0.4
```

capture 每次保存一组原始图到 data/raw，不连接机械臂。RGB 检查重投影 RMS 与 P95。深度靶需覆盖中央宽高各 20% 的区域，使用原始 16 位深度图。

## 04　采集外参样本

固定相机，独立测量棋盘格在平台系的位姿。每个文件为 4×4 JSON 数组，前三列为板坐标轴在平台系的方向，第四列为原点位置（m），末行为 `[0,0,0,1]`。只取一个求解基准，换位置并重新测量后采验证样本。板位姿未知时暂缓此步。

```bash
python 04_capture_samples.py fit --live --board board_A.json
python 04_capture_samples.py validation --live --board board_B.json
```

## 05　求解与验证

```bash
python 05_extrinsics.py solve
python 05_extrinsics.py validate
```

头部按 `T_W_C = T_W_P @ inv(T_C_P)` 求解，用独立实测位姿检查误差。 求解集和验证集分别位于 data/fit 和 data/validation。结果保存在 data/results/candidate.json 和 data/results/validation.json。已有文件不会被覆盖，新一轮实验前先归档。
