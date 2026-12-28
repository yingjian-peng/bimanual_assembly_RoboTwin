# 右腕 UR3e D435 标定

先看[环境和棋盘格约定](../README.md)。以下命令在 `right_camera` 内执行，只使用[本机配置](config.json)和本机 data 目录。

## 01　检查连接

```bash
python 01_check_camera.py
python 01_check_camera.py --list
# 将本机序列号填入 config.json 后再开流
python 01_check_camera.py --live --seconds 30 --preview
```

首条可离线执行。--list 枚举所有设备。--live 只开启本机并保存 camera.json。无桌面时去掉 --preview。

## 02　获取本机出厂内参

以下三条命令任选其一。直接读取需要安装 pyrealsense2，使用报告时无需连接设备。

```bash
python 02_camera_intrinsics.py --live                 # 直接读取本机 D435
python 02_camera_intrinsics.py                        # 使用本目录第 01 步的 camera.json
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

在对应配置核对 robot_ip 和 tcp_offset。偏移是法兰到当前 TCP 的 `[x,y,z,rx,ry,rz]`，单位 m、rad，后三项为旋转向量。确认无偏移时才填六个零。固定标定板，人工改变腕部姿态，覆盖至少两条不平行的旋转轴。停稳后每次执行一条命令，建议 20–30 组求解样本，另取 8–12 组独立验证样本。

```bash
python 04_capture_samples.py fit --live
python 04_capture_samples.py validation --live
```

## 05　求解与验证

```bash
python 05_extrinsics.py solve
python 05_extrinsics.py validate
```

使用 `T_B_F = T_B_TCP @ inv(T_F_TCP)` 还原法兰，求解 `T_F_C`。验证的是固定板在基座系下的一致性。 求解集和验证集分别位于 data/fit 和 data/validation。结果保存在 data/results/candidate.json 和 data/results/validation.json。已有文件不会被覆盖，新一轮实验前先归档。
