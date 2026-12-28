# 03　三台 D435 标定

进入目标相机目录，按本机 README 的 01–05 顺序执行。配置、采集数据和结果按目录隔离。单机标定无需另外两台相机在线。

| 相机 | 操作说明 | 外参 |
|---|---|---|
| 左腕 UR3 | [左腕标定](left_camera/README.md) | 左 RGB → 左 tool0 |
| 右腕 UR3e | [右腕标定](right_camera/README.md) | 右 RGB → 右 tool0 |
| 固定头部 | [头部标定](head_camera/README.md) | 头部 RGB → 平台 |

## 无设备时

在 `03_cameras` 下运行。配置检查仅需 Python 标准库。离线测试使用临时样本，不会写入正式数据目录。

```bash
python all_cameras.py check
python -m pip install -r requirements.txt
python test_offline.py -v
```

接入 D435 时安装 `pyrealsense2`，腕部采集还需要 `ur-rtde`。腕部外参采集前确认[机械臂基座](../01_robot_arms/README.md)及[腕部安装](../02_grippers/README.md)。脚本只读 RTDE，不下发运动指令。

## 棋盘格与坐标约定

三机共用 [board.json](board.json) 的 12×9 格棋盘板，格距 10 mm，内角点 11×8。棋盘区域 120×90 mm，首末内角点跨度 100×70 mm。以首个内角点为原点，沿 11 点方向为 +X，沿 8 点方向为 +Y。用板外标记核对每组 `corners.png` 的原点及红 X、绿 Y 方向，排除翻转样本。

`T_A_B` 将 B 系变换到 A 系。平移单位 m，姿态用旋转矩阵表示。各机数据默认不提交 Git，请按序列号和流配置单独归档。

## 三机联检

回到 `03_cameras`，检查三机同时开流。再让三机观察同一块静止的板，各采一组 独立验证样本（04_capture_samples.py validation）。填写 `scene.json` 中的样本目录名和两臂基座到平台的实测 4×4 变换。下方 null 是待填值。可增加 `T_W_P` 用于检查绝对误差。

```json
{
  "left_camera": {"id": "左腕样本编号", "T_W_B": null},
  "right_camera": {"id": "右腕样本编号", "T_W_B": null},
  "head_camera": {"id": "头部样本编号"}
}
```

```bash
python all_cameras.py check --live --output cameras.json
python all_cameras.py validate scene.json
```

腕部用 `T_W_C = T_W_B @ T_B_F @ T_F_C`。三机两两比较板位姿，输出位置差 mm 和角度差 °。覆盖装配区中心、边缘和典型高度。两两一致性不能替代绝对精度验收。

## 维护与验收

单机步骤在对应相机目录内维护。设备操作在 [devices.py](common/devices.py)，坐标数学在 [calibration.py](common/calibration.py)，配置及文件格式在 [camera_io.py](common/camera_io.py)。修改后运行离线测试。

- 用各流实际内参反投影边界像素，与工作台、抓取高度及插接端面所在平面求交。分别记录 RGB 可见区和深度达标区，标出夹指、线缆、支架及另一机械臂造成的遮挡。
- 在典型开度、腕部姿态和工作距离下，对实物公母头检查定位键可见性、反光处深度空洞及重复定位误差。每点可先记录 30 帧，按任务容差筛选可用区域。
- 配对保存相机帧号、设备时间、主机接收时间及机械臂状态时间。用共同可观测事件估计偏移、抖动与漂移。时钟映射未验证时，只用停稳数据作几何标定。

### 验收记录

| 独立验证指标 | 左腕 | 右腕 | 头部 |
|---|---|---|---|
| RGB 重投影 RMS / P95，px | 待测 | 待测 | 待测 |
| 深度偏差 / 标准差，mm，及有效像素率 | 待测 | 待测 | 待测 |
| 平台系目标位置 / 姿态误差，mm / ° | 待测 | 待测 | 待测 |
| 有效距离、覆盖区域与遮挡姿态 | 待测 | 待测 | 待测 |
| 时间偏移 / 抖动，ms | 待测 | 待测 | 待测 |
| 验证集、容差与结论 | 待验证 | 待验证 | 待验证 |

按序列号与流配置保存原始帧、标定参数、验证集和误差报告。分辨率变化后重新核对内参，重装或支架变形后重验外参。验证通过后将候选参数写入第二版记录，保留[第一版模型](../../dual_arm_model/双臂平台模型文件第一版.md)用于对比。
