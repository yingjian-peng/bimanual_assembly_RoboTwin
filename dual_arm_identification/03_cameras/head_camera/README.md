# 固定头部 D435 标定

先看[环境和棋盘格约定](../README.md)。以下命令在 `head_camera` 内执行，使用[本机配置](config/config.json)。

- `config/` 保存设备配置、检测报告和出厂内参。
- `data/` 只保存采集中间数据。先按 `ur3e/` 和 `ur3/` 区分机械臂，再按 `calibration/` 和 `validation/` 区分求解与验证样本，每次采集按时间戳建目录，图像和对应的 `sample.json` 放在一起。每组记录机械臂 TCP 位姿和棋盘格在相机中的位姿。
- `results/` 保存外参求解结果和验证报告。

头部相机的三个文件集中存放在 `config/` 下。

| 文件 | 来源及用途 |
|---|---|
| `config.json` | 第 01 步自动记录设备序列号、分辨率和帧率。 |
| `camera.json` | 第 01 步实时检查报告，记录设备信息、出厂参数、采集时长、有效帧对数、帧号跳变和实测帧率。 |
| `factory.json` | 第 02 步校验参数后生成，包含内参矩阵和深度到彩色的变换矩阵，供后续采集和标定读取。 |

更换设备或修改流配置后，先归档旧报告和内参文件，再重新执行第 01、02 步。旧版的 `data/intrinsics/factory.json` 如果仍与当前配置匹配，可移至 `config/factory.json`。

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

## 03　检查深度精度

```bash
python 03_validate_depth.py
```

让平面靶正对相机并覆盖预览中的绿框，按空格后在终端输入实测轴向距离（米）。保持靶面静止，程序采集 30 帧，取每帧框内非零深度的中位数，计算均值、偏差和帧间标准差（毫米）。30 帧均需有有效深度。平均深度与实测距离的绝对偏差严格小于 2 mm 才通过，等于 2 mm 也判为 FAIL。结果写入 `results/depth_report.json`。卷尺读数本身存在误差，结果用于现场检查。

## 04–07　分别标定头部相机到两臂基座的外参

示教器已设置当前 TCP，脚本直接读取 RTDE 的 TCP 位姿，无需在本地配置偏移。保持头部相机固定，01–03 共用。先将棋盘板固定到右臂 UR3e 末端，依次完成右臂 04–07。然后将棋盘板移到左臂 UR3 末端，完成左臂 04–07。每轮内保持棋盘板安装和 TCP 设置不变。两次安装位姿可以不同，无需预先测量。

| 步骤 | 右臂 UR3e | 左臂 UR3 |
|---|---|---|
| 04 采集 | `python 04_ur3e_capture_calibration.py` | `python 04_ur3_capture_calibration.py` |
| 05 求解 | `python 05_ur3e_solve_extrinsics.py` | `python 05_ur3_solve_extrinsics.py` |
| 06 独立采集 | `python 06_ur3e_capture_validation.py` | `python 06_ur3_capture_validation.py` |
| 07 验证 | `python 07_ur3e_validate_extrinsics.py` | `python 07_ur3_validate_extrinsics.py` |

04 和 06 从对应的 `../right_camera/config/config.json` 或 `../left_camera/config/config.json` 读取 robot_ip，只读 RTDE，无需连接腕部相机。手动改变姿态，覆盖至少两条不平行旋转轴。停稳且棋盘格完整可见后按空格采一组，按 q 暂停，再次运行可续采。每条臂分别在 04 采集 18 组标定样本，06 另选 12 个姿态采集验证样本。达到指定数量后自动结束，05 和 07 要求样本数恰好匹配。每组保存 color.png、depth.png、corners.png 和 sample.json。

- 原点不需要手动测量。检查同一臂 04 和 06 的 `corners.png`，坐标轴应始终从同一个物理内角点出发，沿棋盘板上的相同方向。若有翻转，移走对应样本并补采。换臂重新安装时，可采用另一套一致的原点和方向。
- `mean_px` 是将估算的棋盘格三维角点投回图像后，与检测角点之间的平均像素距离。仅记录，不自动筛除样本。

05 按 `T_B_TCP @ T_TCP_P = T_B_C @ T_C_P` 求解。每个型号的 `results/<型号>/extrinsics.json` 包含相机到该臂基座的 T_B_C 和棋盘板到该臂 TCP 的 T_TCP_P。05 还输出 18 组求解数据的拟合残差 `fit_errors`，验收使用 07 的独立样本。

07 比较相机和 TCP 推算的棋盘板位姿，将平均误差、最大误差、限值和 PASS/FAIL 写入 `results/<型号>/validation_report.json`。默认要求 12 组中的最大平移误差 ≤ 1 mm 且最大旋转误差 ≤ 0.5°。需要调整时可给 07 追加 `--max-mm` 和 `--max-deg`。已有报告不会覆盖，重跑前先归档。

## 08　计算双臂基座相对位姿

两轮标定期间头部相机和两臂基座必须保持固定。完成两臂的 05 和 07 后运行

```bash
python 08_base_transform.py
```

结果保存在 `results/base_transform.json`，平移单位为米。左臂 L 是 UR3，右臂 R 是 UR3e。将右臂基座中的齐次点转换到左臂基座时，使用 `p_L = T_L_R @ p_R`。其中 `T_L_R = T_L_C @ inv(T_R_C)`，反向使用 `T_R_L`。无需已知平台坐标系。

文件中的验证状态来自两臂各自的 07，缺失或不匹配时显示 NOT_VALIDATED。08 仍可计算矩阵。两臂各自的验证结果无法直接保证双臂基座相对误差也在同一限值内。重新计算前先归档旧的 `base_transform.json`。
