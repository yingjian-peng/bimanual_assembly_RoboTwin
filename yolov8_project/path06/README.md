# path06：双固定放置点抓取验证

`path06` 基于已经在实体机械臂上验证成功的 `path05`，当前只增加两个固定放置点，用于先验证放置坐标和轮换动作。视觉检测、深度取点、手眼变换、UR RTDE、DH 夹爪控制和安全等待逻辑均沿用 `path05`。

## 固定坐标

坐标是机器人 `base` 坐标系下的 TCP XY 坐标，Z 仍由脚本中的安全下降参数控制：

| 放置点 | X (m) | Y (m) |
|---|---:|---:|
| 1 | -0.350 | -0.310 |
| 2 | -0.490 | -0.310 |

每次成功完成一个抓取周期后按 `1 -> 2 -> 1` 循环。动作失败时不会推进下一个放置点，便于在同一点重试。

## 当前验证操作

从工程根目录启动：

```bash
cd /home/peng/yolov8_project
python path06/scripts/grasp_cycle.py
```

相机画面中按 `m` 执行一次当前最高置信度目标的抓取和放置；第一次放置到点 1，动作完成后再次按 `m` 放置到点 2。按 `q` 退出。机械臂动作执行期间重复按 `m` 会被忽略，避免重复入队。

建议本轮只放置两个已能被模型识别的菜品，确认终端和画面中依次出现放置点 1、放置点 2 的坐标提示，并在低速、安全可急停的条件下观察实际落点。

## 注意事项

- 首次验证前确认机械臂当前姿态、`HOME_XYZ`、抓取高度和两个 XY 坐标均已人工复核。
- 两个点必须位于机械臂可达范围，并确保夹爪、餐盘和周边人员不会进入 TCP 运动路径。
- `grasp_cycle.py` 仍保留键盘 `m/q` 作为底层验证入口；客户使用的 PyQt 点菜界面见下节。

## PyQt 点菜界面

固定放置点验证通过后，客户界面入口为 `ui_app.py`。UI 进程只负责 PyQt 显示和按钮交互；相机检测、YOLO、机械臂、RTDE 和夹爪全部在独立的 `hardware_worker.py` 进程中运行，通过进程队列传递状态、画面和订单。一次订单最多选择两道菜，确认后依次放到固定位置 1、位置 2；动作期间界面会锁定，完成后必须点击“清除本次订单”才能开始下一单。

硬件进程启动阶段使用 RTDE 将机械臂移动到 Home 后立即释放启动连接；真正下单时才在硬件进程的动作线程内重新建立 RTDE 连接。Qt UI 进程不导入 `grasp_cycle.py`，避免 Qt、RealSense、RTDE、串口和 OpenCV 原生库在同一进程中互相冲突。旧的线程版 UI 保存在 `ui_app_threaded_legacy.py`，不作为正式入口运行。

先安装界面依赖。UI 进程必须使用无 Qt 的 headless OpenCV，避免 `opencv-python` 自带 Qt 与 PyQt5 冲突：

```bash
python -m pip uninstall -y opencv-python opencv-contrib-python
python -m pip install --force-reinstall -r path06/requirements-ui.txt
```

也可以直接运行工程内的修复脚本：

```bash
bash path06/repair_ui_env.sh
```

依赖文件固定 `numpy==1.26.4` 和 `opencv-python-headless==4.11.0.86`。不要安装 OpenCV 4.12+，它会要求 NumPy 2，而当前 YOLO/Matplotlib 环境仍依赖 NumPy 1.x 二进制接口。

`grasp_cycle.py` 的键盘窗口验证如果仍需要 `cv2.imshow`，请在另一个环境中保留普通 `opencv-python`；`ui_app.py` 本身使用 PyQt 显示窗口，不需要 OpenCV 的 GUI 插件。

先查看界面和交互流程、无需连接设备时，可以运行演示模式：

```bash
python path06/ui_app.py --demo
```

程序会优先使用 PyQt 自带的 Qt 插件目录，避免 `cv2/qt/plugins` 与 PyQt 的 `xcb` 插件冲突。若在无桌面的远程终端中只做启动检查，可以使用：

```bash
QT_QPA_PLATFORM=offscreen python path06/ui_app.py --demo
```

确认界面后连接真实设备运行：

```bash
python path06/ui_app.py
```

界面中的“紧急停止”会向 UR 发送受控停止指令，并中止当前订单等待；实体测试仍必须保持机器人急停可用。当前 UI 版本只允许选择视觉当前识别到的菜品，三个菜品名称对应 `path01_vision/classes.txt` 中的类别。
