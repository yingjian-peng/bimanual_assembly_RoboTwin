"""Hardware-side process for the path06 customer UI.

This module intentionally contains no Qt imports. RealSense, Ultralytics,
RTDE, serial and OpenCV objects live in this process only; the customer UI
communicates with it through multiprocessing queues.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np


def _send(output_queue, message: dict) -> None:
    try:
        output_queue.put_nowait(message)
    except queue.Full:
        # Frames are disposable; retain state/error messages by dropping the
        # oldest queued item when the UI is temporarily busy.
        if message.get("type") == "frame":
            return
        try:
            output_queue.get_nowait()
            output_queue.put_nowait(message)
        except (queue.Empty, queue.Full):
            pass


def _latest_detections(vision) -> Dict[str, object]:
    _view, _selected, candidates = vision.snapshot()
    result: Dict[str, object] = {}
    for candidate in candidates:
        old = result.get(candidate.name)
        if old is None or candidate.confidence > old.confidence:
            result[candidate.name] = candidate
    return result


def run_hardware_process(command_queue, output_queue, shutdown_event, emergency_event) -> None:
    """Own all hardware and native vision libraries until process exit."""
    scripts_root = Path(__file__).resolve().parent / "scripts"
    sys.path.insert(0, str(scripts_root))
    import cv2
    import grasp_cycle as core

    root = core.ROOT
    model = None
    startup_rtde = None
    action_rtde = None
    mover = None
    gripper = None
    vision = None
    action_thread: Optional[threading.Thread] = None
    action_abort = threading.Event()
    state_lock = threading.Lock()
    busy = False
    fatal = False

    def set_state(state: str, message: str) -> None:
        _send(output_queue, {"type": "state", "state": state, "message": message})

    def run_order(order_names: Sequence[str]) -> None:
        nonlocal action_rtde, busy, fatal
        try:
            detections_by_name = _latest_detections(vision)
            detections = [detections_by_name.get(name) for name in order_names]
            if any(item is None for item in detections):
                raise RuntimeError("所选菜品当前没有被相机识别")

            action_rtde = core.RtdeReceiveAdapter(core.ROBOT_IP)
            action_rtde.connect()
            _send(output_queue, {"type": "state", "state": "busy", "message": "订单已确认，机械臂正在获取食物。"})
            for place_index, detection in enumerate(detections):
                if action_abort.is_set() or emergency_event.is_set():
                    raise RuntimeError("急停已请求，订单动作已中止")
                core.run_pick_cycle(
                    detection,
                    home_pose,
                    mover,
                    action_rtde,
                    gripper,
                    core.PLACE_POINTS[place_index],
                    abort_event=action_abort,
                )
            _send(output_queue, {"type": "state", "state": "complete", "message": "取餐完成，请取走餐品；点击清除后开始下一单。"})
        except BaseException as exc:
            fatal = action_abort.is_set() or emergency_event.is_set()
            _send(output_queue, {"type": "state", "state": "emergency" if fatal else "error", "message": f"订单未完成：{exc}"})
        finally:
            if action_rtde is not None:
                action_rtde.disconnect()
                action_rtde = None
            with state_lock:
                busy = False

    try:
        _send(output_queue, {"type": "state", "state": "starting", "message": "正在连接设备，请稍候。"})
        if not core.DEFAULT_MODEL.exists():
            raise RuntimeError(f"模型文件不存在：{core.DEFAULT_MODEL}")
        if not core.DEFAULT_HANDEYE.exists():
            raise RuntimeError(f"手眼标定文件不存在：{core.DEFAULT_HANDEYE}")

        model = core.YOLO(str(core.DEFAULT_MODEL))
        handeye = core.load_handeye_matrix(core.DEFAULT_HANDEYE)
        startup_rtde = core.RtdeReceiveAdapter(core.ROBOT_IP)
        startup_rtde.connect()
        startup_pose = startup_rtde.get_tcp_pose()
        home_pose = startup_pose.copy()
        home_pose[:3] = np.asarray(core.HOME_XYZ, dtype=np.float64)
        mover = core.UrscriptMover(core.ROBOT_IP, 30002, core.MOVE_ACCELERATION, core.MOVE_VELOCITY)
        core.move_and_wait(mover, startup_rtde, home_pose, "Move home")
        startup_rtde.disconnect()
        startup_rtde = None

        gripper = core.DhGripper()
        gripper.connect()
        gripper.initialize()

        vision = core.VisionWorker(model, handeye)
        vision.update_pose(home_pose)
        vision.start()
        if not vision.ready_event.wait(timeout=10.0):
            raise RuntimeError("D435 启动超时")
        if vision.error is not None:
            raise RuntimeError(f"D435 启动失败：{vision.error}")
        set_state("ready", "设备已就绪，请选择菜品。")

        last_frame = 0.0
        while not shutdown_event.is_set():
            if emergency_event.is_set() and not fatal:
                action_abort.set()
                try:
                    mover.stop_motion()
                except Exception:
                    pass
                set_state("emergency", "已触发急停，请检查设备；确认安全后重启程序。")
                fatal = True

            if vision.error is not None:
                raise RuntimeError(f"视觉线程失败：{vision.error}")

            now = time.monotonic()
            if now - last_frame >= 0.15:
                view, _selected, candidates = vision.snapshot()
                if view is not None:
                    ok, encoded = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if ok:
                        _send(
                            output_queue,
                            {
                                "type": "frame",
                                "jpeg": encoded.tobytes(),
                                "dishes": [
                                    {"name": item.name, "confidence": float(item.confidence)}
                                    for item in candidates
                                ],
                            },
                        )
                last_frame = now

            try:
                command = command_queue.get(timeout=0.03)
            except queue.Empty:
                continue

            command_type = command.get("type")
            if command_type == "order":
                names = list(command.get("names", []))
                with state_lock:
                    can_start = not busy and not fatal
                    if can_start:
                        busy = True
                if not can_start or not names or len(names) > 2:
                    _send(output_queue, {"type": "state", "state": "error", "message": "当前设备忙碌或订单无效。"})
                    with state_lock:
                        busy = False
                    continue
                action_abort.clear()
                action_thread = threading.Thread(target=run_order, args=(names,), name="hardware-order", daemon=True)
                action_thread.start()
            elif command_type == "clear":
                if not busy and not fatal:
                    set_state("ready", "已清除上一单，请选择菜品。")
            elif command_type == "emergency":
                emergency_event.set()

    except BaseException as exc:
        _send(output_queue, {"type": "state", "state": "error", "message": f"设备进程失败：{exc}"})
    finally:
        shutdown_event.set()
        action_abort.set()
        if action_thread is not None and action_thread.is_alive():
            action_thread.join(timeout=5.0)
        if vision is not None:
            vision.stop()
            if vision.is_alive():
                vision.join(timeout=3.0)
        if gripper is not None:
            gripper.disconnect()
        if action_rtde is not None:
            action_rtde.disconnect()
        if startup_rtde is not None:
            startup_rtde.disconnect()
