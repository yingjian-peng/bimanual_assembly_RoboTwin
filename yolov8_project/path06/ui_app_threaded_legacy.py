"""PyQt customer-facing UI for the path06 two-place food pickup flow.

The Qt GUI stays on the main thread. Camera inference and robot actions use
dedicated Python worker threads so the interface remains responsive while the
robot is moving. Start with ``--demo`` to inspect the UI without hardware.
"""

from __future__ import annotations

import argparse
import os
import queue
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _check_numpy_compatibility() -> None:
    if int(np.__version__.split(".", 1)[0]) >= 2:
        raise SystemExit(
            f"当前 NumPy 版本为 {np.__version__}，与本工程的 YOLO/Matplotlib 二进制依赖不兼容。\n"
            "请在 yolov8_env 中执行：\n"
            "python -m pip install --force-reinstall --no-cache-dir "
            "numpy==1.26.4 opencv-python-headless==4.11.0.86"
        )


_check_numpy_compatibility()

try:
    from PyQt5.QtCore import QLibraryInfo, QTimer, Qt, pyqtSignal
    from PyQt5.QtGui import QColor, QFont, QImage, QPixmap
    from PyQt5.QtWidgets import (
        QApplication,
        QCheckBox,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    try:
        from PySide6.QtCore import QLibraryInfo, QTimer, Qt, Signal as pyqtSignal
        from PySide6.QtGui import QColor, QFont, QImage, QPixmap
        from PySide6.QtWidgets import (
            QApplication,
            QCheckBox,
            QFrame,
            QGridLayout,
            QHBoxLayout,
            QLabel,
            QMainWindow,
            QPushButton,
            QSizePolicy,
            QVBoxLayout,
            QWidget,
        )
    except ImportError as exc:
        raise SystemExit(
            "PyQt is required for the customer UI. Install it with:\n"
            "python -m pip install PyQt5"
        ) from exc


def _configure_qt_plugin_path() -> None:
    """Prefer the Qt plugins shipped with PyQt/PySide over OpenCV's copy."""
    try:
        # PyQt5 exposes location(PluginsPath); PySide6 exposes path(PluginsPath).
        if hasattr(QLibraryInfo, "PluginsPath"):
            plugin_path = QLibraryInfo.location(QLibraryInfo.PluginsPath)
        else:
            plugin_path = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
        if plugin_path:
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plugin_path)
            os.environ["QT_PLUGIN_PATH"] = str(plugin_path)
    except Exception:
        # Qt can still resolve its normal installation path when this lookup is unavailable.
        pass


_configure_qt_plugin_path()

# Import OpenCV only after Qt's plugin path has been selected. Importing cv2
# first can register its bundled Qt plugin directory globally.
import cv2  # noqa: E402

# OpenCV may overwrite QT_QPA_PLATFORM_PLUGIN_PATH while it imports. Restore
# the PyQt/PySide path immediately before QApplication is constructed.
_configure_qt_plugin_path()


def _check_opencv_qt_conflict() -> None:
    """Fail clearly instead of allowing two independent Qt builds to segfault."""
    cv2_file = getattr(cv2, "__file__", None)
    if not cv2_file:
        raise SystemExit(
            "OpenCV 安装不完整，cv2 模块没有加载二进制扩展。请执行：\n"
            "python -m pip install --force-reinstall --no-cache-dir "
            "numpy==1.26.4 opencv-python-headless==4.11.0.86"
        )
    bundled_qt = Path(cv2_file).resolve().parent / "qt"
    if bundled_qt.is_dir():
        raise SystemExit(
            "当前 UI 进程检测到带 Qt 的 opencv-python，可能与 PyQt5 冲突。\n"
            "请在 yolov8_env 中执行：\n"
            "python -m pip uninstall -y opencv-python opencv-contrib-python\n"
            "python -m pip install --force-reinstall -r path06/requirements-ui.txt\n"
            "然后重新运行 path06/ui_app.py。\n"
            "path06/ui_app.py 使用 PyQt 显示界面，不需要 OpenCV 的窗口功能。"
        )


_check_opencv_qt_conflict()


ROOT = Path(__file__).resolve().parent
SCRIPTS_ROOT = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_ROOT))
import grasp_cycle as core  # noqa: E402


@dataclass(frozen=True)
class DishSpec:
    key: str
    label: str
    subtitle: str
    color: str


DISHES: Tuple[DishSpec, ...] = (
    DishSpec("hongshaorou", "红烧肉", "浓香软糯", "#e98b72"),
    DishSpec("xihongshi_chaojidan", "西红柿炒鸡蛋", "家常鲜香", "#f1b24a"),
    DishSpec("baochao_qingcai", "爆炒青菜", "清爽脆嫩", "#63b783"),
)


@dataclass
class UiSnapshot:
    state: str
    message: str
    components: Dict[str, str]
    view: Optional[np.ndarray]
    candidates: Tuple[object, ...]
    busy: bool


class RobotActionWorker(threading.Thread):
    """Execute one locked order while continuously refreshing the TCP pose."""

    def __init__(self, mover, gripper, home_pose, vision) -> None:
        super().__init__(name="ui-robot-worker", daemon=True)
        self.mover = mover
        self.gripper = gripper
        self.home_pose = np.asarray(home_pose, dtype=np.float64).copy()
        self.vision = vision
        self.stop_event = threading.Event()
        self.abort_event = threading.Event()
        self._commands: queue.Queue[List[object]] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._busy = False
        self._fatal = False
        self._message = "等待客户选择菜品。"
        self._completed_orders = 0
        self._last_error: Optional[BaseException] = None
        self._action_rtde = None

    def submit(self, detections: Sequence[object]) -> bool:
        order = list(detections)
        if not order or len(order) > 2:
            return False
        with self._lock:
            if self._busy or self._fatal:
                return False
            self.abort_event.clear()
            self._busy = True
            self._message = "订单已确认，机械臂正在获取食物。"
            try:
                self._commands.put_nowait(order)
            except queue.Full:
                self._busy = False
                return False
        return True

    def snapshot(self) -> Tuple[bool, bool, str, int, Optional[BaseException]]:
        with self._lock:
            return (
                self._busy,
                self._fatal,
                self._message,
                self._completed_orders,
                self._last_error,
            )

    def request_emergency_stop(self) -> None:
        self.abort_event.set()
        with self._lock:
            self._fatal = True
            self._message = "已触发急停，请检查机械臂和夹爪状态。"

    def run(self) -> None:
        print("[UI] Robot worker thread entered.", flush=True)
        while not self.stop_event.is_set():
            try:
                order = self._commands.get(timeout=0.05)
            except queue.Empty:
                continue

            try:
                # Create and use the native RTDE client inside this worker
                # thread. The startup connection is intentionally not shared
                # across Python threads.
                if self._action_rtde is None:
                    print("[UI] Connecting RTDE inside robot worker.", flush=True)
                    self._action_rtde = core.RtdeReceiveAdapter(core.ROBOT_IP)
                    self._action_rtde.connect()
                for place_index, detection in enumerate(order):
                    if self.abort_event.is_set():
                        raise RuntimeError("急停已请求，订单动作已中止")
                    core.run_pick_cycle(
                        detection,
                        self.home_pose,
                        self.mover,
                        self._action_rtde,
                        self.gripper,
                        core.PLACE_POINTS[place_index],
                        abort_event=self.abort_event,
                    )
                with self._lock:
                    self._completed_orders += 1
                    self._message = "取餐完成，请取走餐品；点击清除后开始下一单。"
            except BaseException as exc:
                with self._lock:
                    self._last_error = exc
                    self._fatal = self.abort_event.is_set()
                    self._message = f"订单未完成：{exc}"
            finally:
                with self._lock:
                    self._busy = False

    def stop(self) -> None:
        self.stop_event.set()
        if self._busy:
            self.request_emergency_stop()
            try:
                self.mover.stop_motion()
            except Exception:
                pass
        if self.is_alive():
            self.join(timeout=5.0)
        if self._action_rtde is not None:
            self._action_rtde.disconnect()


class BackendManager:
    """Own device setup and worker threads; the Qt window only polls snapshots."""

    def __init__(self, demo: bool = False) -> None:
        self.demo = demo
        self._lock = threading.RLock()
        self._emergency_requested = threading.Event()
        self._state = "starting"
        self._message = "正在连接设备，请稍候。"
        self._components = {"camera": "connecting", "arm": "connecting", "gripper": "connecting"}
        self._view: Optional[np.ndarray] = None
        self._demo_candidates: Tuple[object, ...] = ()
        self._vision = None
        self._rtde = None
        self._mover = None
        self._gripper = None
        self._robot: Optional[RobotActionWorker] = None
        self._robot_pending: Optional[Tuple[object, object, np.ndarray, object]] = None
        self._robot_start_lock = threading.Lock()
        self._model = None
        self._startup_thread: Optional[threading.Thread] = None
        self._last_seen_completed = 0
        self._order_complete = False

    def start(self) -> None:
        target = self._start_demo if self.demo else self._initialize_hardware
        self._startup_thread = threading.Thread(target=target, name="ui-startup", daemon=True)
        self._startup_thread.start()

    def _set_state(self, state: str, message: str) -> None:
        with self._lock:
            self._state = state
            self._message = message

    def _set_component(self, name: str, status: str) -> None:
        with self._lock:
            self._components[name] = status

    def _start_demo(self) -> None:
        time.sleep(0.5)
        with self._lock:
            self._components = {"camera": "ready", "arm": "ready", "gripper": "ready"}
            self._state = "ready"
            self._message = "演示模式已就绪，可以体验下单流程。"
            self._demo_candidates = tuple(
                type("DemoCandidate", (), {"name": dish.key, "confidence": 0.96 - index * 0.03})()
                for index, dish in enumerate(DISHES)
            )
            self._view = self._make_demo_view()

    def _initialize_hardware(self) -> None:
        try:
            print("[UI] Loading model and hand-eye calibration.", flush=True)
            if not core.DEFAULT_MODEL.exists():
                raise RuntimeError(f"模型文件不存在：{core.DEFAULT_MODEL}")
            if not core.DEFAULT_HANDEYE.exists():
                raise RuntimeError(f"手眼标定文件不存在：{core.DEFAULT_HANDEYE}")

            self._model = core.YOLO(str(core.DEFAULT_MODEL))
            handeye = core.load_handeye_matrix(core.DEFAULT_HANDEYE)
            print("[UI] Model and hand-eye calibration ready.", flush=True)

            self._rtde = core.RtdeReceiveAdapter(core.ROBOT_IP)
            self._rtde.connect()
            print("[UI] RTDE connected.", flush=True)
            self._set_component("arm", "ready")
            if self._emergency_requested.is_set():
                raise RuntimeError("启动过程中收到急停请求")
            startup_pose = self._rtde.get_tcp_pose()
            home_pose = startup_pose.copy()
            home_pose[:3] = np.asarray(core.HOME_XYZ, dtype=np.float64)
            core.move_and_wait(
                self._make_mover(),
                self._rtde,
                home_pose,
                "Move home",
                abort_event=self._emergency_requested,
            )
            print("[UI] Home pose ready.", flush=True)
            # The startup RTDE client will not be shared with the action
            # worker. Vision starts from this confirmed home pose.
            self._rtde.disconnect()

            self._gripper = core.DhGripper()
            self._gripper.connect()
            print("[UI] Gripper serial connected.", flush=True)
            self._gripper.initialize()
            print("[UI] Gripper initialized.", flush=True)
            self._set_component("gripper", "ready")
            if self._emergency_requested.is_set():
                raise RuntimeError("启动过程中收到急停请求")

            print("[UI] Creating vision worker.", flush=True)
            self._vision = core.VisionWorker(self._model, handeye)
            print("[UI] Starting vision worker / D435.", flush=True)
            self._vision.update_pose(home_pose)
            self._vision.start()
            if not self._vision.ready_event.wait(timeout=10.0):
                raise RuntimeError("D435 启动超时")
            print("[UI] Vision worker reported ready.", flush=True)
            if self._vision.error is not None:
                raise RuntimeError(f"D435 启动失败：{self._vision.error}")
            self._set_component("camera", "ready")

            print("[UI] Preparing robot worker.", flush=True)
            self._robot_pending = (
                self._mover,
                self._gripper,
                home_pose,
                self._vision,
            )
            if self._emergency_requested.is_set():
                raise RuntimeError("启动过程中收到急停请求")
            self._set_state("ready", "设备已就绪，请选择菜品。")
        except BaseException as exc:
            if self._emergency_requested.is_set():
                self._set_state("emergency", "已触发急停，设备未启动完成；请检查后重启程序。")
            else:
                self._set_state("error", f"设备启动失败：{exc}")
            self._cleanup_devices()

    def _make_mover(self):
        self._mover = core.UrscriptMover(
            core.ROBOT_IP,
            30002,
            core.MOVE_ACCELERATION,
            core.MOVE_VELOCITY,
        )
        return self._mover

    def _cleanup_devices(self) -> None:
        if self._vision is not None:
            self._vision.stop()
        if self._robot is not None:
            self._robot.stop()
        if self._gripper is not None:
            self._gripper.disconnect()
        if self._rtde is not None:
            self._rtde.disconnect()

    def start_robot_worker(self) -> None:
        """Start RTDE polling after the Qt event loop is already active."""
        with self._robot_start_lock:
            if self._robot is not None or self._robot_pending is None:
                return
            if self._emergency_requested.is_set():
                return
            print("[UI] Creating robot worker.", flush=True)
            self._robot = RobotActionWorker(*self._robot_pending)
            self._robot_pending = None
            print("[UI] Starting robot worker.", flush=True)
            self._robot.start()
            print("[UI] Robot worker started.", flush=True)

    def snapshot(self) -> UiSnapshot:
        with self._lock:
            state = self._state
            message = self._message
            components = dict(self._components)
            view = None if self._view is None else self._view.copy()

        candidates: Tuple[object, ...] = self._demo_candidates
        busy = False
        if self._vision is not None:
            vision_view, _selected, vision_candidates = self._vision.snapshot()
            if vision_view is not None:
                view = vision_view
            candidates = tuple(vision_candidates)
        if self._robot is not None:
            busy, fatal, robot_message, completed, error = self._robot.snapshot()
            if completed > self._last_seen_completed:
                self._last_seen_completed = completed
                with self._lock:
                    self._order_complete = True
                    self._state = "complete"
                    self._message = robot_message
                    state = self._state
                    message = self._message
            elif fatal:
                with self._lock:
                    self._state = "emergency"
                    self._message = robot_message
                    state = self._state
                    message = self._message
            elif busy:
                state = "busy"
                message = robot_message

        return UiSnapshot(state, message, components, view, candidates, busy)

    def submit_order(self, names: Sequence[str]) -> Tuple[bool, str]:
        names = list(names)
        if not names:
            return False, "请先选择至少一道菜品。"
        if len(names) > 2:
            return False, "一次最多选择两道菜品。"
        snap = self.snapshot()
        if snap.state != "ready":
            return False, "当前设备忙碌，请稍候。"

        candidates_by_name: Dict[str, object] = {}
        for candidate in snap.candidates:
            name = getattr(candidate, "name", "")
            old = candidates_by_name.get(name)
            if old is None or float(getattr(candidate, "confidence", 0.0)) > float(getattr(old, "confidence", 0.0)):
                candidates_by_name[name] = candidate
        detections = [candidates_by_name.get(name) for name in names]
        if any(item is None for item in detections):
            return False, "所选菜品当前没有被相机识别，请调整菜品位置后重试。"

        if self.demo:
            threading.Thread(target=self._complete_demo_order, daemon=True).start()
            with self._lock:
                self._state = "busy"
                self._message = "订单已确认，演示机械臂正在获取食物。"
            return True, self._message

        self.start_robot_worker()
        if self._robot is None or not self._robot.submit(detections):
            return False, "机械臂当前忙碌，请稍候。"
        with self._lock:
            self._state = "busy"
            self._order_complete = False
            self._message = "订单已确认，机械臂正在获取食物。"
        return True, self._message

    def _complete_demo_order(self) -> None:
        time.sleep(2.0)
        with self._lock:
            self._state = "complete"
            self._order_complete = True
            self._message = "取餐完成，请取走餐品；点击清除后开始下一单。"

    def clear_order(self) -> None:
        with self._lock:
            self._order_complete = False
            self._state = "ready"
            self._message = "已清除上一单，请选择菜品。"

    def emergency_stop(self) -> None:
        self._emergency_requested.set()
        if self._robot is not None:
            self._robot.request_emergency_stop()
        if self._mover is not None:
            try:
                self._mover.stop_motion()
            except Exception as exc:
                with self._lock:
                    self._message = f"急停指令已发送，但设备反馈异常：{exc}"
        with self._lock:
            self._state = "emergency"
            self._message = "已触发急停，请检查设备；确认安全后重启程序。"

    def _make_demo_view(self) -> np.ndarray:
        view = np.full((480, 640, 3), 245, dtype=np.uint8)
        cv2.rectangle(view, (18, 18), (622, 462), (220, 235, 248), 2)
        cv2.putText(view, "DEMO CAMERA PREVIEW", (45, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (70, 125, 190), 2, cv2.LINE_AA)
        cv2.putText(view, "Three dishes are available", (142, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (90, 110, 130), 1, cv2.LINE_AA)
        return view

    def shutdown(self) -> None:
        if self._robot is not None:
            self._robot.stop()
        if self._vision is not None:
            self._vision.stop()
            if self._vision.is_alive():
                self._vision.join(timeout=2.0)
        if self._gripper is not None:
            self._gripper.disconnect()
        if self._rtde is not None:
            self._rtde.disconnect()


class StatusPill(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("statusPill")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 7, 12, 7)
        layout.setSpacing(7)
        self.dot = QLabel("●")
        self.dot.setObjectName("statusDot")
        self.title = QLabel(title)
        self.value = QLabel("连接中")
        self.value.setObjectName("statusValue")
        layout.addWidget(self.dot)
        layout.addWidget(self.title)
        layout.addWidget(self.value)

    def set_status(self, status: str) -> None:
        labels = {"ready": "正常", "connecting": "连接中", "error": "异常", "stopped": "已停止"}
        colors = {"ready": "#27ae75", "connecting": "#e5a329", "error": "#e05a5a", "stopped": "#9aa8b8"}
        self.value.setText(labels.get(status, status))
        self.dot.setStyleSheet(f"color: {colors.get(status, '#e5a329')};")


class DishCard(QFrame):
    toggled = pyqtSignal(str, bool)

    def __init__(self, spec: DishSpec) -> None:
        super().__init__()
        self.spec = spec
        self.setObjectName("dishCard")
        self.setMinimumHeight(82)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 11, 14, 11)
        layout.setSpacing(12)
        accent = QLabel()
        accent.setFixedWidth(6)
        accent.setStyleSheet(f"background: {spec.color}; border-radius: 3px;")
        layout.addWidget(accent)
        info = QVBoxLayout()
        info.setSpacing(2)
        name = QLabel(spec.label)
        name.setObjectName("dishName")
        subtitle = QLabel(spec.subtitle)
        subtitle.setObjectName("dishSubtitle")
        info.addWidget(name)
        info.addWidget(subtitle)
        layout.addLayout(info, 1)
        self.availability = QLabel("识别中")
        self.availability.setObjectName("availability")
        layout.addWidget(self.availability)
        self.checkbox = QCheckBox("选择")
        self.checkbox.setObjectName("dishCheck")
        self.checkbox.toggled.connect(lambda checked: self.toggled.emit(self.spec.key, checked))
        layout.addWidget(self.checkbox)

    def set_available(self, available: bool, confidence: Optional[float]) -> None:
        self.checkbox.setEnabled(available)
        if available and confidence is not None:
            self.availability.setText(f"已识别  {confidence:.0%}")
            self.availability.setStyleSheet("color: #258b68;")
        else:
            self.availability.setText("未识别")
            self.availability.setStyleSheet("color: #9aa8b8;")

    def set_selected(self, selected: bool) -> None:
        self.checkbox.blockSignals(True)
        self.checkbox.setChecked(selected)
        self.checkbox.blockSignals(False)


class MainWindow(QMainWindow):
    def __init__(self, backend: BackendManager) -> None:
        super().__init__()
        self.backend = backend
        self.cards: Dict[str, DishCard] = {}
        self.selected: List[str] = []
        self.order_locked = False
        self._refresh_count = 0
        self.setWindowTitle("智能取餐台")
        self.setMinimumSize(1120, 720)
        self.resize(1280, 820)
        self._build_ui()
        self._apply_styles()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(120)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(28, 22, 28, 20)
        outer.setSpacing(18)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("智能取餐台")
        title.setObjectName("appTitle")
        subtitle = QLabel("选择喜欢的菜品，确认后请耐心等待")
        subtitle.setObjectName("appSubtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)
        self.status_pills = {
            "camera": StatusPill("相机"),
            "arm": StatusPill("机械臂"),
            "gripper": StatusPill("夹爪"),
        }
        for pill in self.status_pills.values():
            header.addWidget(pill)
        outer.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(12)
        preview_title = QLabel("实时画面")
        preview_title.setObjectName("sectionTitle")
        left.addWidget(preview_title)
        self.preview = QLabel("正在等待相机画面")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(620, 420)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left.addWidget(self.preview, 1)
        self.status_banner = QLabel("正在连接设备，请稍候。")
        self.status_banner.setObjectName("statusBanner")
        self.status_banner.setWordWrap(True)
        left.addWidget(self.status_banner)
        content.addLayout(left, 13)

        right = QVBoxLayout()
        right.setSpacing(12)
        dish_title = QLabel("选择菜品")
        dish_title.setObjectName("sectionTitle")
        right.addWidget(dish_title)
        hint = QLabel("最多选择两道菜品")
        hint.setObjectName("sectionHint")
        right.addWidget(hint)
        for spec in DISHES:
            card = DishCard(spec)
            card.toggled.connect(self.on_dish_toggled)
            self.cards[spec.key] = card
            right.addWidget(card)
        right.addStretch(1)

        order_panel = QFrame()
        order_panel.setObjectName("orderPanel")
        order_layout = QVBoxLayout(order_panel)
        order_layout.setContentsMargins(16, 15, 16, 15)
        order_layout.setSpacing(9)
        order_label = QLabel("本次订单")
        order_label.setObjectName("panelTitle")
        self.order_summary = QLabel("尚未选择菜品")
        self.order_summary.setObjectName("orderSummary")
        self.selection_count = QLabel("已选 0 / 2")
        self.selection_count.setObjectName("selectionCount")
        order_layout.addWidget(order_label)
        order_layout.addWidget(self.order_summary)
        order_layout.addWidget(self.selection_count)
        buttons = QHBoxLayout()
        self.clear_button = QPushButton("清除本次订单")
        self.clear_button.setObjectName("secondaryButton")
        self.clear_button.clicked.connect(self.clear_order)
        self.complete_button = QPushButton("确认取餐")
        self.complete_button.setObjectName("primaryButton")
        self.complete_button.clicked.connect(self.complete_order)
        buttons.addWidget(self.clear_button)
        buttons.addWidget(self.complete_button)
        order_layout.addLayout(buttons)
        right.addWidget(order_panel)
        content.addLayout(right, 9)
        outer.addLayout(content, 1)

        footer = QHBoxLayout()
        footer_hint = QLabel("确认订单后，界面会锁定，机械臂完成后请取走餐品")
        footer_hint.setObjectName("footerHint")
        footer.addWidget(footer_hint, 1)
        self.emergency_button = QPushButton("紧急停止")
        self.emergency_button.setObjectName("emergencyButton")
        self.emergency_button.clicked.connect(self.emergency_stop)
        footer.addWidget(self.emergency_button)
        outer.addLayout(footer)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #f7faff; color: #20334d; font-family: 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif; }
            #appTitle { color: #173f74; font-size: 30px; font-weight: 700; }
            #appSubtitle { color: #71849d; font-size: 14px; margin-top: 2px; }
            #sectionTitle { color: #173f74; font-size: 19px; font-weight: 650; }
            #sectionHint, #footerHint { color: #8293a9; font-size: 13px; }
            #statusPill { background: white; border: 1px solid #e1eaf4; border-radius: 17px; }
            #statusPill QLabel { font-size: 13px; }
            #statusValue { color: #71849d; }
            #preview { background: #eef5fb; border: 1px solid #dbe7f3; border-radius: 12px; color: #8293a9; font-size: 16px; }
            #statusBanner { background: #eaf3ff; border: 1px solid #cfe3fb; border-radius: 9px; color: #315e91; padding: 10px 14px; font-size: 14px; }
            #dishCard { background: white; border: 1px solid #dce7f2; border-radius: 10px; }
            #dishCard:hover { border: 1px solid #8eb8e7; }
            #dishName { color: #24466e; font-size: 17px; font-weight: 650; }
            #dishSubtitle { color: #91a0b2; font-size: 12px; }
            #availability { color: #9aa8b8; font-size: 12px; }
            #dishCheck { color: #315e91; font-size: 13px; spacing: 5px; }
            #dishCheck::indicator { width: 18px; height: 18px; border-radius: 5px; border: 1px solid #b9cbe0; background: white; }
            #dishCheck::indicator:checked { background: #2778c7; border: 1px solid #2778c7; }
            #orderPanel { background: white; border: 1px solid #dce7f2; border-radius: 10px; }
            #panelTitle { color: #24466e; font-size: 15px; font-weight: 650; }
            #orderSummary { color: #315e91; font-size: 15px; min-height: 22px; }
            #selectionCount { color: #91a0b2; font-size: 12px; }
            QPushButton { min-height: 42px; border-radius: 8px; padding: 0 16px; font-size: 14px; font-weight: 600; }
            #primaryButton { background: #2778c7; color: white; border: 1px solid #2778c7; }
            #primaryButton:hover { background: #1d67af; }
            #primaryButton:disabled { background: #b8cce2; border: 1px solid #b8cce2; color: white; }
            #secondaryButton { background: #f3f7fc; color: #557493; border: 1px solid #d7e4f1; }
            #secondaryButton:hover { background: #e9f2fb; }
            #secondaryButton:disabled { color: #aebdca; background: #f7f9fb; }
            #emergencyButton { background: #fff5f4; color: #c5504a; border: 1px solid #e9aaa6; min-width: 112px; }
            #emergencyButton:hover { background: #ffe8e6; }
            """
        )

    def on_dish_toggled(self, key: str, checked: bool) -> None:
        if self.order_locked:
            self.cards[key].set_selected(False)
            return
        if checked:
            if key not in self.selected:
                if len(self.selected) >= 2:
                    self.cards[key].set_selected(False)
                    self.status_banner.setText("一次最多选择两道菜品。")
                    return
                self.selected.append(key)
        else:
            if key in self.selected:
                self.selected.remove(key)
        self._update_order_summary()

    def _update_order_summary(self) -> None:
        labels = {dish.key: dish.label for dish in DISHES}
        self.selection_count.setText(f"已选 {len(self.selected)} / 2")
        self.order_summary.setText("、".join(labels[key] for key in self.selected) or "尚未选择菜品")

    def complete_order(self) -> None:
        if self.order_locked:
            return
        accepted, message = self.backend.submit_order(self.selected)
        self.status_banner.setText(message)
        if accepted:
            self.order_locked = True
            self._set_selection_enabled(False)

    def clear_order(self) -> None:
        if self.backend.snapshot().busy:
            return
        self.backend.clear_order()
        self.order_locked = False
        self.selected.clear()
        for card in self.cards.values():
            card.set_selected(False)
        self._update_order_summary()
        self.status_banner.setText("已清除上一单，请选择菜品。")

    def emergency_stop(self) -> None:
        self.backend.emergency_stop()
        self.order_locked = True
        self._set_selection_enabled(False)

    def _set_selection_enabled(self, enabled: bool) -> None:
        for card in self.cards.values():
            card.checkbox.setEnabled(enabled)
        self.complete_button.setEnabled(enabled)

    def refresh(self) -> None:
        self._refresh_count += 1
        if self._refresh_count == 1:
            print("[UI] First Qt refresh.", flush=True)
        snap = self.backend.snapshot()
        for name, pill in self.status_pills.items():
            pill.set_status(snap.components.get(name, "connecting"))
        self.status_banner.setText(snap.message)
        if snap.view is not None:
            self._set_preview(snap.view)

        confidence: Dict[str, float] = {}
        for candidate in snap.candidates:
            key = getattr(candidate, "name", "")
            value = float(getattr(candidate, "confidence", 0.0))
            confidence[key] = max(confidence.get(key, 0.0), value)
        for key, card in self.cards.items():
            if not self.order_locked:
                card.set_available(key in confidence, confidence.get(key))

        if snap.state == "complete":
            self.order_locked = True
            self._set_selection_enabled(False)
            self.clear_button.setEnabled(True)
        elif snap.state in {"busy", "emergency", "error"}:
            self._set_selection_enabled(False)
            self.clear_button.setEnabled(False)
        elif snap.state == "ready" and not self.order_locked:
            self._set_selection_enabled(True)
            self.clear_button.setEnabled(False)
        self.emergency_button.setEnabled(snap.state in {"starting", "ready", "busy"})

    def _set_preview(self, image: np.ndarray) -> None:
        # Avoid calling OpenCV from the Qt GUI thread. The vision worker owns
        # OpenCV drawing; the UI only reverses BGR channels with NumPy.
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        height, width, channels = rgb.shape
        qimage = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage)
        self.preview.setPixmap(pixmap.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.backend.shutdown()
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description="path06 PyQt customer UI")
    parser.add_argument("--demo", action="store_true", help="show the UI without connecting hardware")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    backend = BackendManager(demo=args.demo)
    backend.start()
    window = MainWindow(backend)
    window.show()
    exec_method = getattr(app, "exec", None) or app.exec_
    return int(exec_method())


if __name__ == "__main__":
    sys.exit(main())
