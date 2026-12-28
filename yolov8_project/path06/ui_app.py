"""Process-isolated PyQt customer UI for path06.

The GUI process never imports the robot/camera stack. Those native libraries
run in ``hardware_worker.py`` and communicate through multiprocessing queues,
which prevents Qt, RealSense, RTDE and OpenCV from sharing one process.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from PyQt5.QtCore import QTimer, Qt, pyqtSignal
    from PyQt5.QtGui import QImage, QPixmap
    from PyQt5.QtWidgets import (
        QApplication,
        QCheckBox,
        QFrame,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise SystemExit("PyQt5 is required: python -m pip install PyQt5") from exc


ROOT = Path(__file__).resolve().parent
DISHES = (
    ("hongshaorou", "红烧肉", "浓香软糯", "#e98b72"),
    ("xihongshi_chaojidan", "西红柿炒鸡蛋", "家常鲜香", "#f1b24a"),
    ("baochao_qingcai", "爆炒青菜", "清爽脆嫩", "#63b783"),
)


class HardwareController:
    def __init__(self, demo: bool) -> None:
        self.demo = demo
        self.state = "starting"
        self.message = "正在连接设备，请稍候。"
        self.components = {"camera": "connecting", "arm": "connecting", "gripper": "connecting"}
        self.candidates: Dict[str, float] = {}
        self.pixmap: Optional[QPixmap] = None
        self.process = None
        self.commands = None
        self.events = None
        self._demo_started = 0.0

    def start(self) -> None:
        if self.demo:
            self.state = "ready"
            self.message = "演示模式已就绪，请选择菜品。"
            self.components = {key: "ready" for key in self.components}
            self.candidates = {key: 0.96 - index * 0.03 for index, (key, *_rest) in enumerate(DISHES)}
            return
        context = mp.get_context("spawn")
        self.commands = context.Queue(maxsize=4)
        output = context.Queue(maxsize=8)
        shutdown = context.Event()
        emergency = context.Event()
        self.events = (shutdown, emergency)
        sys.path.insert(0, str(ROOT))
        from hardware_worker import run_hardware_process

        self.process = context.Process(
            target=run_hardware_process,
            args=(self.commands, output, shutdown, emergency),
            name="path06-hardware",
            daemon=True,
        )
        self._output = output
        self.process.start()

    def poll(self) -> None:
        if self.demo:
            if self.state == "busy" and time.monotonic() - self._demo_started >= 2.0:
                self.state = "complete"
                self.message = "取餐完成，请取走餐品；点击清除后开始下一单。"
            return
        while True:
            try:
                item = self._output.get_nowait()
            except Exception:
                break
            if item.get("type") == "state":
                self.state = item.get("state", "error")
                self.message = item.get("message", "")
                if self.state in {"ready", "busy", "complete"}:
                    self.components = {key: "ready" for key in self.components}
                elif self.state in {"error", "emergency"}:
                    self.components = {key: "error" for key in self.components}
            elif item.get("type") == "frame":
                self.pixmap = QPixmap()
                self.pixmap.loadFromData(item.get("jpeg", b""), "JPG")
                self.candidates = {}
                for dish in item.get("dishes", []):
                    name = dish.get("name", "")
                    confidence = float(dish.get("confidence", 0.0))
                    self.candidates[name] = max(self.candidates.get(name, 0.0), confidence)
        if self.process is not None and not self.process.is_alive() and self.state not in {"complete", "emergency"}:
            self.state = "error"
            self.message = "硬件进程已退出，请检查终端日志和设备连接。"

    def submit(self, names: List[str]) -> Tuple[bool, str]:
        if not names:
            return False, "请先选择至少一道菜品。"
        if len(names) > 2:
            return False, "一次最多选择两道菜品。"
        if self.state != "ready":
            return False, "当前设备忙碌，请稍候。"
        if any(name not in self.candidates for name in names):
            return False, "所选菜品当前没有被相机识别，请调整菜品位置后重试。"
        if self.demo:
            self.state = "busy"
            self.message = "订单已确认，演示机械臂正在获取食物。"
            self._demo_started = time.monotonic()
            return True, self.message
        try:
            self.commands.put_nowait({"type": "order", "names": names})
        except Exception:
            return False, "硬件进程当前忙碌，请稍候。"
        self.state = "busy"
        self.message = "订单已确认，机械臂正在获取食物。"
        return True, self.message

    def clear(self) -> None:
        if self.state == "busy":
            return
        if self.demo:
            self.state = "ready"
            self.message = "已清除上一单，请选择菜品。"
            return
        try:
            self.commands.put_nowait({"type": "clear"})
        except Exception:
            pass
        self.state = "ready"
        self.message = "已清除上一单，请选择菜品。"

    def emergency_stop(self) -> None:
        if self.events is not None:
            self.events[1].set()
        self.state = "emergency"
        self.message = "已触发急停，请检查设备；确认安全后重启程序。"

    def shutdown(self) -> None:
        if self.events is not None:
            self.events[0].set()
        if self.process is not None:
            self.process.join(timeout=6.0)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2.0)


class StatusPill(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("statusPill")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 7, 12, 7)
        self.dot = QLabel("●")
        self.title = QLabel(title)
        self.value = QLabel("连接中")
        self.value.setObjectName("statusValue")
        layout.addWidget(self.dot)
        layout.addWidget(self.title)
        layout.addWidget(self.value)

    def set_status(self, status: str) -> None:
        text = {"ready": "正常", "connecting": "连接中", "error": "异常"}.get(status, status)
        color = {"ready": "#27ae75", "connecting": "#e5a329", "error": "#e05a5a"}.get(status, "#9aa8b8")
        self.value.setText(text)
        self.dot.setStyleSheet(f"color: {color};")


class DishCard(QFrame):
    toggled = pyqtSignal(str, bool)

    def __init__(self, key: str, label: str, subtitle: str, color: str) -> None:
        super().__init__()
        self.key = key
        self.setObjectName("dishCard")
        self.setMinimumHeight(82)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 11, 14, 11)
        accent = QLabel()
        accent.setFixedWidth(6)
        accent.setStyleSheet(f"background: {color}; border-radius: 3px;")
        layout.addWidget(accent)
        info = QVBoxLayout()
        name = QLabel(label)
        name.setObjectName("dishName")
        sub = QLabel(subtitle)
        sub.setObjectName("dishSubtitle")
        info.addWidget(name)
        info.addWidget(sub)
        layout.addLayout(info, 1)
        self.availability = QLabel("识别中")
        self.availability.setObjectName("availability")
        layout.addWidget(self.availability)
        self.checkbox = QCheckBox("选择")
        self.checkbox.setObjectName("dishCheck")
        self.checkbox.toggled.connect(lambda value: self.toggled.emit(self.key, value))
        layout.addWidget(self.checkbox)

    def set_available(self, available: bool, confidence: Optional[float]) -> None:
        self.checkbox.setEnabled(available)
        self.availability.setText(f"已识别  {confidence:.0%}" if available and confidence is not None else "未识别")

    def set_selected(self, value: bool) -> None:
        self.checkbox.blockSignals(True)
        self.checkbox.setChecked(value)
        self.checkbox.blockSignals(False)


class BusyOverlay(QFrame):
    """Block customer input while the hardware process is executing an order."""

    emergency_clicked = pyqtSignal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("busyOverlay")
        self.setAttribute(Qt.WA_StyledBackground, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignCenter)
        panel = QFrame()
        panel.setObjectName("busyPanel")
        panel.setMinimumWidth(430)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(38, 32, 38, 32)
        panel_layout.setSpacing(12)
        panel_layout.setAlignment(Qt.AlignCenter)

        self.title = QLabel("请稍候")
        self.title.setObjectName("busyTitle")
        self.title.setAlignment(Qt.AlignCenter)
        panel_layout.addWidget(self.title)

        self.message = QLabel("机械臂正在获取食物")
        self.message.setObjectName("busyMessage")
        self.message.setAlignment(Qt.AlignCenter)
        panel_layout.addWidget(self.message)

        self.hint = QLabel("客户操作暂时不可用")
        self.hint.setObjectName("busyHint")
        self.hint.setAlignment(Qt.AlignCenter)
        panel_layout.addWidget(self.hint)

        self.stop_button = QPushButton("紧急停止")
        self.stop_button.setObjectName("overlayEmergencyButton")
        self.stop_button.setCursor(Qt.PointingHandCursor)
        self.stop_button.clicked.connect(self.emergency_clicked)
        panel_layout.addSpacing(10)
        panel_layout.addWidget(self.stop_button)
        layout.addWidget(panel, 0, Qt.AlignCenter)

    def set_busy(self) -> None:
        self.title.setText("请稍候")
        self.message.setText("机械臂正在获取食物")
        self.hint.setText("客户操作暂时不可用")
        self.stop_button.setEnabled(True)

    def set_emergency(self) -> None:
        self.title.setText("已停止")
        self.message.setText("机械臂已急停，请检查设备")
        self.hint.setText("确认安全后请重启程序")
        self.stop_button.setEnabled(False)


class MainWindow(QMainWindow):
    def __init__(self, backend: HardwareController) -> None:
        super().__init__()
        self.backend = backend
        self.cards: Dict[str, DishCard] = {}
        self.selected: List[str] = []
        self.locked = False
        self.setWindowTitle("智能取餐台")
        self.setMinimumSize(1120, 720)
        self.resize(1280, 820)
        self.build_ui()
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background:#f7faff; color:#20334d; font-family:'Noto Sans CJK SC','Microsoft YaHei',sans-serif; }
            #appTitle { color:#173f74; font-size:30px; font-weight:700; }
            #appSubtitle,#sectionHint,#footerHint { color:#8293a9; font-size:13px; }
            #sectionTitle { color:#173f74; font-size:19px; font-weight:650; }
            #statusPill,#dishCard,#orderPanel { background:white; border:1px solid #dce7f2; border-radius:10px; }
            #statusPill { border-radius:17px; }
            #preview { background:#eef5fb; border:1px solid #dbe7f3; border-radius:12px; color:#8293a9; font-size:16px; }
            #statusBanner { background:#eaf3ff; border:1px solid #cfe3fb; border-radius:9px; color:#315e91; padding:10px 14px; font-size:14px; }
            #dishName { color:#24466e; font-size:17px; font-weight:650; }
            #dishSubtitle,#availability { color:#91a0b2; font-size:12px; }
            #dishCheck { color:#315e91; font-size:15px; spacing:8px; min-width:100px; min-height:46px; padding:5px 10px; }
            #dishCheck::indicator { width:30px; height:30px; border-radius:7px; border:2px solid #a9bfd6; background:white; }
            #dishCheck::indicator:checked { background:#2778c7; border:2px solid #2778c7; }
            #orderSummary { color:#315e91; font-size:15px; }
            #selectionCount { color:#91a0b2; font-size:12px; }
            QPushButton { min-height:42px; border-radius:8px; padding:0 16px; font-size:14px; font-weight:600; }
            #primaryButton { background:#2778c7; color:white; border:1px solid #2778c7; }
            #secondaryButton { background:#f3f7fc; color:#557493; border:1px solid #d7e4f1; }
            #emergencyButton { background:#fff5f4; color:#c5504a; border:1px solid #e9aaa6; min-width:112px; }
            #busyOverlay { background:rgba(23,63,116,80); border:none; }
            #busyPanel { background:#ffffff; border:2px solid #b9d5ee; border-radius:14px; }
            #busyTitle { background:transparent; color:#173f74; font-size:30px; font-weight:700; }
            #busyMessage { background:transparent; color:#315e91; font-size:20px; font-weight:600; }
            #busyHint { background:transparent; color:#8293a9; font-size:14px; }
            #overlayEmergencyButton { background:#fff5f4; color:#c5504a; border:2px solid #e09a95; min-width:150px; min-height:48px; font-size:16px; }
            """
        )
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(120)

    def build_ui(self) -> None:
        root = QWidget()
        self.root_widget = root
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
        self.pills = {key: StatusPill(label) for key, label in (("camera", "相机"), ("arm", "机械臂"), ("gripper", "夹爪"))}
        for pill in self.pills.values():
            header.addWidget(pill)
        outer.addLayout(header)

        content = QHBoxLayout()
        left = QVBoxLayout()
        section = QLabel("实时画面")
        section.setObjectName("sectionTitle")
        left.addWidget(section)
        self.preview = QLabel("正在等待相机画面")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(620, 420)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left.addWidget(self.preview, 1)
        self.banner = QLabel("正在连接设备，请稍候。")
        self.banner.setObjectName("statusBanner")
        self.banner.setWordWrap(True)
        left.addWidget(self.banner)
        content.addLayout(left, 13)

        right = QVBoxLayout()
        section = QLabel("选择菜品")
        section.setObjectName("sectionTitle")
        right.addWidget(section)
        hint = QLabel("共 3 种菜品，每次最多选择两道")
        hint.setObjectName("sectionHint")
        right.addWidget(hint)
        for key, label, subtitle, color in DISHES:
            card = DishCard(key, label, subtitle, color)
            card.toggled.connect(self.toggle_dish)
            self.cards[key] = card
            right.addWidget(card)
        right.addStretch(1)
        panel = QFrame()
        panel.setObjectName("orderPanel")
        panel_layout = QVBoxLayout(panel)
        self.summary = QLabel("尚未选择菜品")
        self.summary.setObjectName("orderSummary")
        self.count = QLabel("已选 0 / 2")
        self.count.setObjectName("selectionCount")
        panel_layout.addWidget(QLabel("本次订单"))
        panel_layout.addWidget(self.summary)
        panel_layout.addWidget(self.count)
        buttons = QHBoxLayout()
        self.clear_button = QPushButton("清除本次订单")
        self.clear_button.setObjectName("secondaryButton")
        self.clear_button.clicked.connect(self.clear_order)
        self.confirm_button = QPushButton("确认取餐")
        self.confirm_button.setObjectName("primaryButton")
        self.confirm_button.clicked.connect(self.confirm_order)
        buttons.addWidget(self.clear_button)
        buttons.addWidget(self.confirm_button)
        panel_layout.addLayout(buttons)
        right.addWidget(panel)
        content.addLayout(right, 9)
        outer.addLayout(content, 1)
        footer = QHBoxLayout()
        footer_text = QLabel("确认订单后界面会锁定，完成后请取走餐品")
        footer_text.setObjectName("footerHint")
        footer.addWidget(footer_text, 1)
        self.stop_button = QPushButton("紧急停止")
        self.stop_button.setObjectName("emergencyButton")
        self.stop_button.clicked.connect(self.emergency_stop)
        footer.addWidget(self.stop_button)
        outer.addLayout(footer)

        self.busy_overlay = BusyOverlay(root)
        self.busy_overlay.emergency_clicked.connect(self.emergency_stop)
        self.busy_overlay.setGeometry(root.rect())
        self.busy_overlay.hide()

    def toggle_dish(self, key: str, checked: bool) -> None:
        if self.locked:
            self.cards[key].set_selected(False)
            return
        if checked and key not in self.selected:
            if len(self.selected) >= 2:
                self.cards[key].set_selected(False)
                self.banner.setText("一次最多选择两道菜品。")
                return
            self.selected.append(key)
        elif not checked and key in self.selected:
            self.selected.remove(key)
        labels = {key: label for key, label, _subtitle, _color in DISHES}
        self.summary.setText("、".join(labels[key] for key in self.selected) or "尚未选择菜品")
        self.count.setText(f"已选 {len(self.selected)} / 2")

    def set_controls(self, enabled: bool) -> None:
        for card in self.cards.values():
            card.checkbox.setEnabled(enabled)
        self.confirm_button.setEnabled(enabled)

    def confirm_order(self) -> None:
        ok, message = self.backend.submit(self.selected)
        self.banner.setText(message)
        if ok:
            self.locked = True
            self.set_controls(False)
            self.busy_overlay.set_busy()
            self.busy_overlay.setGeometry(self.root_widget.rect())
            self.busy_overlay.raise_()
            self.busy_overlay.show()

    def clear_order(self) -> None:
        if self.backend.state == "busy":
            return
        self.backend.clear()
        self.busy_overlay.hide()
        self.locked = False
        self.selected.clear()
        for card in self.cards.values():
            card.set_selected(False)
        self.summary.setText("尚未选择菜品")
        self.count.setText("已选 0 / 2")

    def emergency_stop(self) -> None:
        self.backend.emergency_stop()
        self.locked = True
        self.set_controls(False)
        self.stop_button.setVisible(False)
        self.busy_overlay.set_emergency()
        self.busy_overlay.setGeometry(self.root_widget.rect())
        self.busy_overlay.raise_()
        self.busy_overlay.show()

    def refresh(self) -> None:
        self.backend.poll()
        for key, pill in self.pills.items():
            pill.set_status(self.backend.components.get(key, "connecting"))
        self.banner.setText(self.backend.message)
        if self.backend.pixmap is not None and not self.backend.pixmap.isNull():
            self.preview.setPixmap(self.backend.pixmap.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        for key, card in self.cards.items():
            card.set_available(key in self.backend.candidates, self.backend.candidates.get(key))
        if self.backend.state == "complete":
            self.busy_overlay.hide()
            self.locked = True
            self.set_controls(False)
            self.clear_button.setEnabled(True)
        elif self.backend.state == "busy":
            self.busy_overlay.set_busy()
            self.busy_overlay.setGeometry(self.root_widget.rect())
            self.busy_overlay.raise_()
            self.busy_overlay.show()
            self.set_controls(False)
            self.clear_button.setEnabled(False)
        elif self.backend.state in {"emergency", "error"}:
            if self.backend.state == "emergency":
                self.busy_overlay.set_emergency()
                self.busy_overlay.setGeometry(self.root_widget.rect())
                self.busy_overlay.raise_()
                self.busy_overlay.show()
            else:
                self.busy_overlay.hide()
            self.set_controls(False)
            self.clear_button.setEnabled(False)
        elif self.backend.state == "ready" and not self.locked:
            self.set_controls(True)
            self.clear_button.setEnabled(False)
        self.stop_button.setVisible(self.backend.state not in {"busy", "emergency"})
        self.stop_button.setEnabled(self.backend.state in {"starting", "ready"})

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "busy_overlay"):
            self.busy_overlay.setGeometry(self.root_widget.rect())

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.backend.shutdown()
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description="path06 process-isolated PyQt UI")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    mp.freeze_support()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    backend = HardwareController(args.demo)
    backend.start()
    window = MainWindow(backend)
    window.show()
    return int(app.exec_())


if __name__ == "__main__":
    main()
