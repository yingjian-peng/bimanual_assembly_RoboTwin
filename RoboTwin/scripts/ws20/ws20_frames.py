"""SAPIEN Viewer 中的 WS20 位姿检查面板。"""
from copy import copy
import time

import numpy as np
import sapien
from sapien import internal_renderer as ui
from sapien.utils.viewer.control_window import ControlWindow
from sapien.utils.viewer.plugin import Plugin
from scipy.spatial.transform import Rotation

from assets.custom.b0 import frame_groups
from envs.custom.ws20_grasp import CAMERA_FPS, CAMERA_STRIDE
from scripts.ws20.showcase import front_pose


class CameraViews(Plugin):
    """直接显示三台仿真相机的 GPU 彩色图像。"""

    def __init__(self, cameras, *, external_capture=False):
        self.external_capture = external_capture
        self.views = []
        self.frame_index = None
        self.last_sample = None
        self.next_capture = 0.0
        self.size = None
        for name, title in (("head_camera", "Head camera"), ("left_camera", "Left wrist"),
                            ("right_camera", "Right wrist")):
            picture = ui.UIPicture()
            window = ui.UIWindow().Label(title).append(picture)
            self.views.append((cameras[name], picture, window))

    def before_render(self):
        width, height = self.viewer.window.size
        if self.size != (width, height):
            self.size = (width, height)
            gap = 12
            # 保持 16:9，给窗口标题和边距留出空间。
            unit = max(1, min((width // 5 - 20) // 16, ((height - 4 * gap) // 3 - 48) // 9))
            w, h = 16 * unit + 20, 9 * unit + 48
            for i, (_, picture, window) in enumerate(self.views):
                # ImGui 会优先恢复同名窗口的历史位置。分离 ACT 与专家预览的布局。
                if self.external_capture:
                    window.Id(f"ws20_act_{width}x{height}_{i}")
                window.Pos(width - w - gap, gap + i * (h + gap)).Size(w, h)
                picture.Size(16 * unit, 9 * unit)
        # 闭环推理已在 observe() 中曝光，直接显示同一帧的 GPU 纹理。
        if not self.external_capture and not self._capture_due():
            return
        for camera, picture, _ in self.views:
            if not self.external_capture:
                camera.take_picture()
            picture.Picture(camera._internal_renderer, "Color")

    def _capture_due(self):
        # 回放跟随轨迹时钟，暂停时复用上次图像。自由预览按墙钟限频。
        if self.frame_index is not None:
            sample = self.frame_index // CAMERA_STRIDE
            if sample == self.last_sample:
                return False
            self.last_sample = sample
        else:
            now = time.monotonic()
            if now < self.next_capture:
                return False
            self.next_capture = now + 1 / CAMERA_FPS
        return True

    def get_ui_windows(self):
        return [window for _, _, window in self.views]

    def close(self):
        for _, picture, _ in self.views:
            picture.Clear()
        self.views.clear()


class WS20Frames(Plugin):
    def __init__(self, parts, robot, grasp=False):
        self.grasp = grasp
        self.replay = False
        self.stage = 0
        self.result = ""
        self.parts = parts
        self.robot = robot
        self.platform = self.holders = self.connectors = not grasp
        self.transparency = 0.45
        self.nodes = []
        self.tcp_nodes = {}
        self.connector_nodes = {}
        self.panel = None

    def init(self, viewer):
        super().init(viewer)
        title = "WS20 grasp" if self.grasp else "WS20 frames"
        self.panel = ui.UIWindow().Label(title).Pos(12, 465).Size(310, 335 if self.grasp else 255)
        self.panel.append(
            ui.UIDisplayText().Bind(lambda: "Left: plug  |  Right: socket"),
            ui.UIDisplayText().Bind(lambda: "X: red   Y: green   Z: blue"),
            ui.UICheckbox().Label("Platform + both grippers").Bind(self, "platform"),
            ui.UICheckbox().Label("Both holders").Bind(self, "holders"),
            ui.UICheckbox().Label("Plug + socket").Bind(self, "connectors"),
            ui.UISliderFloat().Label("Axis transparency").Min(0).Max(0.9).Bind(self, "transparency"),
            ui.UIButton().Label("Close-up").Callback(lambda _: self.view(True)),
            ui.UIButton().Label("Platform").Callback(lambda _: self.view(False)),
            ui.UIButton().Label("Front").Callback(lambda _: self.front()),
        )

        if self.grasp:
            labels = ("Home", "Approach", "Descend", "Close grippers", "Lift", "Return")
            self.panel.append(
                ui.UIDisplayText().Bind(lambda: f"{self.stage+1}/{len(labels)}  {labels[self.stage]}  {self.result}"),
                ui.UIButton().Label("Replay").Callback(lambda _: setattr(self, "replay", True)),
            )

    def front(self):
        self.viewer.window.set_camera_parameters(0.02, 5, 0.68)
        self.viewer.set_camera_pose(front_pose())

    def view(self, close):
        xyz, pitch, yaw, fov = ((-0.044, -0.97, 0.97), 0.29, 1.645, 0.62) if close else (
            (0.34, -1.38, 1.32), 0.34, 1.97, 0.77)
        rotation = Rotation.from_euler("xyz", [0, pitch, yaw]).as_quat()
        self.viewer.window.set_camera_parameters(0.01, 100, fov)
        self.viewer.set_camera_pose(sapien.Pose(xyz, np.roll(rotation, 1)))

    def notify_scene_change(self):
        # 使用 Viewer 自带的坐标轴模型，保留原来的实体选择坐标轴。
        control = copy(next(p for p in self.viewer.plugins if isinstance(p, ControlWindow)))

        def add(key, matrix, size, radius):
            control._create_coordinate_axes()
            node = control.coordinate_axes
            # 原生箭头沿局部 X 轴。独立控制径向尺寸，延长轴时保持原有粗细。
            for child in node.children:
                length, width, height = child.scale
                child.set_scale([length, width * radius / size, height * radius / size])
            pose = sapien.Pose(matrix.astype(np.float32))
            node.set_position(pose.p)
            node.set_rotation(pose.q)
            node.set_scale([size] * 3)
            self.nodes.append((key, node))
            return node

        # 轴长与径向缩放基准，单位 m。
        sizes = {"platform": (0.18, 0.040), "tcp": (0.065, 0.015),
                 "holders": (0.065, 0.013), "connectors": (0.055, 0.011)}
        for group, frames in frame_groups(self.robot, self.parts).items():
            for name, matrix in frames.items():
                node = add(group, matrix, *sizes["tcp" if name.endswith("_tcp") else group])
                if group == "connectors":
                    self.connector_nodes[name] = node
                if name in ("left_tcp", "right_tcp"):
                    side = name.removesuffix("_tcp")
                    self.tcp_nodes[side] = (node, self.robot.find_link_by_name(f"{side}_pgi_tool_Link"))
        if self.grasp:
            self.front()
        else:
            self.view(True)

    def before_render(self):
        # URDF 已定义 tool0 到夹爪 TCP 的局部 Z 偏移，直接跟随工具连杆。
        for node, link in self.tcp_nodes.values():
            pose = link.entity_pose
            node.set_position(pose.p)
            node.set_rotation(pose.q)
        for name, node in self.connector_nodes.items():
            pose = self.parts.clips[name].connector.get_pose()
            node.set_position(pose.p)
            node.set_rotation(pose.q)
        for key, node in self.nodes:
            for child in node.children:
                child.transparency = self.transparency if getattr(self, key) else 1

    def get_ui_windows(self):
        return [self.panel]
