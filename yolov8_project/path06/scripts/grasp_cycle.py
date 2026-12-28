"""Path06 two-place vision + arm + gripper grasp cycle.

Workflow:

1. Initialize UR arm, DH gripper, and D435 camera.
2. Move the arm to a default home pose.
3. Run real-time detection and wait for the ``m`` key.
4. Freeze the currently selected detection and execute one full pick-and-place
   cycle without refreshing the target coordinates mid-cycle.
5. Alternate successful placements between two fixed base-frame positions.
6. Return to the home pose and resume detection.

The camera/detection loop and the robot action loop run in separate threads.
Only the action worker owns motion sequencing, so refreshing three detections
cannot enqueue three robot moves.

This script intentionally keeps the detection target locked during the whole
motion cycle so a newly appearing detection cannot interfere with an ongoing
grab. Pressing ``m`` starts one cycle; successive successful cycles use place
position 1, then position 2, then position 1 again.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import queue
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pyrealsense2 as rs


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
VISION_ROOT = PROJECT_ROOT / "path01_vision"
HANDEYE_ROOT = PROJECT_ROOT / "path02_handeye"
DEFAULT_MODEL = VISION_ROOT / "models" / "best.pt"
DEFAULT_HANDEYE = HANDEYE_ROOT / "data" / "results" / "handeye_result_numpy.py"

# 现场设备地址和相机采集格式是固定安装参数，不通过命令行修改。
ROBOT_IP = "192.168.1.102"
CAMERA_SIZE = (640, 480)
CAMERA_FPS = 30

PREDICT_CONFIDENCE = 0.25
VALID_CONFIDENCE = 0.80
DEPTH_ROI_RATIO = 0.50
DEPTH_SAMPLE_STEP = 4

HOME_XYZ = (-0.40, 0.20, 0.45)
# 两个放置点均为机器人 base 坐标系下的绝对 TCP XY 坐标。
# 每次成功抓取后按 1 -> 2 -> 1 的顺序轮换；动作失败不会推进序号。
PLACE_POINTS: Tuple[Tuple[float, float], ...] = (
    (-0.350, -0.310),
    (-0.490, -0.310),
)
# 以下均为机器人 base 坐标系下的绝对 TCP Z 值，由人工调试确认。
# 抓取和放置使用相同高度：先正常下降至 0.260 m，再低速接近至 0.216 m。
SAFE_TCP_Z = 0.450
SLOW_DOWN_START_TCP_Z = 0.260
PICK_AND_PLACE_TCP_Z = 0.216
MOVE_ACCELERATION = 0.30
MOVE_VELOCITY = 0.10
SLOW_MOVE_VELOCITY = 0.03
SLOW_MOVE_ACCELERATION = 0.10
MOVE_TOLERANCE_M = 0.004
MOVE_TIMEOUT_SEC = 15.0

# 单段最大允许位移，防止异常视觉坐标造成大范围运动。
MAX_SINGLE_MOVE_M = 0.80


os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
MPLCONFIGDIR = ROOT / ".matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

try:
    from ultralytics import YOLO
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Ultralytics/PyTorch is not available in the active environment. "
        "Install PyTorch first, then run the script in admittance_env."
    ) from exc


@dataclass
class Detection:
    box: np.ndarray
    class_id: int
    confidence: float
    name: str
    center: Tuple[int, int]
    camera_point: np.ndarray
    tcp_point: np.ndarray
    base_point: np.ndarray
    tcp_xy_distance: float


class RtdeReceiveAdapter:
    """Read the current UR TCP pose using ur-rtde or the official RTDE client."""

    def __init__(self, host: str, frequency: int = 10) -> None:
        self.host = host
        self.frequency = int(frequency)
        self.client = None
        self.mode = ""
        # RTDE 读姿态可能同时被视觉线程和动作线程调用，统一串行访问客户端。
        self._lock = threading.RLock()

    def connect(self) -> None:
        try:
            from rtde_receive import RTDEReceiveInterface as RTDEReceive

            self.client = RTDEReceive(self.host)
            self.mode = "ur-rtde"
            return
        except ImportError:
            pass

        try:
            import rtde.rtde as rtde
        except ImportError as exc:
            raise RuntimeError(
                "RTDE library is missing. Install it with:\n"
                "python -m pip install ur-rtde\n"
                "or\n"
                "python -m pip install ./RTDE_Python_Client_Library-main"
            ) from exc

        # 官方 RTDE 客户端固定使用 30004；ur-rtde 分支只需要主机地址。
        client = rtde.RTDE(self.host, 30004)
        client.connect()
        client.get_controller_version()
        if not client.send_output_setup(
            ["actual_TCP_pose"],
            ["VECTOR6D"],
            frequency=self.frequency,
        ):
            client.disconnect()
            raise RuntimeError("RTDE output setup failed for actual_TCP_pose")
        if not client.send_start():
            client.disconnect()
            raise RuntimeError("RTDE synchronization failed to start")

        self.client = client
        self.mode = "official-rtde"

    def get_tcp_pose(self) -> np.ndarray:
        with self._lock:
            if self.client is None:
                raise RuntimeError("RTDE client is not connected")

            if self.mode == "ur-rtde":
                pose = self.client.getActualTCPPose()
            else:
                state = self.client.receive()
                if state is None or not hasattr(state, "actual_TCP_pose"):
                    raise RuntimeError("No actual_TCP_pose received from RTDE")
                pose = state.actual_TCP_pose

            pose = np.asarray(pose, dtype=np.float64).reshape(-1)
            if pose.size != 6 or not np.all(np.isfinite(pose)):
                raise RuntimeError(f"Bad actual_TCP_pose: {pose}")
            return pose

    def disconnect(self) -> None:
        if self.client is None:
            return
        try:
            if self.mode == "official-rtde":
                self.client.send_pause()
        except Exception:
            pass
        try:
            self.client.disconnect()
        finally:
            self.client = None


class UrscriptMover:
    """Send one explicit URScript move through the robot's secondary interface."""

    def __init__(
        self,
        host: str,
        port: int,
        acceleration: float,
        velocity: float,
        timeout: float = 3.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.acceleration = float(acceleration)
        self.velocity = float(velocity)
        self.timeout = float(timeout)

    def move_linear(
        self,
        target_pose: Sequence[float],
        acceleration: Optional[float] = None,
        velocity: Optional[float] = None,
    ) -> None:
        pose = np.asarray(target_pose, dtype=np.float64).reshape(-1)
        if pose.size != 6 or not np.all(np.isfinite(pose)):
            raise ValueError(f"Target pose must contain six finite values: {target_pose}")

        acceleration = self.acceleration if acceleration is None else float(acceleration)
        velocity = self.velocity if velocity is None else float(velocity)
        if acceleration <= 0.0 or velocity <= 0.0:
            raise ValueError("URScript acceleration and velocity must be positive")

        pose_text = ", ".join(f"{float(value):.8f}" for value in pose)
        script = (
            "def path06_move():\n"
            f"  target_pose = p[{pose_text}]\n"
            f"  movel(target_pose, a={acceleration:.5f}, v={velocity:.5f})\n"
            "end\n"
        )

        with socket.create_connection((self.host, self.port), timeout=self.timeout) as conn:
            conn.sendall(script.encode("ascii"))

    def stop_motion(self) -> None:
        """Request a controlled UR stop through the secondary interface."""
        script = (
            "def path06_emergency_stop():\n"
            "  stopj(2.0)\n"
            "end\n"
        )
        with socket.create_connection((self.host, self.port), timeout=self.timeout) as conn:
            conn.sendall(script.encode("ascii"))


class DhGripper:
    """DH Modbus-RTU gripper controller."""

    REG_INIT = 0x0100
    REG_FORCE = 0x0101
    REG_POSITION = 0x0103
    REG_VELOCITY = 0x0104
    REG_INIT_FEEDBACK = 0x0200
    REG_STATUS = 0x0201
    OPEN_POSITION = 1000
    CLOSE_POSITION = 730
    VELOCITY = 20
    FORCE = 20
    INIT_DELAY_SEC = 2.0
    STATUS_TIMEOUT_SEC = 5.0
    STATUS_POLL_SEC = 0.1

    def __init__(self) -> None:
        # 串口和 Modbus 参数由现场接线决定，固定在控制器内部。
        self.port = "/dev/ttyUSB0"
        self.baudrate = 115200
        self.bytesize = 8
        self.parity = "N"
        self.stopbits = 1
        self.slave_id = 1
        self.timeout = 1.0
        self.client = None
        self._pymodbus_version = ""

        try:
            from pymodbus.client.sync import ModbusSerialClient  # type: ignore

            self._client_factory = ModbusSerialClient
            self._pymodbus_version = "2.x"
        except ImportError:
            from pymodbus.client import ModbusSerialClient  # type: ignore

            self._client_factory = ModbusSerialClient
            self._pymodbus_version = "3.x"

    def connect(self) -> None:
        kwargs = {
            "port": self.port,
            "baudrate": self.baudrate,
            "bytesize": self.bytesize,
            "parity": self.parity,
            "stopbits": self.stopbits,
            "timeout": self.timeout,
        }
        if self._pymodbus_version == "2.x":
            kwargs["method"] = "rtu"

        self.client = self._client_factory(**kwargs)
        if not self.client.connect():
            raise RuntimeError(f"Cannot open gripper serial port: {self.port}")

    def _request(self, method_name: str, **kwargs):
        if self.client is None:
            raise RuntimeError("Gripper client is not connected")

        method = getattr(self.client, method_name)
        parameters = inspect.signature(method).parameters
        if "device_id" in parameters:
            kwargs["device_id"] = self.slave_id
        elif "slave" in parameters:
            kwargs["slave"] = self.slave_id
        elif "unit" in parameters:
            kwargs["unit"] = self.slave_id
        else:
            raise RuntimeError(
                f"Unsupported pymodbus API for {method_name}: {list(parameters)}"
            )
        return method(**kwargs)

    @staticmethod
    def _is_error(response) -> bool:
        return response is None or (
            hasattr(response, "isError") and response.isError()
        )

    def read_register(self, address: int) -> int:
        try:
            response = self._request(
                "read_holding_registers",
                address=address,
                count=1,
            )
        except Exception as exc:
            raise RuntimeError(f"Read register 0x{address:04X} failed: {exc}") from exc

        if self._is_error(response) or not getattr(response, "registers", None):
            raise RuntimeError(f"Read register 0x{address:04X} failed: {response}")
        return int(response.registers[0])

    def write_register(self, address: int, value: int) -> None:
        try:
            response = self._request(
                "write_register",
                address=address,
                value=value,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Write register 0x{address:04X} = {value} failed: {exc}"
            ) from exc

        if self._is_error(response):
            raise RuntimeError(f"Write register 0x{address:04X} = {value} failed: {response}")
        time.sleep(0.10)

    @staticmethod
    def describe_status(value: int) -> str:
        return {
            0: "moving",
            1: "stopped, no object",
            2: "stopped, object held",
            3: "object dropped after grasp",
        }.get(int(value), f"unknown status {value}")

    def initialize(self) -> None:
        self.write_register(self.REG_INIT, 0x01)
        print("Gripper init command sent.", flush=True)
        time.sleep(self.INIT_DELAY_SEC)
        # 初始化未停止时不能进入抓取流程；通信异常直接中止，而不是带病运行。
        status = self.wait_until_stopped()
        feedback = self.read_register(self.REG_INIT_FEEDBACK)
        print(
            f"Gripper feedback: init={feedback}, status={status} ({self.describe_status(status)})",
            flush=True,
        )

    def open(self) -> None:
        self.write_register(self.REG_VELOCITY, self.VELOCITY)
        self.write_register(self.REG_POSITION, self.OPEN_POSITION)
        self.wait_until_stopped()

    def close(self) -> None:
        self.write_register(self.REG_VELOCITY, self.VELOCITY)
        self.write_register(self.REG_FORCE, self.FORCE)
        self.write_register(self.REG_POSITION, self.CLOSE_POSITION)
        status = self.wait_until_stopped()
        # 当前阶段可能没有放置实物，状态 1 是预期的空抓结果；先记录，不中断演示循环。
        if status != 2:
            print(
                "Gripper close finished without a confirmed object; "
                "continuing because this run is a cycle test.",
                flush=True,
            )

    def wait_until_stopped(self) -> int:
        """等待夹爪停止，避免固定延时不足导致机械臂提前移动。"""
        deadline = time.monotonic() + self.STATUS_TIMEOUT_SEC
        status = self.read_register(self.REG_STATUS)
        while status == 0 and time.monotonic() < deadline:
            time.sleep(self.STATUS_POLL_SEC)
            status = self.read_register(self.REG_STATUS)
        if status == 0:
            raise RuntimeError("Gripper motion timed out")
        print(
            f"Gripper stopped: status={status} ({self.describe_status(status)})",
            flush=True,
        )
        return status

    def disconnect(self) -> None:
        if self.client is None:
            return
        try:
            self.client.close()
        finally:
            self.client = None


def load_handeye_matrix(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing hand-eye result: {path}")

    module_name = f"handeye_{abs(hash(str(path.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load hand-eye result: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "T_camera_to_tcp"):
        raise AttributeError(f"Missing T_camera_to_tcp in {path}")

    matrix = np.asarray(module.T_camera_to_tcp, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"Invalid hand-eye matrix: {path}")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"Hand-eye matrix must be homogeneous: {path}")
    return matrix


def pose_to_transform(pose: Sequence[float]) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64).reshape(-1)
    if pose.size != 6:
        raise ValueError(f"UR pose must contain six values: {pose}")

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3], _ = cv2.Rodrigues(pose[3:].reshape(3, 1))
    transform[:3, 3] = pose[:3]
    return transform


def camera_point_from_detection(depth_frame, intrinsics, box: np.ndarray):
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    if x2 <= x1 or y2 <= y1:
        return None

    cx = int(round((x1 + x2) / 2.0))
    cy = int(round((y1 + y2) / 2.0))
    half_w = max(2, int((x2 - x1) * DEPTH_ROI_RATIO / 2.0))
    half_h = max(2, int((y2 - y1) * DEPTH_ROI_RATIO / 2.0))

    left = max(0, cx - half_w)
    right = min(depth_frame.get_width() - 1, cx + half_w)
    top = max(0, cy - half_h)
    bottom = min(depth_frame.get_height() - 1, cy + half_h)

    depths: List[float] = []
    for y in range(top, bottom + 1, DEPTH_SAMPLE_STEP):
        for x in range(left, right + 1, DEPTH_SAMPLE_STEP):
            depth_m = float(depth_frame.get_distance(x, y))
            if depth_m > 0.0 and np.isfinite(depth_m):
                depths.append(depth_m)

    if not depths:
        return None

    depth_m = float(np.median(np.asarray(depths, dtype=np.float64)))
    point = rs.rs2_deproject_pixel_to_point(
        intrinsics,
        [float(cx), float(cy)],
        depth_m,
    )
    point_camera = np.asarray([point[0], point[1], point[2], 1.0], dtype=np.float64)
    return point_camera, (cx, cy)


def make_detection(
    model,
    depth_frame,
    intrinsics,
    T_camera_to_tcp: np.ndarray,
    T_base_tcp: np.ndarray,
    box: np.ndarray,
    class_id: float,
    confidence: float,
) -> Optional[Detection]:
    point_result = camera_point_from_detection(depth_frame, intrinsics, box)
    if point_result is None:
        return None

    point_camera, center = point_result
    # 手眼矩阵把相机点变到 TCP，再用当前 TCP 位姿变到机器人 base。
    point_tcp = T_camera_to_tcp @ point_camera
    point_base = T_base_tcp @ point_tcp
    if not np.all(np.isfinite(point_tcp)) or not np.all(np.isfinite(point_base)):
        return None
    xy_distance = float(np.linalg.norm(point_tcp[:2]))

    return Detection(
        box=np.asarray(box, dtype=np.float64),
        class_id=int(class_id),
        confidence=float(confidence),
        name=str(model.names[int(class_id)]),
        center=center,
        camera_point=point_camera,
        tcp_point=point_tcp,
        base_point=point_base,
        tcp_xy_distance=xy_distance,
    )


def select_detection(candidates: Sequence[Detection]) -> Optional[Detection]:
    """只选择一个目标：置信度最高；置信度相等时选距 TCP 最近者。"""
    if not candidates:
        return None
    return min(candidates, key=lambda item: (-item.confidence, item.tcp_xy_distance))


def build_pose_from_xyz(reference_pose: np.ndarray, xyz: Sequence[float]) -> np.ndarray:
    pose = np.asarray(reference_pose, dtype=np.float64).copy()
    pose[:3] = np.asarray(xyz, dtype=np.float64).reshape(3)
    return pose


def wait_for_pose(
    rtde_connection: RtdeReceiveAdapter,
    target_pose: np.ndarray,
    timeout_sec: float,
    position_tolerance_m: float,
    label: str,
    abort_event: Optional[threading.Event] = None,
) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while time.monotonic() <= deadline:
        if abort_event is not None and abort_event.is_set():
            return False
        current_pose = rtde_connection.get_tcp_pose()
        position_error = float(np.linalg.norm(current_pose[:3] - target_pose[:3]))
        if position_error <= float(position_tolerance_m):
            print(f"{label} reached; position error={position_error:.4f} m.", flush=True)
            return True
        time.sleep(0.10)

    current_pose = rtde_connection.get_tcp_pose()
    position_error = float(np.linalg.norm(current_pose[:3] - target_pose[:3]))
    print(
        f"{label} wait timed out; final position error={position_error:.4f} m.",
        flush=True,
    )
    return False


def move_and_wait(
    mover: UrscriptMover,
    rtde_connection: RtdeReceiveAdapter,
    target_pose: np.ndarray,
    label: str,
    acceleration: Optional[float] = None,
    velocity: Optional[float] = None,
    abort_event: Optional[threading.Event] = None,
) -> None:
    target_pose = np.asarray(target_pose, dtype=np.float64).reshape(-1)
    if target_pose.size != 6 or not np.all(np.isfinite(target_pose)):
        raise ValueError(f"{label}: target pose is invalid: {target_pose}")
    if abort_event is not None and abort_event.is_set():
        raise RuntimeError(f"{label}: motion cancelled")
    current_pose = rtde_connection.get_tcp_pose()
    delta = target_pose[:3] - current_pose[:3]
    distance = float(np.linalg.norm(delta))
    if distance > MAX_SINGLE_MOVE_M:
        raise RuntimeError(
            f"{label}: move distance {distance:.3f} m exceeds the "
            f"{MAX_SINGLE_MOVE_M:.3f} m safety limit"
        )
    move_velocity = mover.velocity if velocity is None else float(velocity)
    print(
        "{}: target=({:.4f}, {:.4f}, {:.4f}) delta=({:.4f}, {:.4f}, {:.4f}) "
        "v={:.3f} m/s".format(
            label,
            *target_pose[:3],
            *delta,
            move_velocity,
        ),
        flush=True,
    )
    mover.move_linear(target_pose, acceleration=acceleration, velocity=velocity)
    reached = wait_for_pose(
        rtde_connection,
        target_pose,
        MOVE_TIMEOUT_SEC,
        MOVE_TOLERANCE_M,
        label,
        abort_event=abort_event,
    )
    if not reached:
        # 超时后不能继续执行下一段轨迹，否则实际位置和程序假设会分离。
        if abort_event is not None and abort_event.is_set():
            raise RuntimeError(f"{label}: motion cancelled")
        raise RuntimeError(f"{label}: robot did not reach the target in time")


def move_down_in_two_stages(
    mover: UrscriptMover,
    rtde: RtdeReceiveAdapter,
    pose_above: np.ndarray,
    label: str,
    abort_event: Optional[threading.Event] = None,
) -> np.ndarray:
    """按 base 坐标绝对 Z 值，先正常下降，再低速接近抓取/放置面。"""
    start_z = float(np.asarray(pose_above, dtype=np.float64).reshape(6)[2])
    if not (start_z > SLOW_DOWN_START_TCP_Z > PICK_AND_PLACE_TCP_Z > 0.0):
        raise RuntimeError(
            "Invalid descent heights: expected start_z > "
            f"{SLOW_DOWN_START_TCP_Z:.3f} > {PICK_AND_PLACE_TCP_Z:.3f} > 0, "
            f"got start_z={start_z:.3f}"
        )

    slow_start_pose = np.asarray(pose_above, dtype=np.float64).copy()
    slow_start_pose[2] = SLOW_DOWN_START_TCP_Z
    final_pose = np.asarray(pose_above, dtype=np.float64).copy()
    final_pose[2] = PICK_AND_PLACE_TCP_Z

    move_and_wait(
        mover,
        rtde,
        slow_start_pose,
        f"{label}: normal-speed descent",
        abort_event=abort_event,
    )
    move_and_wait(
        mover,
        rtde,
        final_pose,
        f"{label}: slow final descent",
        acceleration=SLOW_MOVE_ACCELERATION,
        velocity=SLOW_MOVE_VELOCITY,
        abort_event=abort_event,
    )
    return final_pose


def draw_detection_view(
    image: np.ndarray,
    selected: Optional[Detection],
    candidates: Sequence[Detection],
    last_message: str,
    cycle_active: bool,
) -> np.ndarray:
    view = image.copy()

    # 所有候选框都显示，但只有绿色框（置信度最高者）会被发送给机械臂。
    for candidate in candidates:
        x1, y1, x2, y2 = [int(round(value)) for value in candidate.box]
        is_selected = candidate is selected
        color = (0, 255, 0) if is_selected else (255, 180, 0)
        thickness = 3 if is_selected else 1
        cv2.rectangle(view, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            view,
            f"{candidate.name} {candidate.confidence:.3f}"
            + (" SELECTED" if is_selected else ""),
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2 if is_selected else 1,
            cv2.LINE_AA,
        )
        cv2.drawMarker(
            view,
            candidate.center,
            (0, 0, 255) if is_selected else (255, 255, 0),
            cv2.MARKER_CROSS,
            18,
            2,
        )
        cv2.circle(view, candidate.center, 4, (0, 255, 255), -1)

    lines = [
        "m: grab once | q: quit",
        f"cycle_active={int(cycle_active)}",
        "Only SELECTED target is sent to the robot.",
    ]

    if selected is not None:
        lines.extend(
            [
                f"target={selected.name} conf={selected.confidence:.3f}",
                "tcp=({:.3f}, {:.3f}, {:.3f})m".format(*selected.tcp_point[:3]),
                "base=({:.3f}, {:.3f}, {:.3f})m".format(*selected.base_point[:3]),
            ]
        )
    else:
        lines.append("No valid target")

    lines.append(last_message)

    y = 28
    for index, line in enumerate(lines):
        color = (0, 255, 0) if index == 0 else (255, 255, 255)
        cv2.putText(
            view,
            line,
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 25

    return view


def start_camera():
    pipeline = rs.pipeline()
    config = rs.config()
    width, height = CAMERA_SIZE
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, CAMERA_FPS)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, CAMERA_FPS)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    frames = pipeline.wait_for_frames()
    frames = align.process(frames)
    depth_frame = frames.get_depth_frame()
    color_frame = frames.get_color_frame()
    if not depth_frame or not color_frame:
        pipeline.stop()
        raise RuntimeError("D435 started but no valid depth/color frames were received")

    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    return pipeline, align, intrinsics


def detect_targets(
    model,
    color: np.ndarray,
    depth_frame,
    intrinsics,
    T_camera_to_tcp: np.ndarray,
    T_base_tcp: np.ndarray,
) -> List[Detection]:
    result = model.predict(color, conf=PREDICT_CONFIDENCE, verbose=False)[0]
    candidates: List[Detection] = []

    for box, class_id, confidence in zip(
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.cls.cpu().numpy(),
        result.boxes.conf.cpu().numpy(),
    ):
        if float(confidence) < VALID_CONFIDENCE:
            continue
        detection = make_detection(
            model,
            depth_frame,
            intrinsics,
            T_camera_to_tcp,
            T_base_tcp,
            box,
            class_id,
            confidence,
        )
        if detection is not None:
            candidates.append(detection)

    return candidates


class VisionWorker(threading.Thread):
    """持续采集相机和检测目标；不直接访问机器人或夹爪。"""

    def __init__(self, model, handeye: np.ndarray) -> None:
        super().__init__(name="vision-worker", daemon=True)
        self.model = model
        self.handeye = handeye
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self._pose_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._pose: Optional[np.ndarray] = None
        self._view: Optional[np.ndarray] = None
        self._selected: Optional[Detection] = None
        self._candidates: List[Detection] = []
        self.error: Optional[BaseException] = None
        self.pipeline = None

    def update_pose(self, pose: np.ndarray) -> None:
        with self._pose_lock:
            self._pose = np.asarray(pose, dtype=np.float64).copy()

    def snapshot(self):
        with self._snapshot_lock:
            view = None if self._view is None else self._view.copy()
            return view, self._selected, tuple(self._candidates)

    def run(self) -> None:
        try:
            print("[VISION] Starting D435 pipeline.", flush=True)
            self.pipeline, align, intrinsics = start_camera()
            print("[VISION] D435 pipeline started.", flush=True)
            self.ready_event.set()
            frame_count = 0
            while not self.stop_event.is_set():
                frames = align.process(self.pipeline.wait_for_frames())
                depth_frame = frames.get_depth_frame()
                color_frame = frames.get_color_frame()
                if not depth_frame or not color_frame:
                    continue

                with self._pose_lock:
                    pose = None if self._pose is None else self._pose.copy()
                if pose is None:
                    continue

                color = np.asanyarray(color_frame.get_data())
                frame_count += 1
                if frame_count == 1:
                    print("[VISION] First frame received; running YOLO.", flush=True)
                candidates = detect_targets(
                    self.model,
                    color,
                    depth_frame,
                    intrinsics,
                    self.handeye,
                    pose_to_transform(pose),
                )
                if frame_count == 1:
                    print("[VISION] First YOLO result ready.", flush=True)
                selected = select_detection(candidates)
                view = draw_detection_view(
                    color,
                    selected,
                    candidates,
                    "Waiting for m." if selected is not None else "No valid target.",
                    False,
                )
                if frame_count == 1:
                    print("[VISION] First frame rendered.", flush=True)
                with self._snapshot_lock:
                    self._view = view
                    self._selected = selected
                    self._candidates = candidates
        except BaseException as exc:
            self.error = exc
            self.ready_event.set()
        finally:
            if self.pipeline is not None:
                try:
                    self.pipeline.stop()
                except Exception:
                    pass

    def stop(self) -> None:
        self.stop_event.set()


class ArmControlWorker(threading.Thread):
    """独占机械臂动作；视觉线程即使持续刷新也不能插入第二个动作。"""

    def __init__(
        self,
        rtde: RtdeReceiveAdapter,
        mover: UrscriptMover,
        gripper: DhGripper,
        home_pose: np.ndarray,
        vision: VisionWorker,
    ) -> None:
        super().__init__(name="arm-control-worker", daemon=True)
        self.rtde = rtde
        self.mover = mover
        self.gripper = gripper
        self.home_pose = home_pose.copy()
        self.vision = vision
        self.stop_event = threading.Event()
        self._commands: queue.Queue[Tuple[Detection, int]] = queue.Queue(maxsize=1)
        self._state_lock = threading.Lock()
        self._busy = False
        self._fatal = False
        self._next_place_index = 0
        self._message = "Waiting for a valid target. Next place: 1."
        self._action_thread: Optional[threading.Thread] = None
        self._action_error: Optional[BaseException] = None

    def submit(self, detection: Optional[Detection]) -> bool:
        if detection is None:
            return False
        with self._state_lock:
            if self._busy or self._fatal:
                return False
            # 在入队瞬间就锁定 busy，防止主线程连续按 m 排入第二个动作。
            self._busy = True
            place_index = self._next_place_index
            place_x, place_y = PLACE_POINTS[place_index]
            try:
                self._commands.put_nowait((detection, place_index))
            except queue.Full:
                self._busy = False
                return False
            self._message = (
                f"Target queued; placing at point {place_index + 1} "
                f"({place_x:.3f}, {place_y:.3f})."
            )
            return True

    @property
    def busy(self) -> bool:
        with self._state_lock:
            return self._busy

    @property
    def fatal(self) -> bool:
        with self._state_lock:
            return self._fatal

    @property
    def message(self) -> str:
        with self._state_lock:
            return self._message

    @message.setter
    def message(self, value: str) -> None:
        with self._state_lock:
            self._message = value

    def _run_action(self, detection: Detection, place_index: int) -> None:
        try:
            run_pick_cycle(
                detection,
                self.home_pose,
                self.mover,
                self.rtde,
                self.gripper,
                PLACE_POINTS[place_index],
            )
            next_place_index = (place_index + 1) % len(PLACE_POINTS)
            with self._state_lock:
                self._next_place_index = next_place_index
            next_x, next_y = PLACE_POINTS[next_place_index]
            self.message = (
                f"Cycle finished. Next place: {next_place_index + 1} "
                f"({next_x:.3f}, {next_y:.3f})."
            )
        except BaseException as exc:
            self._action_error = exc
        finally:
            with self._state_lock:
                self._busy = False

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                # 动作线程执行期间也持续提供最新 TCP 姿态给视觉线程。
                self.vision.update_pose(self.rtde.get_tcp_pose())
            except BaseException as exc:
                self.message = f"TCP read failed: {exc}"
                with self._state_lock:
                    self._fatal = True
                break

            if self._action_thread is not None and not self._action_thread.is_alive():
                self._action_thread.join()
                if self._action_error is not None:
                    self.message = f"Cycle failed: {self._action_error}"
                    with self._state_lock:
                        self._fatal = True
                    break
                self._action_thread = None

            if self._action_thread is None:
                try:
                    command = self._commands.get_nowait()
                except queue.Empty:
                    command = None
                if command is not None:
                    detection, place_index = command
                    self._action_error = None
                    self._action_thread = threading.Thread(
                        target=self._run_action,
                        args=(detection, place_index),
                        name="grasp-action",
                        daemon=True,
                    )
                    self._action_thread.start()
            time.sleep(0.05)

    def stop(self) -> None:
        self.stop_event.set()
        # 不在动作中途断开 RTDE/串口；等待当前动作函数自行完成或超时后再清理设备。
        if self._action_thread is not None and self._action_thread.is_alive():
            self._action_thread.join()


def run_pick_cycle(
    locked_detection: Detection,
    home_pose: np.ndarray,
    mover: UrscriptMover,
    rtde: RtdeReceiveAdapter,
    gripper: DhGripper,
    place_xy: Sequence[float],
    abort_event: Optional[threading.Event] = None,
) -> None:
    safe_height = float(home_pose[2])
    if not np.isfinite(safe_height) or not np.isclose(safe_height, SAFE_TCP_Z, atol=0.004):
        raise RuntimeError(
            f"Home Z must be {SAFE_TCP_Z:.3f} m before the fixed descent, "
            f"but is {safe_height:.3f} m"
        )

    approach_pose = build_pose_from_xyz(
        home_pose,
        [locked_detection.base_point[0], locked_detection.base_point[1], safe_height],
    )

    place_xy = np.asarray(place_xy, dtype=np.float64).reshape(-1)
    if place_xy.size != 2 or not np.all(np.isfinite(place_xy)):
        raise ValueError(f"Place point must contain two finite coordinates: {place_xy}")

    place_pose = build_pose_from_xyz(
        home_pose,
        [place_xy[0], place_xy[1], safe_height],
    )

    print(
        "Frozen target: {} conf={:.3f} base=({:.4f}, {:.4f}, {:.4f})".format(
            locked_detection.name,
            locked_detection.confidence,
            *locked_detection.base_point[:3],
        ),
        flush=True,
    )
    print(
        "Fixed place point: ({:.4f}, {:.4f}) m in base frame.".format(
            place_xy[0], place_xy[1]
        ),
        flush=True,
    )

    # 先在安全高度水平移动；从 base z=0.260 m 到 0.216 m 用低速接近。
    move_and_wait(mover, rtde, approach_pose, "Move above target", abort_event=abort_event)
    pick_pose = move_down_in_two_stages(
        mover,
        rtde,
        approach_pose,
        "Move down to target",
        abort_event=abort_event,
    )
    print(
        "Pick TCP z={:.4f} m (normal descent to {:.3f} m; slow final {:.3f} m).".format(
            pick_pose[2],
            SLOW_DOWN_START_TCP_Z,
            PICK_AND_PLACE_TCP_Z,
        ),
        flush=True,
    )
    print("Gripper closing.", flush=True)
    gripper.close()
    move_and_wait(mover, rtde, approach_pose, "Lift object", abort_event=abort_event)

    move_and_wait(mover, rtde, place_pose, "Move above place point", abort_event=abort_event)
    move_down_in_two_stages(
        mover,
        rtde,
        place_pose,
        "Move down to place",
        abort_event=abort_event,
    )
    print("Gripper opening.", flush=True)
    gripper.open()
    move_and_wait(mover, rtde, place_pose, "Lift from place point", abort_event=abort_event)
    move_and_wait(mover, rtde, home_pose, "Return home", abort_event=abort_event)


def main() -> int:
    if not DEFAULT_MODEL.exists():
        raise SystemExit(f"Model not found: {DEFAULT_MODEL}")
    if not DEFAULT_HANDEYE.exists():
        raise SystemExit(f"Hand-eye result not found: {DEFAULT_HANDEYE}")

    T_camera_to_tcp = load_handeye_matrix(DEFAULT_HANDEYE)
    model = YOLO(str(DEFAULT_MODEL))

    rtde = RtdeReceiveAdapter(ROBOT_IP)
    mover = UrscriptMover(ROBOT_IP, 30002, MOVE_ACCELERATION, MOVE_VELOCITY)
    gripper = DhGripper()

    vision = None
    control = None

    try:
        print(f"Connecting UR RTDE: {ROBOT_IP}:30004", flush=True)
        rtde.connect()
        startup_pose = rtde.get_tcp_pose()
        home_pose = startup_pose.copy()
        home_pose[0], home_pose[1], home_pose[2] = HOME_XYZ
        print(
            "Startup TCP pose: ({:.4f}, {:.4f}, {:.4f}, {:.4f}, {:.4f}, {:.4f})".format(
                *startup_pose
            ),
            flush=True,
        )
        print(
            "Home pose target: ({:.4f}, {:.4f}, {:.4f}, {:.4f}, {:.4f}, {:.4f})".format(
                *home_pose
            ),
            flush=True,
        )
        move_and_wait(mover, rtde, home_pose, "Move home")

        print(
            f"Connecting gripper: {gripper.port}, {gripper.baudrate} baud, "
            f"{gripper.bytesize}-{gripper.parity}-{gripper.stopbits}, slave {gripper.slave_id}",
            flush=True,
        )
        gripper.connect()
        gripper.initialize()

        print(
            f"Starting D435: {CAMERA_SIZE[0]}x{CAMERA_SIZE[1]}@{CAMERA_FPS}",
            flush=True,
        )
        # 相机/检测与机械臂动作分线程；按键线程只负责显示和提交一次抓取请求。
        vision = VisionWorker(model, T_camera_to_tcp)
        vision.start()
        if not vision.ready_event.wait(timeout=10.0):
            raise RuntimeError("Timed out while starting the D435 vision thread")
        if vision.error is not None:
            raise RuntimeError(f"D435 vision thread failed: {vision.error}")
        print("D435 communication is healthy.", flush=True)

        control = ArmControlWorker(rtde, mover, gripper, home_pose, vision)
        control.start()
        print(
            "Ready. Press m to lock the highest-confidence target and run one cycle "
            "(place points 1 -> 2 -> 1), q to quit.",
            flush=True,
        )

        cv2.namedWindow("path06 two-place grasp cycle", cv2.WINDOW_NORMAL)
        while not control.fatal:
            if vision.error is not None:
                print(f"Vision thread stopped: {vision.error}", flush=True)
                break
            view, selected, candidates = vision.snapshot()
            if view is None:
                view = np.zeros((CAMERA_SIZE[1], CAMERA_SIZE[0], 3), dtype=np.uint8)
                cv2.putText(
                    view,
                    "Waiting for the first camera frame...",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            status = control.message
            if control.busy:
                status = "Arm action in progress; new m commands are ignored."
            cv2.putText(
                view,
                status,
                (15, CAMERA_SIZE[1] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("path06 two-place grasp cycle", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                if selected is None:
                    print("Move ignored: no valid target.", flush=True)
                elif control.submit(selected):
                    print(
                        f"Starting frozen grasp cycle: {selected.name} "
                        f"conf={selected.confidence:.3f}",
                        flush=True,
                    )
                else:
                    print("Move ignored: an action is already running or the controller is faulted.", flush=True)
            time.sleep(0.01)

        if control.fatal:
            print(f"Controller stopped for safety: {control.message}", flush=True)

    except KeyboardInterrupt:
        print("\nStopped by user.", flush=True)
    finally:
        if control is not None:
            control.stop()
            control.join(timeout=2.0)
        if vision is not None:
            vision.stop()
            vision.join(timeout=2.0)
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        gripper.disconnect()
        rtde.disconnect()

    return 0


if __name__ == "__main__":
    sys.exit(main())
