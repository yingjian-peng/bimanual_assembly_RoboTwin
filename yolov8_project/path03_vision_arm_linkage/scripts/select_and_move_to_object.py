"""Select one detected object, transform its coordinates, and move a UR robot.

The program is intentionally manual:

    m  send one move command for the currently selected object
    q  quit

Automatic robot motion is never started by the detection loop.  The selected
object is chosen by:

1. confidence, highest first;
2. distance from the TCP origin in the TCP x-y plane, nearest first when
   confidence values are equal.

The TCP z value is read once when the program starts and remains fixed for
the whole run. The camera is assumed to be eye-in-hand and the hand-eye
result must contain T_camera_to_tcp.
"""

from __future__ import annotations

import importlib.util
import math
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pyrealsense2 as rs


SCRIPT_DIR = Path(__file__).resolve().parent
LINKAGE_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = LINKAGE_ROOT.parent
VISION_ROOT = PROJECT_ROOT / "path01_vision"
HANDEYE_ROOT = PROJECT_ROOT / "path02_handeye"
DEFAULT_MODEL = VISION_ROOT / "models" / "best.pt"
DEFAULT_HANDEYE = HANDEYE_ROOT / "data" / "results" / "handeye_result_numpy.py"

ROBOT_IP = "192.168.1.102"
RTDE_PORT = 30004
RTDE_FREQUENCY = 10
URSCRIPT_PORT = 30002

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

PREDICT_CONFIDENCE = 0.25
VALID_CONFIDENCE = 0.80
DEPTH_ROI_RATIO = 0.50
DEPTH_SAMPLE_STEP = 4
FIXED_TCP_Z = 0.45
MAX_MOVE_M = 0.25
MOVE_ACCELERATION = 0.30
MOVE_VELOCITY = 0.10
MOVE_COOLDOWN_SEC = 2.0
MOVE_TIMEOUT_SEC = 15.0
MOVE_TOLERANCE_M = 0.004

os.environ.setdefault("YOLO_CONFIG_DIR", str(LINKAGE_ROOT / ".ultralytics"))
MPLCONFIGDIR = LINKAGE_ROOT / ".matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
try:
    from ultralytics import YOLO  # noqa: E402
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Ultralytics/PyTorch is not available in the active environment. "
        "Install PyTorch first, then run: "
        "python -m pip install -r requirements-ubuntu22.04.txt"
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

    def __init__(self, host: str, port: int, frequency: int) -> None:
        self.host = host
        self.port = int(port)
        self.frequency = int(frequency)
        self.client = None
        self.mode = ""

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

        client = rtde.RTDE(self.host, self.port)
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
    """Send a single URScript move through the robot's secondary interface."""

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

    def move_linear(self, target_pose: Sequence[float]) -> None:
        pose = np.asarray(target_pose, dtype=np.float64).reshape(-1)
        if pose.size != 6 or not np.all(np.isfinite(pose)):
            raise ValueError(f"Target pose must contain six finite values: {target_pose}")

        pose_text = ", ".join(f"{float(value):.8f}" for value in pose)
        script = (
            "def vision_move_to_object():\n"
            f"  target_pose = p[{pose_text}]\n"
            f"  movel(target_pose, a={self.acceleration:.5f}, v={self.velocity:.5f})\n"
            "end\n"
        )

        with socket.create_connection((self.host, self.port), timeout=self.timeout) as conn:
            conn.sendall(script.encode("ascii"))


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


def transform_to_pose(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    rvec, _ = cv2.Rodrigues(transform[:3, :3])
    return np.r_[transform[:3, 3], rvec.reshape(3)]


def camera_point_from_detection(
    depth_frame,
    intrinsics,
    box: np.ndarray,
) -> Optional[Tuple[np.ndarray, Tuple[int, int]]]:
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    width = depth_frame.get_width()
    height = depth_frame.get_height()

    center_x = int(round((x1 + x2) / 2.0))
    center_y = int(round((y1 + y2) / 2.0))
    half_width = max(2, int((x2 - x1) * DEPTH_ROI_RATIO / 2.0))
    half_height = max(2, int((y2 - y1) * DEPTH_ROI_RATIO / 2.0))

    left = max(0, center_x - half_width)
    right = min(width - 1, center_x + half_width)
    top = max(0, center_y - half_height)
    bottom = min(height - 1, center_y + half_height)

    depths: List[float] = []
    for y in range(top, bottom + 1, DEPTH_SAMPLE_STEP):
        for x in range(left, right + 1, DEPTH_SAMPLE_STEP):
            depth_m = float(depth_frame.get_distance(x, y))
            if depth_m > 0.0 and math.isfinite(depth_m):
                depths.append(depth_m)

    if not depths:
        return None

    depth_m = float(np.median(np.asarray(depths, dtype=np.float64)))
    point = rs.rs2_deproject_pixel_to_point(
        intrinsics,
        [float(center_x), float(center_y)],
        depth_m,
    )
    point_camera = np.asarray([point[0], point[1], point[2], 1.0], dtype=np.float64)
    return point_camera, (center_x, center_y)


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
    if not candidates:
        return None
    return min(candidates, key=lambda item: (-item.confidence, item.tcp_xy_distance))


def build_target_pose(
    current_pose: np.ndarray,
    object_base_point: np.ndarray,
    fixed_tcp_z: float,
) -> np.ndarray:
    target = np.asarray(current_pose, dtype=np.float64).copy()
    target[0] = float(object_base_point[0])
    target[1] = float(object_base_point[1])
    target[2] = float(fixed_tcp_z)
    return target


def wait_for_pose(
    rtde: RtdeReceiveAdapter,
    target_pose: np.ndarray,
    timeout_sec: float,
    tolerance_m: float,
) -> bool:
    """确认机械臂到位后才允许下一次人工触发。"""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() <= deadline:
        current = rtde.get_tcp_pose()
        error = float(np.linalg.norm(current[:3] - target_pose[:3]))
        if error <= tolerance_m:
            return True
        time.sleep(0.10)
    return False


def draw_selected_detection(
    image: np.ndarray,
    detection: Optional[Detection],
    current_pose: Optional[np.ndarray],
    target_pose: Optional[np.ndarray],
    last_message: str,
) -> np.ndarray:
    view = image.copy()

    if detection is not None:
        x1, y1, x2, y2 = [int(round(value)) for value in detection.box]
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.drawMarker(
            view,
            detection.center,
            (0, 0, 255),
            cv2.MARKER_CROSS,
            20,
            2,
        )
        cv2.circle(view, detection.center, 4, (0, 255, 255), -1)

        text_lines = [
            f"SELECTED {detection.name} conf={detection.confidence:.3f}",
            f"tcp_xy_distance={detection.tcp_xy_distance:.4f} m",
            "tcp=({:.4f}, {:.4f}, {:.4f}) m".format(*detection.tcp_point[:3]),
            "base=({:.4f}, {:.4f}, {:.4f}) m".format(*detection.base_point[:3]),
        ]
    else:
        text_lines = ["No valid target"]

    if current_pose is not None:
        text_lines.append(
            "current_tcp=({:.4f}, {:.4f}, {:.4f}) m".format(*current_pose[:3])
        )
    if target_pose is not None:
        delta = target_pose[:3] - current_pose[:3] if current_pose is not None else np.zeros(3)
        text_lines.append("delta=({:.4f}, {:.4f}, {:.4f}) m".format(*delta))

    text_lines.extend(
        [
            "m: move once | q: quit",
            last_message,
        ]
    )

    y = 30
    for index, line in enumerate(text_lines):
        color = (0, 255, 0) if index == 0 and detection is not None else (255, 255, 255)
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
        y += 26
    return view


def main() -> None:
    model_path = DEFAULT_MODEL.resolve()
    handeye_path = DEFAULT_HANDEYE.resolve()
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    T_camera_to_tcp = load_handeye_matrix(handeye_path)
    model = YOLO(str(model_path))
    rtde = RtdeReceiveAdapter(ROBOT_IP, RTDE_PORT, RTDE_FREQUENCY)
    mover = UrscriptMover(
        ROBOT_IP,
        URSCRIPT_PORT,
        MOVE_ACCELERATION,
        MOVE_VELOCITY,
    )

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(
        rs.stream.depth,
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        rs.format.z16,
        CAMERA_FPS,
    )
    config.enable_stream(
        rs.stream.color,
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        rs.format.bgr8,
        CAMERA_FPS,
    )

    selected: Optional[Detection] = None
    current_pose: Optional[np.ndarray] = None
    target_pose: Optional[np.ndarray] = None
    last_message = "Waiting for a valid target."
    last_move_time = -float("inf")

    print(f"Connecting RTDE: {ROBOT_IP}:{RTDE_PORT}", flush=True)
    rtde.connect()
    print(f"RTDE connected ({rtde.mode}).", flush=True)
    print(
        f"Fixed TCP height in base frame: z={FIXED_TCP_Z:.4f} m.",
        flush=True,
    )
    print(f"Starting RealSense: {CAMERA_WIDTH}x{CAMERA_HEIGHT}@{CAMERA_FPS}", flush=True)
    try:
        profile = pipeline.start(config)
    except Exception:
        # 相机启动失败时也要释放已经建立的 RTDE 连接。
        rtde.disconnect()
        raise
    align = rs.align(rs.stream.color)
    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    print("Ready. Press m to move once, q to quit.", flush=True)

    try:
        cv2.namedWindow("select and move to object", cv2.WINDOW_NORMAL)

        while True:
            frames = align.process(pipeline.wait_for_frames())
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color = np.asanyarray(color_frame.get_data())
            try:
                current_pose = rtde.get_tcp_pose()
            except Exception as exc:
                last_message = f"TCP read failed: {exc}"
                cv2.imshow(
                    "select and move to object",
                    draw_selected_detection(color, None, None, None, last_message),
                )
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            T_base_tcp = pose_to_transform(current_pose)
            result = model.predict(
                color,
                conf=PREDICT_CONFIDENCE,
                verbose=False,
            )[0]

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

            selected = select_detection(candidates)
            if selected is not None:
                target_pose = build_target_pose(
                    current_pose,
                    selected.base_point,
                    FIXED_TCP_Z,
                )
                last_message = "Target selected. Press m to send one move."
            else:
                target_pose = None
                last_message = "No target above valid confidence/depth threshold."

            view = draw_selected_detection(
                color,
                selected,
                current_pose,
                target_pose,
                last_message,
            )
            cv2.imshow("select and move to object", view)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key != ord("m"):
                continue
            if selected is None or target_pose is None or current_pose is None:
                last_message = "Move ignored: no valid target."
                continue

            now = time.monotonic()
            if now - last_move_time < MOVE_COOLDOWN_SEC:
                remaining = MOVE_COOLDOWN_SEC - (now - last_move_time)
                last_message = f"Move ignored: wait {remaining:.1f} s."
                continue

            delta = target_pose[:3] - current_pose[:3]
            move_distance = float(np.linalg.norm(delta))
            if MAX_MOVE_M > 0 and move_distance > MAX_MOVE_M:
                last_message = (
                    f"Move blocked: delta={move_distance:.3f} m exceeds "
                    f"max={MAX_MOVE_M:.3f} m."
                )
                print(last_message, flush=True)
                continue

            try:
                print(
                    "Sending move: target=({:.5f}, {:.5f}, {:.5f}) "
                    "delta=({:.5f}, {:.5f}, {:.5f})".format(
                        *target_pose[:3],
                        *delta,
                    ),
                    flush=True,
                )
                mover.move_linear(target_pose)
                last_move_time = now
                # URScript 发送成功只代表“命令已交给控制器”，这里还要确认实际 TCP 到位。
                if wait_for_pose(rtde, target_pose, MOVE_TIMEOUT_SEC, MOVE_TOLERANCE_M):
                    last_message = "Move completed; ready for the next command."
                else:
                    # 超时后不再接受下一次动作，直到操作者确认现场状态并重启程序。
                    last_message = "Move timed out; motion is blocked for safety."
                    print(last_message, flush=True)
                    break
            except Exception as exc:
                last_message = f"Move failed: {exc}"
                print(last_message, flush=True)
                # 通信或运动异常后不再自动尝试下一次动作，避免状态未知时继续移动。
                break
    finally:
        try:
            pipeline.stop()
        finally:
            rtde.disconnect()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
