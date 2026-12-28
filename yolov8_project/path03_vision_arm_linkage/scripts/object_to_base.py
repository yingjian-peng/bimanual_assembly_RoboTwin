"""YOLO + D435 + UR RTDE: report object coordinates in TCP/base frames."""

from __future__ import annotations

import importlib.util
import os
import socket
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
VISION_ROOT = REPO_ROOT / "path01_vision"
HANDEYE_ROOT = REPO_ROOT / "path02_handeye"
DEFAULT_MODEL = VISION_ROOT / "models" / "best.pt"
DEFAULT_HANDEYE = HANDEYE_ROOT / "data" / "results" / "handeye_result_numpy.py"

ROBOT_IP = "192.168.1.102"
RTDE_PORT = 30004
RTDE_FREQUENCY = 10
URSCRIPT_PORT = 30002

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
INITIAL_TCP_XYZ = (-0.40, 0.20, 0.45)
INITIAL_MOVE_ACCELERATION = 0.30
INITIAL_MOVE_VELOCITY = 0.10
INITIAL_MAX_MOVE_M = 0.25
INITIAL_SETTLE_TIMEOUT_SEC = 15.0
INITIAL_POSITION_TOLERANCE_M = 0.003
TARGET_MAX_MOVE_M = 0.25
TARGET_TCP_Z = INITIAL_TCP_XYZ[2]

PREDICT_CONF = 0.25
VALID_CONF = 0.80
DEPTH_ROI_RATIO = 0.50
DEPTH_SAMPLE_STEP = 4
PRINT_INTERVAL_SEC = 0.5

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
MPLCONFIGDIR = ROOT / ".matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
try:
    from ultralytics import YOLO
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Ultralytics/PyTorch is not available in the active environment. "
        "Install PyTorch first, then run: "
        "python -m pip install -r requirements-ubuntu22.04.txt"
    ) from exc


def load_handeye_matrix(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing hand-eye result: {path}")

    spec = importlib.util.spec_from_file_location("handeye_result_numpy", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load hand-eye result: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    matrix = np.asarray(module.T_camera_to_tcp, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"Invalid hand-eye matrix: {path}")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"Hand-eye matrix must be homogeneous: {path}")
    return matrix


def connect_rtde(host: str, port: int, frequency: int):
    try:
        from rtde_receive import RTDEReceiveInterface

        return "ur-rtde", RTDEReceiveInterface(host)
    except ImportError:
        pass

    try:
        import rtde.rtde as rtde
    except ImportError as exc:
        raise SystemExit(
            "Missing a UR RTDE Python client. Install one of these first:\n"
            "python -m pip install ur-rtde\n"
            "or install the official RTDE Python client library."
        ) from exc

    client = rtde.RTDE(host, port)
    client.connect()
    client.get_controller_version()
    if not client.send_output_setup(["actual_TCP_pose"], ["VECTOR6D"], frequency=frequency):
        client.disconnect()
        raise RuntimeError("RTDE output setup failed for actual_TCP_pose")
    if not client.send_start():
        client.disconnect()
        raise RuntimeError("RTDE synchronization failed to start")
    return "official-rtde", client


def read_tcp_pose(rtde_connection) -> np.ndarray:
    mode, rtde_client = rtde_connection
    if mode == "ur-rtde":
        pose = np.asarray(rtde_client.getActualTCPPose(), dtype=np.float64)
    else:
        state = rtde_client.receive()
        if state is None or not hasattr(state, "actual_TCP_pose"):
            raise RuntimeError("No actual_TCP_pose received from RTDE")
        pose = np.asarray(state.actual_TCP_pose, dtype=np.float64)
    if pose.size != 6:
        raise RuntimeError(f"Bad actual_TCP_pose: {pose}")
    return pose


def read_base_tcp_matrix(rtde_connection) -> np.ndarray:
    pose = read_tcp_pose(rtde_connection)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3], _ = cv2.Rodrigues(pose[3:].reshape(3, 1))
    T[:3, 3] = pose[:3]
    return T


class UrscriptMover:
    """Send one explicitly confirmed URScript move."""

    def __init__(self, host: str, port: int, acceleration: float, velocity: float, timeout: float = 3.0) -> None:
        self.host = host
        self.port = int(port)
        self.acceleration = float(acceleration)
        self.velocity = float(velocity)
        self.timeout = float(timeout)

    def move_linear(self, target_pose: np.ndarray) -> None:
        pose = np.asarray(target_pose, dtype=np.float64).reshape(-1)
        if pose.size != 6 or not np.all(np.isfinite(pose)):
            raise ValueError(f"Target pose must contain six finite values: {target_pose}")

        pose_text = ", ".join(f"{float(value):.8f}" for value in pose)
        script = (
            "def vision_initial_pose():\n"
            f"  target_pose = p[{pose_text}]\n"
            f"  movel(target_pose, a={self.acceleration:.5f}, v={self.velocity:.5f})\n"
            "end\n"
        )

        with socket.create_connection((self.host, self.port), timeout=self.timeout) as conn:
            conn.sendall(script.encode("ascii"))


def wait_for_pose(
    rtde_connection,
    target_pose: np.ndarray,
    timeout_sec: float,
    position_tolerance_m: float,
    label: str,
) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while time.monotonic() <= deadline:
        current_pose = read_tcp_pose(rtde_connection)
        position_error = float(np.linalg.norm(current_pose[:3] - target_pose[:3]))
        if position_error <= float(position_tolerance_m):
            print(f"{label} reached; position error={position_error:.4f} m.", flush=True)
            return True
        time.sleep(0.10)

    current_pose = read_tcp_pose(rtde_connection)
    position_error = float(np.linalg.norm(current_pose[:3] - target_pose[:3]))
    print(
        f"{label} wait timed out; final position error={position_error:.4f} m.",
        flush=True,
    )
    return False


def camera_point_from_detection(depth_frame, intrinsics, box: np.ndarray):
    x1, y1, x2, y2 = [int(v) for v in box]
    cx = int(round((x1 + x2) / 2.0))
    cy = int(round((y1 + y2) / 2.0))
    half_w = max(2, int((x2 - x1) * DEPTH_ROI_RATIO / 2.0))
    half_h = max(2, int((y2 - y1) * DEPTH_ROI_RATIO / 2.0))

    left = max(0, cx - half_w)
    right = min(depth_frame.get_width() - 1, cx + half_w)
    top = max(0, cy - half_h)
    bottom = min(depth_frame.get_height() - 1, cy + half_h)

    depths = []
    for y in range(top, bottom + 1, DEPTH_SAMPLE_STEP):
        for x in range(left, right + 1, DEPTH_SAMPLE_STEP):
            depth_m = depth_frame.get_distance(x, y)
            if depth_m > 0:
                depths.append(depth_m)
    if not depths:
        return None

    depth_m = float(np.median(depths))
    point = rs.rs2_deproject_pixel_to_point(intrinsics, [float(cx), float(cy)], depth_m)
    return np.asarray([point[0], point[1], point[2], 1.0], dtype=np.float64), (cx, cy)


def draw_tcp_result(image: np.ndarray, center, box, name: str, confidence: float, p_tcp: np.ndarray) -> None:
    x1, y1, _, _ = [int(v) for v in box]
    y = max(20, y1 - 26)
    cv2.drawMarker(image, center, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
    cv2.circle(image, center, 3, (0, 255, 255), -1)
    cv2.putText(image, f"{name} {confidence:.2f}", (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
    cv2.putText(
        image,
        f"tcp=({p_tcp[0]:.3f}, {p_tcp[1]:.3f}, {p_tcp[2]:.3f})m",
        (x1, y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        1,
    )


def close_rtde(rtde_connection) -> None:
    mode, rtde_client = rtde_connection
    if mode == "official-rtde":
        try:
            rtde_client.send_pause()
        except Exception:
            pass
    rtde_client.disconnect()


def main() -> None:
    model_path = DEFAULT_MODEL
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    T_camera_to_tcp = load_handeye_matrix(DEFAULT_HANDEYE)
    model = YOLO(str(model_path))

    print(f"Connecting UR RTDE: {ROBOT_IP}:{RTDE_PORT}", flush=True)
    rtde = connect_rtde(ROBOT_IP, RTDE_PORT, RTDE_FREQUENCY)
    print("RTDE connected.", flush=True)
    startup_pose = read_tcp_pose(rtde)
    initial_pose = startup_pose.copy()
    initial_pose[:3] = INITIAL_TCP_XYZ
    initial_delta = initial_pose[:3] - startup_pose[:3]
    initial_distance = float(np.linalg.norm(initial_delta))
    print(
        "Initial target XYZ (base): "
        f"({initial_pose[0]:.4f}, {initial_pose[1]:.4f}, {initial_pose[2]:.4f}) m",
        flush=True,
    )
    print(
        "Initial target keeps current TCP orientation: "
        f"rx={initial_pose[3]:.4f}, ry={initial_pose[4]:.4f}, rz={initial_pose[5]:.4f} rad",
        flush=True,
    )
    if INITIAL_MAX_MOVE_M > 0 and initial_distance > INITIAL_MAX_MOVE_M:
        print(
            f"Initial move is blocked: distance={initial_distance:.4f} m "
            f"exceeds max={INITIAL_MAX_MOVE_M:.4f} m.",
            flush=True,
        )
        close_rtde(rtde)
        return

    mover = UrscriptMover(
        ROBOT_IP,
        URSCRIPT_PORT,
        INITIAL_MOVE_ACCELERATION,
        INITIAL_MOVE_VELOCITY,
    )

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, CAMERA_WIDTH, CAMERA_HEIGHT, rs.format.z16, CAMERA_FPS)
    config.enable_stream(rs.stream.color, CAMERA_WIDTH, CAMERA_HEIGHT, rs.format.bgr8, CAMERA_FPS)
    try:
        profile = pipeline.start(config)
    except Exception:
        # 相机启动失败时不要遗留 RTDE 会话。
        close_rtde(rtde)
        raise
    align = rs.align(rs.stream.color)
    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    print(f"RealSense started: {CAMERA_WIDTH}x{CAMERA_HEIGHT}@{CAMERA_FPS}", flush=True)
    print("Press m for the initial pose, then press m again to move to the selected target; q to quit.", flush=True)

    last_print_time = 0.0
    initial_move_confirmed = False
    selected_target_base = None
    selected_target_name = ""
    selected_target_confidence = 0.0
    try:
        cv2.namedWindow("object tcp coordinates", cv2.WINDOW_NORMAL)
        while True:
            frames = align.process(pipeline.wait_for_frames())
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color = np.asanyarray(color_frame.get_data())
            if not initial_move_confirmed:
                view = color.copy()
                cv2.putText(
                    view,
                    "Press m to move to initial pose",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    view,
                    "q: quit without moving",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("object tcp coordinates", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m"):
                    try:
                        print(
                            "Sending initial move: "
                            f"target=({initial_pose[0]:.5f}, {initial_pose[1]:.5f}, {initial_pose[2]:.5f}) "
                            f"delta=({initial_delta[0]:.5f}, {initial_delta[1]:.5f}, {initial_delta[2]:.5f})",
                            flush=True,
                        )
                        mover.move_linear(initial_pose)
                        print("Initial move command sent.", flush=True)
                        initial_move_confirmed = wait_for_pose(
                            rtde,
                            initial_pose,
                            INITIAL_SETTLE_TIMEOUT_SEC,
                            INITIAL_POSITION_TOLERANCE_M,
                            "Initial pose",
                        )
                        if not initial_move_confirmed:
                            print("Detection is still paused; press m to retry the initial move.", flush=True)
                    except Exception as exc:
                        print(f"Initial move failed: {exc}", flush=True)
                continue

            result = model.predict(color, conf=PREDICT_CONF, verbose=False)[0]
            view = result.plot()
            selected_target_base = None
            selected_target_name = ""
            selected_target_confidence = 0.0

            boxes = result.boxes
            for box, cls_id, confidence in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()):
                if confidence <= VALID_CONF:
                    continue

                point = camera_point_from_detection(depth_frame, intrinsics, box)
                if point is None:
                    continue

                p_camera, center = point
                p_tcp = T_camera_to_tcp @ p_camera
                p_base = read_base_tcp_matrix(rtde) @ p_tcp
                if not np.all(np.isfinite(p_tcp)) or not np.all(np.isfinite(p_base)):
                    continue
                name = model.names[int(cls_id)]
                draw_tcp_result(view, center, box, name, float(confidence), p_tcp)
                if float(confidence) > selected_target_confidence:
                    selected_target_base = p_base.copy()
                    selected_target_name = str(name)
                    selected_target_confidence = float(confidence)

                now = time.time()
                if now - last_print_time >= PRINT_INTERVAL_SEC:
                    print(
                        f"{name} conf={float(confidence):.2f} "
                        f"camera=({p_camera[0]:.4f}, {p_camera[1]:.4f}, {p_camera[2]:.4f})m "
                        f"tcp=({p_tcp[0]:.4f}, {p_tcp[1]:.4f}, {p_tcp[2]:.4f})m "
                        f"base=({p_base[0]:.4f}, {p_base[1]:.4f}, {p_base[2]:.4f})m",
                        flush=True,
                    )
                    last_print_time = now

            if selected_target_base is not None:
                cv2.putText(
                    view,
                    f"m: move {selected_target_name} to base xy, z={TARGET_TCP_Z:.3f}m",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    view,
                    "m: no valid target",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("object tcp coordinates", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key != ord("m"):
                continue
            if selected_target_base is None:
                print("Target move ignored: no valid target detected.", flush=True)
                continue

            target_pose = initial_pose.copy()
            target_pose[:3] = [
                selected_target_base[0],
                selected_target_base[1],
                TARGET_TCP_Z,
            ]
            current_pose = read_tcp_pose(rtde)
            target_delta = target_pose[:3] - current_pose[:3]
            target_distance = float(np.linalg.norm(target_delta))
            if TARGET_MAX_MOVE_M > 0 and target_distance > TARGET_MAX_MOVE_M:
                print(
                    f"Target move blocked: distance={target_distance:.4f} m "
                    f"exceeds max={TARGET_MAX_MOVE_M:.4f} m.",
                    flush=True,
                )
                continue

            try:
                print(
                    f"Sending target move for {selected_target_name}: "
                    f"target=({target_pose[0]:.5f}, {target_pose[1]:.5f}, {target_pose[2]:.5f}) "
                    f"delta=({target_delta[0]:.5f}, {target_delta[1]:.5f}, {target_delta[2]:.5f})",
                    flush=True,
                )
                mover.move_linear(target_pose)
                # 命令发送成功不等于机械臂已到位；超时后禁止继续发送目标动作。
                reached = wait_for_pose(
                    rtde,
                    target_pose,
                    INITIAL_SETTLE_TIMEOUT_SEC,
                    INITIAL_POSITION_TOLERANCE_M,
                    f"Target {selected_target_name} pose",
                )
                if not reached:
                    print(
                        "Target move timed out; no further target move will be sent "
                        "until the operator checks the robot.",
                        flush=True,
                    )
                    break
            except Exception as exc:
                print(f"Target move failed: {exc}", flush=True)
    finally:
        pipeline.stop()
        close_rtde(rtde)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
