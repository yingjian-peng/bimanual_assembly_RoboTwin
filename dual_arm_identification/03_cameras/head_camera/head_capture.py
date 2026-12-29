"""固定头部 D435：采集固定在机械臂末端的棋盘格和配套 TCP 位姿。"""
from datetime import datetime, timezone
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from common.camera_io import HEAD_ARMS, HEAD_SAMPLE_COUNTS

HERE = Path(__file__).resolve().parent


def robot_state(robot):
    speed = np.asarray(robot.getActualTCPSpeed())
    if speed.shape != (6,) or not np.isfinite(speed).all() or np.linalg.norm(speed) > 0.001:
        return None
    return dict(tcp_pose=list(robot.getActualTCPPose()), q=list(robot.getActualQ()),
                robot_time=robot.getTimestamp(), host_time_ns=time.monotonic_ns())


def capture_stationary(pipe, robot):
    # 停稳后等待新帧，用拍摄前后的 TCP 位姿检查运动
    before = robot_state(robot)
    if before is None:
        return None
    pipe.wait_for_frames(5000)
    frames = pipe.wait_for_frames(5000)
    frame_time = time.monotonic_ns()
    after = robot_state(robot)
    if after is None:
        return None
    a = np.asarray(before["tcp_pose"], dtype=float)
    b = np.asarray(after["tcp_pose"], dtype=float)
    if not np.isfinite([a, b]).all():
        raise SystemExit("Invalid TCP pose.")
    rotation = cv2.Rodrigues(a[3:])[0].T @ cv2.Rodrigues(b[3:])[0]
    if np.linalg.norm(a[:3] - b[:3]) > 0.0002 or np.linalg.norm(cv2.Rodrigues(rotation)[0]) > 0.001:
        return None
    return frames, before, after, frame_time


def detect_board(image, points, nx, ny, pitch, K, dist):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, (nx, ny))
    if not found:
        return None

    # 用角点求标定板到彩色相机的变换
    ok, r, t = cv2.solvePnP(points, corners, K, dist)
    if not ok or t[2, 0] <= 0:
        return None
    T_C_P = np.eye(4)
    T_C_P[:3, :3] = cv2.Rodrigues(r)[0]
    T_C_P[:3, 3] = t.ravel()
    projected = cv2.projectPoints(points, r, t, K, dist)[0]
    errors = np.linalg.norm((projected - corners).reshape(-1, 2), axis=1)
    view = image.copy()
    cv2.drawChessboardCorners(view, (nx, ny), corners, True)
    cv2.drawFrameAxes(view, K, dist, r, t, 3 * pitch)
    return T_C_P, float(errors.mean()), view


def collect(model, split):
    arm = HEAD_ARMS[model]
    folder_root = HERE / "data" / model / split
    saved = list(folder_root.glob("*/sample.json"))
    limit = HEAD_SAMPLE_COUNTS[split]
    arm_config = HERE.parent / f"{arm}_camera/config/config.json"
    ip = json.loads(arm_config.read_text())["robot_ip"]
    if not ip:
        raise SystemExit(f"Set robot_ip in {arm_config} first.")
    count = len(saved)
    if count >= limit:
        raise SystemExit(f"Already saved {count}/{limit} {split} samples.")
    print(model, arm, "IP:", ip)

    # 读取第 02 步保存的内参和棋盘格规格
    info = json.loads((HERE / "config/factory.json").read_text(encoding="utf-8"))
    cfg = json.loads((HERE / "config/config.json").read_text(encoding="utf-8"))
    if info["role"] != "head_camera" or not cfg["serial"] or info["serial"] != cfg["serial"]:
        raise SystemExit("Camera mismatch. Check steps 01 and 02.")
    for stream in ("color", "depth"):
        if any(info[stream][k] != cfg[k] for k in ("width", "height", "fps")):
            raise SystemExit("Stream settings changed. Check steps 01 and 02.")
    K = np.asarray(info["color"]["K"], dtype=float)
    dist = np.asarray(info["color"]["coeffs"], dtype=float)
    if np.any(dist) and info["color"]["model"].split(".")[-1] != "brown_conrady":
        raise SystemExit("Unsupported camera distortion model.")
    board = json.loads((HERE.parent / "board.json").read_text(encoding="utf-8"))
    nx = board["board_squares_x"] - 1
    ny = board["board_squares_y"] - 1
    pitch = board["square_size_m"]
    if min(nx, ny) < 3 or not np.isfinite(pitch) or pitch <= 0:
        raise SystemExit("Invalid checkerboard dimensions.")

    # 棋盘格几何尺寸固定，每轮只生成一次角点坐标
    points = np.zeros((nx * ny, 3), np.float32)
    points[:, :2] = np.mgrid[:nx, :ny].T.reshape(-1, 2) * pitch

    if split == "validation":
        reference = json.loads((HERE / "results" / model / "extrinsics.json").read_text())
        if (reference["arm"] != arm or reference["robot_ip"] != ip
                or reference["config"] != cfg or reference["board"] != board):
            raise SystemExit("Calibration configuration changed.")
    for path in saved:
        row = json.loads(path.read_text())
        if (row["arm"] != arm or row["robot_ip"] != ip or row["serial"] != cfg["serial"]
                or row["board"] != board):
            raise SystemExit("Archive incompatible samples before continuing.")

    # 仅读取机械臂状态，不发送运动命令
    import pyrealsense2 as rs
    from rtde_receive import RTDEReceiveInterface

    pipe = rs.pipeline()
    settings = rs.config()
    settings.enable_device(cfg["serial"])
    settings.enable_stream(rs.stream.color, cfg["width"], cfg["height"], rs.format.bgr8, cfg["fps"])
    settings.enable_stream(rs.stream.depth, cfg["width"], cfg["height"], rs.format.z16, cfg["fps"])
    with ExitStack() as stack:
        robot = RTDEReceiveInterface(ip)
        stack.callback(robot.disconnect)
        pipe.start(settings)
        stack.callback(pipe.stop)
        stack.callback(cv2.destroyAllWindows)
        print("Move to a new pose, stop, then press Space. Press q to finish.")
        while count < limit:
            frames = pipe.wait_for_frames(5000)
            color = frames.get_color_frame()
            if not color:
                continue
            cv2.imshow("Head camera", np.asanyarray(color.get_data()))
            key = cv2.waitKey(1) & 255
            if key == ord("q"):
                return
            if key != ord(" "):
                continue

            shot = capture_stationary(pipe, robot)
            if shot is None:
                print("Wait for the arm to stop and retry.")
                continue
            frames, before, after, frame_time = shot
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if not color or not depth:
                continue
            image = np.asanyarray(color.get_data())
            detection = detect_board(image, points, nx, ny, pitch, K, dist)
            if detection is None:
                print("Could not estimate checkerboard pose. Retry.")
                continue
            T_C_P, mean_px, view = detection

            # 保存原图、角点图和第 05 步所需的两组位姿
            folder = folder_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            folder.mkdir(parents=True)
            sample = dict(id=folder.name, role="head_camera", split=split, serial=cfg["serial"])
            sample["board"] = board
            sample.update(model=model, arm=arm, robot_ip=ip, before=before, frame_host_time_ns=frame_time, **after)
            sample["T_C_P"] = T_C_P.tolist()
            sample["mean_px"] = mean_px
            for label, frame in (("color", color), ("depth", depth)):
                sample[label] = dict(number=frame.get_frame_number(), time_ms=frame.get_timestamp(),
                                     domain=str(frame.get_frame_timestamp_domain()))
            for name, pixels in (("color", image), ("depth", np.asanyarray(depth.get_data())), ("corners", view)):
                if not cv2.imwrite(str(folder / f"{name}.png"), pixels):
                    raise OSError(f"Could not save {name}.png")
            (folder / "sample.json").write_text(json.dumps(sample, indent=2, allow_nan=False), encoding="utf-8")
            count += 1
            print(f"{count}/{limit} saved to {folder}. Mean reprojection error: {mean_px:.3f} px")
