"""右腕 UR3e 眼在手上采集。棋盘板相对基座固定，相机随法兰移动。"""
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import time

import cv2
import numpy as np

from common.calibration import board_pose, ur_pose
from common.camera_io import board_parameters, check_profile, load_samples, read, rgb_parameters, save
from common.devices import robot_state

HERE = Path(__file__).resolve().parent
COUNTS = {"calibration": 18, "validation": 12}


def capture_pair(pipe, robot):
    # 机械臂停稳后取新帧，检查曝光前后的 TCP 位姿变化
    before = robot_state(robot)
    pipe.wait_for_frames(5000)
    frames = pipe.wait_for_frames(5000)
    frame_time = time.monotonic_ns()
    after = robot_state(robot)
    delta = np.linalg.inv(ur_pose(before["tcp_pose"])) @ ur_pose(after["tcp_pose"])
    if np.linalg.norm(delta[:3, 3]) > 0.0002 or np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]) > 0.001:
        raise ValueError("The arm moved during capture.")
    color = frames.get_color_frame()
    depth = frames.get_depth_frame()
    if not color or not depth:
        raise ValueError("Incomplete RGB-D frame pair.")
    sample = dict(before=before, frame_host_time_ns=frame_time, **after)
    images = {}
    for key, frame in (("color", color), ("depth", depth)):
        images[key] = np.asanyarray(frame.get_data()).copy()
        sample[key] = dict(number=frame.get_frame_number(), time_ms=frame.get_timestamp(),
                           domain=str(frame.get_frame_timestamp_domain()))
    return sample, images


def collect(split):
    # 检查右腕相机和 UR3e 连接配置
    info = read(HERE / "config/factory.json")
    cfg = check_profile("right_camera", info)
    if not cfg.get("robot_ip"):
        raise SystemExit("Set robot_ip in right_camera/config/config.json.")
    K, dist = rgb_parameters(info)
    board = read(HERE.parent / "board.json")
    geometry = board_parameters()
    folder = HERE / "data" / split
    target = COUNTS[split]
    count = len(load_samples("right_camera", split)) if any(folder.glob("*/sample.json")) else 0
    if count >= target:
        raise SystemExit(f"Already saved {count}/{target} samples.")
    if split == "validation":
        fit = read(HERE / "results/extrinsics.json")
        if fit["role"] != "right_camera" or fit["config"] != cfg or fit["board"] != board:
            raise SystemExit("Calibration configuration changed.")

    # 只读 RTDE，用户手动移动机械臂
    import pyrealsense2 as rs
    from rtde_receive import RTDEReceiveInterface

    pipe = rs.pipeline()
    settings = rs.config()
    settings.enable_device(cfg["serial"])
    settings.enable_stream(rs.stream.color, cfg["width"], cfg["height"], rs.format.bgr8, cfg["fps"])
    settings.enable_stream(rs.stream.depth, cfg["width"], cfg["height"], rs.format.z16, cfg["fps"])
    with ExitStack() as stack:
        robot = RTDEReceiveInterface(cfg["robot_ip"])
        stack.callback(robot.disconnect)
        pipe.start(settings)
        stack.callback(pipe.stop)
        stack.callback(cv2.destroyAllWindows)
        print(f"{count}/{target} saved. Keep the board fixed. Press Space after stopping, q to pause.")
        while count < target:
            color = pipe.wait_for_frames(5000).get_color_frame()
            if not color:
                continue
            cv2.imshow("Right wrist - UR3e", np.asanyarray(color.get_data()))
            key = cv2.waitKey(1) & 255
            if key == ord("q"):
                return
            if key != ord(" "):
                continue

            # 计算棋盘板到彩色相机的位姿，仅记录重投影误差
            try:
                sample, images = capture_pair(pipe, robot)
                pose, errors, images["corners"] = board_pose(
                    images["color"], K, dist, **geometry, annotate=True)
            except ValueError as exc:
                print("Capture skipped. Stop the arm and check the full board.", exc)
                continue

            sample["id"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            sample.update(role="right_camera", split=split, serial=cfg["serial"], board=board,
                          robot_ip=cfg["robot_ip"])
            sample["T_C_P"] = pose.tolist()
            sample["mean_px"] = float(errors.mean())
            path = folder / sample["id"]
            path.mkdir(parents=True)
            for name, image in images.items():
                if not cv2.imwrite(str(path / f"{name}.png"), image):
                    raise OSError(f"Failed to save {name}.png")
            save(path / "sample.json", sample)
            count += 1
            print(f"{count}/{target} saved to {path}. Mean reprojection error: {errors.mean():.3f} px")
