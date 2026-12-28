"""Capture chessboard hand-eye samples without ROS2.

Keys:
    s  save current valid sample
    d  discard the last saved sample
    q  quit
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyrealsense2 as rs

from common import (
    board_inner_corners,
    draw_chessboard_detection,
    ensure_data_dirs,
    find_chessboard_corners,
    get_section_config,
    load_yaml_config,
    matrix_to_flat,
    resolve_data_root,
    save_intrinsics_npz_and_yaml,
    ur_pose_to_transform,
)


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "handeye_windows.yaml"
WINDOW_NAME = "HandEye Capture"


class RtdeReceiveAdapter:
    """Read UR TCP pose from either ur-rtde or the official RTDE client."""

    def __init__(self, host: str, port: int = 30004, frequency: int = 10) -> None:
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
            raise SystemExit(
                "Missing RTDE library. Install one of these in the yolov8 env:\n"
                "pip install ./RTDE_Python_Client_Library-main\n"
                "python -m pip install ur-rtde"
            ) from exc

        client = rtde.RTDE(self.host, self.port)
        client.connect()
        client.get_controller_version()
        if not client.send_output_setup(["actual_TCP_pose"], ["VECTOR6D"], frequency=self.frequency):
            client.disconnect()
            raise RuntimeError("RTDE output setup failed for actual_TCP_pose")
        if not client.send_start():
            client.disconnect()
            raise RuntimeError("RTDE synchronization failed to start")
        self.client = client
        self.mode = "official-rtde"

    def get_tcp_pose(self) -> List[float]:
        if self.client is None:
            raise RuntimeError("RTDE client is not connected")
        if self.mode == "ur-rtde":
            return [float(v) for v in self.client.getActualTCPPose()]

        state = self.client.receive()
        if state is None or not hasattr(state, "actual_TCP_pose"):
            raise RuntimeError("No actual_TCP_pose received from RTDE")
        return [float(v) for v in state.actual_TCP_pose]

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


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    known, _ = pre_parser.parse_known_args()
    cfg = get_section_config(load_yaml_config(known.config), "capture")

    parser = argparse.ArgumentParser(description="Capture UR5 + D435 chessboard hand-eye samples.")
    parser.add_argument("--config", default=known.config)
    parser.add_argument("--robot-ip", default=cfg.get("robot_ip", "192.168.1.102"))
    parser.add_argument("--rtde-port", type=int, default=int(cfg.get("rtde_port", 30004)))
    parser.add_argument("--rtde-frequency", type=int, default=int(cfg.get("rtde_frequency", 10)))
    parser.add_argument("--camera-width", type=int, default=int(cfg.get("camera_width", 640)))
    parser.add_argument("--camera-height", type=int, default=int(cfg.get("camera_height", 480)))
    parser.add_argument("--camera-fps", type=int, default=int(cfg.get("camera_fps", 30)))
    parser.add_argument("--board-squares-x", type=int, default=int(cfg.get("board_squares_x", 12)))
    parser.add_argument("--board-squares-y", type=int, default=int(cfg.get("board_squares_y", 9)))
    parser.add_argument("--square-size-m", type=float, default=float(cfg.get("square_size_m", 0.010)))
    parser.add_argument("--data-root", default=str(cfg.get("data_root", "")))
    parser.add_argument("--samples-filename", default=str(cfg.get("samples_filename", "samples.csv")))
    parser.add_argument("--min-sharpness-score", type=float, default=float(cfg.get("min_sharpness_score", 80.0)))
    parser.add_argument("--capture-burst-size", type=int, default=int(cfg.get("capture_burst_size", 5)))
    parser.add_argument("--capture-frame-delay-sec", type=float, default=float(cfg.get("capture_frame_delay_sec", 0.03)))
    parser.add_argument("--camera-warmup-frames", type=int, default=int(cfg.get("camera_warmup_frames", 20)))
    parser.add_argument("--calibration-window-scale", type=float, default=0.75)
    parser.add_argument("--validation", action="store_true", help="Save samples into data/validation instead.")
    return parser.parse_args()


class HandEyeCaptureApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.pattern_size = board_inner_corners(args.board_squares_x, args.board_squares_y)
        self.data_root = resolve_data_root(args.data_root)
        ensure_data_dirs(self.data_root)
        samples_filename = args.samples_filename
        if args.validation and samples_filename == "samples.csv":
            samples_filename = "validation_samples.csv"
        pose_dir = Path("validation") / "poses" if args.validation else Path("poses")
        self.raw_dir_rel = Path("validation") / "images" / "raw" if args.validation else Path("images") / "raw"
        self.annotated_dir_rel = (
            Path("validation") / "images" / "annotated_capture"
            if args.validation
            else Path("images") / "annotated_capture"
        )
        self.samples_path = self.data_root / pose_dir / samples_filename
        self.sample_count = self._load_existing_sample_count()

        self.pipeline: Optional[rs.pipeline] = None
        self.rtde_receive: Optional[RtdeReceiveAdapter] = None

    def run(self) -> None:
        print(f"Connecting UR RTDE: {self.args.robot_ip}:{self.args.rtde_port}", flush=True)
        self._connect_robot()
        print(f"Starting RealSense: {self.args.camera_width}x{self.args.camera_height}@{self.args.camera_fps}", flush=True)
        self._start_camera()
        mode = "validation" if self.args.validation else "calibration"
        print(f"Mode: {mode}")
        print(f"Data root: {self.data_root}")
        print("Keys: s=save valid sample, d=discard last sample, q=quit")

        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(
                WINDOW_NAME,
                int(self.args.camera_width * self.args.calibration_window_scale),
                int(self.args.camera_height * self.args.calibration_window_scale),
            )

            while True:
                image_bgr, camera_matrix, dist_coeffs, sharpness_score = self._read_best_frame(1)
                if image_bgr is None:
                    continue

                found, corners, _ = find_chessboard_corners(image_bgr, self.pattern_size, True)
                sharpness_ok = sharpness_score >= self.args.min_sharpness_score
                status = "ok" if sharpness_ok else "blur"
                annotated = draw_chessboard_detection(
                    image_bgr,
                    self.pattern_size,
                    corners,
                    found,
                    text_lines=[
                        f"samples: {self.sample_count}",
                        f"sharpness: {sharpness_score:.1f} ({status})",
                        "keys: s save | d discard last | q quit",
                    ],
                )
                cv2.imshow(WINDOW_NAME, annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("d"):
                    self._discard_last_sample()
                if key == ord("s"):
                    self._capture_one_sample()
        finally:
            self._stop()

    def _connect_robot(self) -> None:
        try:
            self.rtde_receive = RtdeReceiveAdapter(
                self.args.robot_ip,
                port=self.args.rtde_port,
                frequency=self.args.rtde_frequency,
            )
            self.rtde_receive.connect()
            print(f"Connected to UR RTDE: {self.args.robot_ip} ({self.rtde_receive.mode})")
        except Exception as exc:
            raise SystemExit(f"Failed to connect UR robot at {self.args.robot_ip}: {exc}") from exc

    def _start_camera(self) -> None:
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(
            rs.stream.color,
            self.args.camera_width,
            self.args.camera_height,
            rs.format.bgr8,
            self.args.camera_fps,
        )
        profile = self.pipeline.start(config)
        self._warmup_camera()
        device = profile.get_device()
        print(f"RealSense: {device.get_info(rs.camera_info.name)}")

    def _warmup_camera(self) -> None:
        if self.pipeline is None:
            return
        for _ in range(max(0, self.args.camera_warmup_frames)):
            try:
                self.pipeline.wait_for_frames(timeout_ms=1000)
            except Exception:
                break

    def _read_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        if self.pipeline is None:
            return None, None, None
        frames = self.pipeline.wait_for_frames(timeout_ms=1000)
        color_frame = frames.get_color_frame()
        if not color_frame:
            return None, None, None

        intr = color_frame.profile.as_video_stream_profile().intrinsics
        camera_matrix = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_coeffs = np.asarray(intr.coeffs, dtype=np.float64).reshape(-1)
        image_bgr = np.asanyarray(color_frame.get_data())
        return image_bgr, camera_matrix, dist_coeffs

    def _read_best_frame(
        self,
        burst_size: int,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], float]:
        best_image = None
        best_camera_matrix = None
        best_dist_coeffs = None
        best_score = -1.0
        for index in range(max(1, burst_size)):
            image_bgr, camera_matrix, dist_coeffs = self._read_frame()
            if image_bgr is None:
                continue
            score = self._sharpness_score(image_bgr)
            if score > best_score:
                best_image = image_bgr
                best_camera_matrix = camera_matrix
                best_dist_coeffs = dist_coeffs
                best_score = score
            if index + 1 < burst_size and self.args.capture_frame_delay_sec > 0:
                time.sleep(self.args.capture_frame_delay_sec)
        if best_score < 0:
            return None, None, None, 0.0
        return best_image, best_camera_matrix, best_dist_coeffs, best_score

    @staticmethod
    def _sharpness_score(image_bgr: np.ndarray) -> float:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _capture_one_sample(self) -> None:
        image_bgr, camera_matrix, dist_coeffs, sharpness_score = self._read_best_frame(self.args.capture_burst_size)
        if image_bgr is None or camera_matrix is None or dist_coeffs is None:
            print("Capture rejected: failed to read RealSense frame")
            return

        found, corners, _ = find_chessboard_corners(image_bgr, self.pattern_size, True)
        if not found or corners is None:
            print("Capture rejected: chessboard not found")
            return
        if sharpness_score < self.args.min_sharpness_score:
            print(f"Capture rejected: blurry image, sharpness={sharpness_score:.1f}")
            return

        try:
            tcp_pose = self.rtde_receive.get_tcp_pose()
            T_base_tcp = ur_pose_to_transform(tcp_pose)
        except Exception as exc:
            print(f"Capture rejected: failed to read UR TCP pose: {exc}")
            return

        self.sample_count += 1
        sample_id = self.sample_count
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        raw_rel = self.raw_dir_rel / f"sample_{sample_id:03d}_{timestamp}.png"
        annotated_rel = self.annotated_dir_rel / f"sample_{sample_id:03d}_{timestamp}.png"
        raw_path = self.data_root / raw_rel
        annotated_path = self.data_root / annotated_rel

        annotated = draw_chessboard_detection(
            image_bgr,
            self.pattern_size,
            corners,
            True,
            text_lines=[
                f"sample: {sample_id:03d}",
                f"sharpness: {sharpness_score:.1f}",
                f"tcp xyz: {tcp_pose[0]:.4f}, {tcp_pose[1]:.4f}, {tcp_pose[2]:.4f} m",
                f"tcp rvec: {tcp_pose[3]:.4f}, {tcp_pose[4]:.4f}, {tcp_pose[5]:.4f} rad",
            ],
        )
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(raw_path), image_bgr)
        cv2.imwrite(str(annotated_path), annotated)
        save_intrinsics_npz_and_yaml(
            self.data_root,
            camera_matrix,
            dist_coeffs,
            self.args.camera_width,
            self.args.camera_height,
        )
        self._append_sample_row(sample_id, timestamp, raw_rel, annotated_rel, tcp_pose, T_base_tcp)
        print(f"Saved sample {sample_id:03d}: {raw_path}")

    def _ensure_samples_csv_header(self) -> None:
        self.samples_path.parent.mkdir(parents=True, exist_ok=True)
        if self.samples_path.exists() and self.samples_path.stat().st_size > 0:
            return
        header = [
            "sample_id",
            "timestamp",
            "image_path",
            "annotated_path",
            "tcp_x",
            "tcp_y",
            "tcp_z",
            "tcp_rx",
            "tcp_ry",
            "tcp_rz",
        ]
        header += [f"T_base_tcp_{r}{c}" for r in range(4) for c in range(4)]
        with open(self.samples_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)

    def _append_sample_row(
        self,
        sample_id: int,
        timestamp: str,
        raw_rel: Path,
        annotated_rel: Path,
        tcp_pose: List[float],
        T_base_tcp: np.ndarray,
    ) -> None:
        self._ensure_samples_csv_header()
        row = [
            int(sample_id),
            timestamp,
            str(raw_rel).replace(os.sep, "/"),
            str(annotated_rel).replace(os.sep, "/"),
        ]
        row += [f"{float(v):.12g}" for v in tcp_pose]
        row += [f"{float(v):.12g}" for v in matrix_to_flat(T_base_tcp)]
        with open(self.samples_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    def _load_existing_sample_count(self) -> int:
        if not self.samples_path.exists():
            return 0
        try:
            with open(self.samples_path, "r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            ids = [int(row.get("sample_id", 0)) for row in rows if row.get("sample_id", "").strip()]
            return max(ids) if ids else 0
        except Exception:
            return 0

    def _discard_last_sample(self) -> None:
        if not self.samples_path.exists():
            print("No samples.csv found")
            return
        with open(self.samples_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
        if not rows:
            print("No sample to discard")
            return
        last = rows.pop()
        for key in ["image_path", "annotated_path"]:
            rel = last.get(key, "")
            if rel:
                path = self.data_root / rel
                if path.exists():
                    path.unlink()
        with open(self.samples_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        self.sample_count = max([int(row.get("sample_id", 0)) for row in rows], default=0)
        print(f"Discarded last sample. Current count: {self.sample_count}")

    def _stop(self) -> None:
        try:
            if self.pipeline is not None:
                self.pipeline.stop()
        finally:
            cv2.destroyAllWindows()
        try:
            if self.rtde_receive is not None:
                self.rtde_receive.disconnect()
        except Exception:
            pass


def main() -> None:
    app = HandEyeCaptureApp(parse_args())
    app.run()


if __name__ == "__main__":
    main()
