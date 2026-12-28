"""Real-time YOLO detection plus D435 camera-frame 3D coordinates."""

from pathlib import Path
import os
import sys

try:
    import cv2
    import numpy as np
    import pyrealsense2 as rs
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing Python dependency {exc.name!r} for executable {sys.executable}.\n"
        "Run this script with:\n"
        "  /home/peng/miniconda3/envs/admittance_env/bin/python "
        "path01_vision/scripts/realsense_dish_pose.py\n"
        "or use: bash run_ubuntu.sh "
        "path01_vision/scripts/realsense_dish_pose.py"
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
YOLO_CONFIG_DIR = ROOT / ".ultralytics"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))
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


MODEL_PATH = ROOT / "models" / "best.pt"
WIDTH, HEIGHT, FPS = 640, 480, 30
PREDICT_CONFIDENCE = 0.25
VALID_CONFIDENCE = 0.80


def median_camera_point(depth_frame, intrinsics, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    width, height = depth_frame.get_width(), depth_frame.get_height()
    left, right = max(0, x1 + (x2 - x1) // 4), min(width - 1, x2 - (x2 - x1) // 4)
    top, bottom = max(0, y1 + (y2 - y1) // 4), min(height - 1, y2 - (y2 - y1) // 4)
    samples = []
    for y in range(top, bottom + 1, 4):
        for x in range(left, right + 1, 4):
            distance = depth_frame.get_distance(x, y)
            if distance > 0:
                samples.append(distance)
    if not samples:
        return None
    distance = float(np.median(samples))
    center = [(x1 + x2) / 2.0, (y1 + y2) / 2.0]
    point = rs.rs2_deproject_pixel_to_point(intrinsics, center, distance)
    center_px = (int(round(center[0])), int(round(center[1])))
    return distance, point, center_px


def stop_pipeline(pipeline, started: bool) -> None:
    """Stop RealSense without masking the original disconnect/interrupt error."""
    if pipeline is None or not started:
        return
    try:
        pipeline.stop()
    except Exception as exc:
        print(f"RealSense cleanup warning: {exc}", file=sys.stderr)


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit(f"Model not found: {MODEL_PATH}. Copy best.pt there after training.")

    model = YOLO(str(MODEL_PATH))
    pipeline = None
    pipeline_started = False

    try:
        try:
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
            config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
            profile = pipeline.start(config)
            pipeline_started = True
        except KeyboardInterrupt:
            print("\nStopped before the D435 stream started.")
            return
        except Exception as exc:
            raise SystemExit(
                "RealSense initialization failed. Check that the D435 is connected, "
                "librealsense is installed, and the Ubuntu udev rules allow access "
                "to the camera. Original error: "
                f"{exc}"
            ) from exc

        align = rs.align(rs.stream.color)
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        color_intrinsics = color_profile.get_intrinsics()
        print("D435 started. Press q to quit.")

        try:
            while True:
                frames = align.process(pipeline.wait_for_frames())
                depth_frame = frames.get_depth_frame()
                color_frame = frames.get_color_frame()
                if not depth_frame or not color_frame:
                    continue

                color = np.asanyarray(color_frame.get_data())
                result = model.predict(color, conf=PREDICT_CONFIDENCE, verbose=False)[0]
                view = result.plot()
                for box, cls, confidence in zip(
                    result.boxes.xyxy.cpu().numpy(),
                    result.boxes.cls.cpu().numpy(),
                    result.boxes.conf.cpu().numpy(),
                ):
                    if confidence <= VALID_CONFIDENCE:
                        continue
                    pose = median_camera_point(depth_frame, color_intrinsics, box)
                    if pose is None:
                        continue
                    _, point, center_px = pose
                    x1, y1, _, _ = [int(v) for v in box]
                    cv2.drawMarker(
                        view,
                        center_px,
                        (0, 0, 255),
                        markerType=cv2.MARKER_CROSS,
                        markerSize=18,
                        thickness=2,
                    )
                    cv2.circle(view, center_px, 3, (0, 255, 255), -1)
                    text = (
                        f"{model.names[int(cls)]} {confidence:.2f} "
                        f"XYZ=({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})m"
                    )
                    cv2.putText(
                        view,
                        text,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (0, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                cv2.imshow("D435 dish pose", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        except KeyboardInterrupt:
            print("\nStopped by user.")
        except RuntimeError as exc:
            message = str(exc)
            if "disconnect" in message.lower() or "reconnect" in message.lower():
                print(
                    "D435 disconnected while streaming. Check the USB 3 cable, "
                    "avoid a passive USB hub, close realsense-viewer, and restart "
                    "the script after reconnecting the camera.\n"
                    f"Original error: {message}",
                    file=sys.stderr,
                )
            else:
                raise
    finally:
        stop_pipeline(pipeline, pipeline_started)
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
