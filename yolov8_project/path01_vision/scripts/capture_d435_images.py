"""
Simple D435 image capture script for YOLOv8 labeling.

Run:
    python scripts/capture_d435_images.py

Keys:
    s  save one image
    q  quit
"""

from pathlib import Path
import re
import sys

import cv2
import numpy as np

try:
    import msvcrt
except ImportError:
    msvcrt = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "raw_d435"
SAVE_DIR = RAW_DIR / "images"
DEPTH_DIR = RAW_DIR / "depth_npy"

WIDTH = 1280
HEIGHT = 720
FPS = 30
WARMUP_FRAMES = 30
FILE_PREFIX = "d435"
FILE_EXT = "png"
WINDOW_NAME = "D435 Capture"


def import_realsense():
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        package = "pyrealsense2==2.54.2.5684" if sys.version_info < (3, 9) else "pyrealsense2"
        raise SystemExit(
            "Missing pyrealsense2. Install it in the active conda environment first:\n"
            f"{sys.executable} -m pip install {package}"
        ) from exc
    return rs


def get_next_index() -> int:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{FILE_PREFIX}_(\d+)\.{FILE_EXT}$", re.IGNORECASE)
    max_index = 0

    for path in SAVE_DIR.iterdir():
        match = pattern.match(path.name)
        if match:
            max_index = max(max_index, int(match.group(1)))

    return max_index + 1


def read_console_key():
    if msvcrt is None or not msvcrt.kbhit():
        return -1

    key = msvcrt.getch()
    if key in (b"\x00", b"\xe0"):
        msvcrt.getch()
        return -1
    if key == b"\x1b":
        return 27
    return ord(key.decode(errors="ignore").lower() or "\0")


def main():
    rs = import_realsense()
    next_index = get_next_index()
    saved_count = 0
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)

    print(f"Save dir: {SAVE_DIR}")
    print("Press s to save one image, q to quit.")

    try:
        profile = pipeline.start(config)
        device = profile.get_device()
        print(f"Camera: {device.get_info(rs.camera_info.name)}")
        print(f"Serial: {device.get_info(rs.camera_info.serial_number)}")

        for _ in range(WARMUP_FRAMES):
            pipeline.wait_for_frames()

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, WIDTH, HEIGHT)

        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            cv2.imshow(WINDOW_NAME, color_image)

            window_key = cv2.waitKey(1) & 0xFF
            console_key = read_console_key()
            key = console_key if console_key != -1 else window_key

            if key in (ord("q"), 27):
                break

            if key == ord("s"):
                image_path = SAVE_DIR / f"{FILE_PREFIX}_{next_index:06d}.{FILE_EXT}"
                # Save color frames here. Depth is intentionally captured in a
                # separate script because a color-only capture cannot recover Z.
                if cv2.imwrite(str(image_path), color_image):
                    saved_count += 1
                    print(f"Saved: {image_path}")
                    next_index += 1
                else:
                    print(f"Save failed: {image_path}")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    print(f"Done. Saved {saved_count} image(s).")


if __name__ == "__main__":
    main()
