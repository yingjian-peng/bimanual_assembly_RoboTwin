"""Check the right D435 camera."""
import os
from datetime import datetime, timezone
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROLE = "right_camera"
CONFIG = HERE / "config/config.json"
REPORT = HERE / "config/camera.json"


def read_intrinsics(stream):
    # 提取当前分辨率下的出厂内参
    params = stream.as_video_stream_profile().get_intrinsics()
    info = {}
    info["width"] = params.width
    info["height"] = params.height
    info["fx"] = params.fx
    info["fy"] = params.fy
    info["ppx"] = params.ppx
    info["ppy"] = params.ppy
    info["model"] = str(params.model)
    info["coeffs"] = list(params.coeffs)
    info["fps"] = stream.fps()
    info["format"] = str(stream.format())
    return info


def main():
    import pyrealsense2 as rs

    # 连接唯一的相机，直接使用项目默认的开流规格
    devices = rs.context().query_devices()
    if len(devices) != 1:
        raise SystemExit(f"Connect exactly one RealSense camera. Found {len(devices)}.")
    pipeline = rs.pipeline()
    settings = rs.config()
    settings.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    settings.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    preview = os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    if preview:
        import cv2
        import numpy as np

    active = pipeline.start(settings)
    try:
        # 先预览图像并统计帧数，按 q 提前结束
        print("Checking for 30 seconds. Press q in the preview to stop early.")
        info = {}
        info["pairs"] = 0
        info["color_gaps"] = 0
        info["depth_gaps"] = 0
        previous = {}
        start = time.monotonic()
        while time.monotonic() - start < 30:
            frames = pipeline.wait_for_frames(5000)
            rgb = frames.get_color_frame()
            raw = frames.get_depth_frame()
            if not rgb or not raw:
                continue
            info["pairs"] += 1
            for label, frame in (("color", rgb), ("depth", raw)):
                number = frame.get_frame_number()
                if label in previous:
                    info[label + "_gaps"] += max(0, number - previous[label] - 1)
                previous[label] = number

            # 并排显示彩色图和深度伪彩图
            if preview:
                image = np.asanyarray(rgb.get_data())
                depth_image = np.asanyarray(raw.get_data())
                gray = cv2.convertScaleAbs(depth_image, alpha=0.1)
                heat = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
                cv2.imshow(ROLE, np.hstack((image, heat)))
                if cv2.waitKey(1) & 255 == ord("q"):
                    break

        elapsed = time.monotonic() - start
        info["observed_fps"] = round(info["pairs"] / elapsed, 2)
        if not info["pairs"]:
            raise SystemExit("No complete RGB-D frame pairs received.")

        # 从正在开流的相机读取设备信息
        device = active.get_device()
        fields = rs.camera_info
        serial = device.get_info(fields.serial_number)
        name = device.get_info(fields.name)
        print(ROLE, name, serial)
        if "D435" not in name:
            raise SystemExit("Expected a D435 camera.")

        # 记录设备、内参和深度到彩色的外参，供第 02 步读取
        color = active.get_stream(rs.stream.color)
        depth = active.get_stream(rs.stream.depth)
        ext = depth.get_extrinsics_to(color)
        info["name"] = name
        info["firmware"] = device.get_info(fields.firmware_version) if device.supports(fields.firmware_version) else None
        info["usb"] = device.get_info(fields.usb_type_descriptor) if device.supports(fields.usb_type_descriptor) else None
        info["serial"] = serial
        info["color"] = read_intrinsics(color)
        info["depth"] = read_intrinsics(depth)
        info["depth_scale_m"] = device.first_depth_sensor().get_depth_scale()
        info["T_C_D_rotation_column_major"] = list(ext.rotation)
        info["T_C_D_translation_m"] = list(ext.translation)

        # 保存前才读取旧配置，保留机械臂 IP 和 TCP 偏移
        cfg = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
        if cfg.get("serial") and cfg["serial"] != serial:
            raise SystemExit("Serial number mismatch. Check the camera before replacing its configuration.")
        if REPORT.exists():
            raise SystemExit("Archive config/camera.json before saving a new report.")
        cfg["serial"] = serial
        for key in ("width", "height", "fps"):
            cfg[key] = info["color"][key]

        report = {}
        report["time_utc"] = datetime.now(timezone.utc).isoformat()
        report["seconds"] = elapsed
        report["cameras"] = {ROLE: info}
        content = json.dumps(report, indent=2, allow_nan=False)
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        with REPORT.open("x", encoding="utf-8") as file:
            file.write(content + "\n")
        print("Pairs:", info["pairs"], "FPS:", info["observed_fps"])
        print("Saved to", CONFIG, REPORT)
    finally:
        pipeline.stop()
        if preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
