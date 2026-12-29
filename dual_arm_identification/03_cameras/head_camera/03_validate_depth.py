"""检查头部 D435 的深度测量偏差和稳定性。"""
import json
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results/depth_report.json"


def main():
    # 读取第 02 步保存的深度参数
    info = json.loads((HERE / "config/factory.json").read_text(encoding="utf-8"))
    depth = info["depth"]
    w, h = depth["width"], depth["height"]
    scale = info["depth_scale_m"]
    x1, x2 = 2 * w // 5, 3 * w // 5
    y1, y2 = 2 * h // 5, 3 * h // 5

    # 只开启深度流
    pipe = rs.pipeline()
    settings = rs.config()
    settings.enable_device(info["serial"])
    settings.enable_stream(rs.stream.depth, w, h, rs.format.z16, depth["fps"])
    pipe.start(settings)
    try:
        # 预览深度图，让平面靶覆盖中央测量框
        print("Cover the green box with the target. Press Space to continue.")
        while True:
            frame = pipe.wait_for_frames(5000).get_depth_frame()
            raw = np.asanyarray(frame.get_data())
            gray = cv2.convertScaleAbs(raw, alpha=127.5 * scale)
            view = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
            cv2.rectangle(view, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
            cv2.imshow("Depth", view)
            if cv2.waitKey(1) & 255 == ord(" "):
                break

        distance = float(input("Measured distance (m): "))
        if not np.isfinite(distance) or distance <= 0:
            raise SystemExit("Distance must be positive and finite.")

        # 连续采集 30 帧，每帧取中央区域非零深度的中位数
        values = []
        for _ in range(30):
            frame = pipe.wait_for_frames(5000).get_depth_frame()
            center = np.asanyarray(frame.get_data())[y1:y2, x1:x2]
            valid = center[center > 0]
            if valid.size:
                values.append(float(np.median(valid)) * scale * 1000)
        if len(values) != 30:
            raise SystemExit("Expected 30 valid frames. Check the target and retry.")

        # 统一使用毫米，正偏差表示测量值偏远
        report = {}
        report["serial"] = info["serial"]
        report["valid_frames"] = len(values)
        report["reference_mm"] = distance * 1000
        report["mean_mm"] = float(np.mean(values))
        report["bias_mm"] = report["mean_mm"] - report["reference_mm"]
        report["std_mm"] = float(np.std(values))
        report["limit_mm"] = 2.0
        report["conclusion"] = "PASS" if abs(report["bias_mm"]) < report["limit_mm"] else "FAIL"
        OUTPUT.parent.mkdir(exist_ok=True)
        content = json.dumps(report, indent=2, allow_nan=False)
        OUTPUT.write_text(content + "\n", encoding="utf-8")
        print(content)
        print("Saved to", OUTPUT)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
