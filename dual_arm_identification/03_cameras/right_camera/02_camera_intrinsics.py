"""从第 01 步的检测报告生成相机出厂标定参数。"""
import json
from pathlib import Path

import numpy as np

ROLE = "right_camera"
CONFIG = Path(__file__).resolve().parent / "config"
OUTPUT = CONFIG / "factory.json"


def main():
    # 读取本机配置和第 01 步保存的报告
    cfg = json.loads((CONFIG / "config.json").read_text(encoding="utf-8"))
    report = json.loads((CONFIG / "camera.json").read_text(encoding="utf-8"))
    info = report["cameras"][ROLE]

    # 核对设备和采集状态
    if not cfg["serial"] or info["serial"] != cfg["serial"] or info.get("role", ROLE) != ROLE:
        raise ValueError("The report does not match the configured camera.")
    if info["pairs"] <= 0:
        raise ValueError("No valid RGB-D frame pairs in the report.")
    if not np.isfinite(info["depth_scale_m"]) or info["depth_scale_m"] <= 0:
        raise ValueError("Invalid depth scale.")

    # 分别构建彩色和深度相机的内参矩阵
    for key in ("color", "depth"):
        stream = info[key]
        for field in ("width", "height", "fps"):
            if stream[field] != cfg[field] or cfg[field] <= 0:
                raise ValueError(f"Invalid or mismatched {key} {field}.")

        K = np.array([
            [stream["fx"], 0, stream["ppx"]],
            [0, stream["fy"], stream["ppy"]],
            [0, 0, 1],
        ], dtype=float)
        if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError(f"Invalid {key} intrinsics.")
        if not stream["model"] or not np.isfinite(stream["coeffs"]).all():
            raise ValueError(f"Invalid {key} distortion parameters.")
        stream["K"] = K.tolist()
        print(key, "K", K, sep="\n")

    # RealSense 按列存储旋转矩阵，T_C_D 将深度坐标转换到彩色坐标系
    R = np.reshape(info["T_C_D_rotation_column_major"], (3, 3), order="F")
    t = np.asarray(info["T_C_D_translation_m"], dtype=float)
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1):
        raise ValueError("Invalid depth-to-color rotation.")
    if t.shape != (3,) or not np.isfinite(t).all():
        raise ValueError("Invalid depth-to-color translation.")
    T_C_D = np.eye(4)
    T_C_D[:3, :3] = R
    T_C_D[:3, 3] = t
    print("T_C_D", T_C_D, sep="\n")

    # 保留原始参数和采集时间，不覆盖已有标定文件
    info["role"] = ROLE
    info["time_utc"] = report["time_utc"]
    info["T_C_D"] = T_C_D.tolist()
    content = json.dumps(info, indent=2, allow_nan=False)
    with OUTPUT.open("x", encoding="utf-8") as file:
        file.write(content + "\n")
    print("Saved to", OUTPUT)


if __name__ == "__main__":
    try:
        main()
    except FileExistsError:
        raise SystemExit("Archive config/factory.json before running again.")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Check config/config.json and the step 01 report: {exc}")
