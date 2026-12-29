"""右腕眼在手上标定，求彩色相机到右臂当前 TCP 的变换。"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.calibration import errors, ur_pose, mean_pose, rigid, solve_wrist
from common.camera_io import load_samples, read, save
from right_camera.right_capture import COUNTS


def main():
    rows = load_samples("right_camera", "calibration")
    if len(rows) != COUNTS["calibration"]:
        raise SystemExit(f"Expected 18 calibration samples, found {len(rows)}.")

    # 示教器已设置 TCP，直接使用 RTDE 返回的 TCP 到基座位姿
    pairs = []
    for row in rows:
        T_B_TCP = ur_pose(row["tcp_pose"])
        pairs.append((T_B_TCP, rigid(row["T_C_P"])))
    T_TCP_C = solve_wrist(pairs)

    # 棋盘板在基座系中固定。保存标定集估计的板位姿，供 06 独立验证
    poses = [T_B_TCP @ T_TCP_C @ T_C_P for T_B_TCP, T_C_P in pairs]
    T_B_P = mean_pose(poses)
    result = dict(role="right_camera", serial=rows[0]["serial"], board=rows[0]["board"])
    result["config"] = read(HERE / "config/config.json")
    result["ids"] = [row["id"] for row in rows]
    result["T_TCP_C"] = T_TCP_C.tolist()
    result["T_B_P"] = T_B_P.tolist()
    result["fit_errors"] = errors(poses, [T_B_P] * len(rows))
    save(HERE / "results/extrinsics.json", result)
    print("Camera to right TCP (T_TCP_C)", T_TCP_C, sep="\n")
    print("Calibration residuals:", result["fit_errors"])


if __name__ == "__main__":
    main()
