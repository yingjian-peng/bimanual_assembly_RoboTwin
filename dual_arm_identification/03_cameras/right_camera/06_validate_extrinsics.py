"""用独立样本检查右腕相机推算的棋盘板位姿。"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.calibration import errors, ur_pose, rigid
from common.camera_io import load_samples, read, save
from right_camera.right_capture import COUNTS

MAX_MM = 1.0
MAX_DEG = 0.5


def main():
    fit = read(HERE / "results/extrinsics.json")
    rows = load_samples("right_camera", "validation")
    if len(rows) != COUNTS["validation"]:
        raise SystemExit(f"Expected 12 validation samples, found {len(rows)}.")
    if (fit["role"] != "right_camera" or fit["config"] != read(HERE / "config/config.json")
            or fit["board"] != rows[0]["board"]):
        raise SystemExit("Calibration and validation configurations differ.")
    ids = [row["id"] for row in rows]
    if set(ids).intersection(fit["ids"]):
        raise SystemExit("Calibration and validation samples overlap.")

    # 固定使用 04 求出的外参和板位姿，不用验证样本重新拟合
    T_TCP_C = rigid(fit["T_TCP_C"])
    T_B_P = rigid(fit["T_B_P"])
    poses = []
    for row in rows:
        T_B_TCP = ur_pose(row["tcp_pose"])
        poses.append(T_B_TCP @ T_TCP_C @ rigid(row["T_C_P"]))
    report = errors(poses, [T_B_P] * len(rows))
    report.update(role="right_camera", serial=fit["serial"], ids=ids, calibration_ids=fit["ids"])
    report["limits"] = dict(max_mm=MAX_MM, max_deg=MAX_DEG)
    passed = report["max_mm"] <= MAX_MM and report["max_deg"] <= MAX_DEG
    report["conclusion"] = "PASS" if passed else "FAIL"
    save(HERE / "results/validation_report.json", report)
    print(report)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
