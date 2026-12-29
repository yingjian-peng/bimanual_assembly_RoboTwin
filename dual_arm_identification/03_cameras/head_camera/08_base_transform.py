"""通过固定的头部相机计算左右机械臂基座间的双向变换。"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.calibration import rigid
from common.camera_io import read, save

RESULTS = HERE / "results"


def main():
    left = read(RESULTS / "ur3/extrinsics.json")
    right = read(RESULTS / "ur3e/extrinsics.json")
    if left["config"] != right["config"] or left["board"] != right["board"]:
        raise SystemExit("Camera or checkerboard configurations differ.")

    result = {"serial": left["serial"], "translation_unit": "m"}
    for model, arm, fit in (("ur3", "left", left), ("ur3e", "right", right)):
        if (fit["role"] != "head_camera" or fit["model"] != model or fit["arm"] != arm
                or fit["serial"] != left["config"]["serial"]):
            raise SystemExit(f"Incorrect camera or arm for {model}.")
        # 记录两臂各自的验证状态，便于区分未验证和已验证的结果
        path = RESULTS / model / "validation_report.json"
        status = "NOT_VALIDATED"
        if path.exists():
            report = read(path)
            if (report["calibration_ids"] == fit["ids"] and report["serial"] == fit["serial"]
                    and report["model"] == model and report["arm"] == arm):
                status = report["conclusion"]
        result[model] = dict(arm=arm, validation=status, calibration_ids=fit["ids"])
        print(model, "validation:", status)

    # T_L_R 将右臂基座坐标转换到左臂基座坐标，T_R_L 反向
    T_L_C = rigid(left["T_B_C"])
    T_R_C = rigid(right["T_B_C"])
    T_L_R = T_L_C @ np.linalg.inv(T_R_C)
    T_R_L = np.linalg.inv(T_L_R)
    result["T_L_R"] = T_L_R.tolist()
    result["T_R_L"] = T_R_L.tolist()
    output = RESULTS / "base_transform.json"
    save(output, result)
    print("Right to left (T_L_R)", T_L_R, "Left to right (T_R_L)", T_R_L, sep="\n")
    print("Saved to", output)


if __name__ == "__main__":
    main()
