"""右腕 UR3e · 求解并独立验证 T_F_C。"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.camera_io import load_samples, read, save
from common.calibration import flange_pose, solve_wrist, validate_wrist

ROLE = "right_camera"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("solve", "validate"))
    args = parser.parse_args()
    folder = HERE / "data/results"
    cfg = read(HERE / "config.json")
    rows = load_samples(ROLE, "fit" if args.task == "solve" else "validation")
    pairs = [(flange_pose(s["tcp_pose"], s["tcp_offset"]), s["T_C_P"]) for s in rows]
    candidate = folder / "candidate.json"
    if args.task == "solve":
        transform = solve_wrist(pairs)
        result = dict(role=ROLE, serial=cfg["serial"], config=cfg, board=rows[0]["board"],
                      ids=[s["id"] for s in rows], T_F_C=transform.tolist())
        save(candidate, result)
        print(candidate)
        return

    result = read(candidate)
    if result["role"] != ROLE or result["config"] != cfg or result["board"] != rows[0]["board"]:
        parser.error("候选矩阵与当前配置不匹配")
    if set(result["ids"]).intersection(s["id"] for s in rows):
        parser.error("验证集和求解集的样本重叠")
    if len(pairs) < 5:
        parser.error("腕部至少需要 5 组独立验证姿态")
    report = validate_wrist(pairs, result["T_F_C"])
    save(folder / "validation.json", report)
    print(report)


if __name__ == "__main__":
    main()
