"""固定头部 · 求解并独立验证 T_W_C。"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.camera_io import load_samples, read, save
from common.calibration import solve_head, validate_head

ROLE = "head_camera"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("solve", "validate"))
    args = parser.parse_args()
    folder = HERE / "data/results"
    cfg = read(HERE / "config/config.json")
    rows = load_samples(ROLE, "fit" if args.task == "solve" else "validation")
    pairs = [(s["T_W_P"], s["T_C_P"]) for s in rows]
    candidate = folder / "candidate.json"
    if args.task == "solve":
        if len(pairs) != 1:
            parser.error("头部只用一组基准位姿求解，其余位置用于验证")
        transform = solve_head(*pairs[0])
        result = dict(role=ROLE, serial=cfg["serial"], config=cfg, board=rows[0]["board"],
                      ids=[s["id"] for s in rows], T_W_C=transform.tolist())
        save(candidate, result)
        print(candidate)
        return

    result = read(candidate)
    if result["role"] != ROLE or result["config"] != cfg or result["board"] != rows[0]["board"]:
        parser.error("候选矩阵与当前配置不匹配")
    if set(result["ids"]).intersection(s["id"] for s in rows):
        parser.error("验证集和求解集的样本重叠")
    report = validate_head(pairs, result["T_W_C"])
    save(folder / "validation.json", report)
    print(report)


if __name__ == "__main__":
    main()
