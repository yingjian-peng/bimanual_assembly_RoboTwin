"""三台相机的外参采集、求解和独立验证。"""
import argparse
import json
import math

from common.camera_io import HEAD_ARMS, ROOT, calibration_dir, config_path, load_samples, read, save
from common.calibration import ur_pose, solve_head, solve_wrist, validate_head, validate_wrist
from common.devices import capture


def collect(role, split):
    solving = split == "calibration"
    parser = argparse.ArgumentParser(description=f"Capture {split} samples for {role}.")
    parser.add_argument("--live", action="store_true", required=True)
    low = 15 if solving else 10
    parser.add_argument("--count", type=int, choices=range(low, low + 6), default=low + 5,
                        help="Target total including saved samples")
    args = parser.parse_args()
    folder = ROOT / role / "data" / split
    count = len(list(folder.glob("*/sample.json")))
    if count:
        load_samples(role, split)
    cfg = read(config_path(ROOT, role))
    if not cfg.get("robot_ip"):
        parser.error("Set robot_ip in config/config.json first.")
    while count < args.count:
        command = input(f"{count}/{args.count} saved. Move to a new pose, stop, then press Enter (q to pause): ")
        if command.strip().lower() == "q":
            return
        if command.strip():
            continue
        capture(role, split, robot_ip=cfg["robot_ip"])
        count += 1
    print(f"Saved {count} samples in {folder}")


def pose_pairs(role, rows, model):
    if role == "head_camera":
        arm = HEAD_ARMS[model]
        ip = read(config_path(ROOT, arm + "_camera"))["robot_ip"]
        if not ip or any(s["arm"] != arm or s["robot_ip"] != ip for s in rows):
            raise ValueError(f"Expected {arm} arm samples for {model}.")
    return [(ur_pose(s["tcp_pose"]), s["T_C_P"]) for s in rows]


def solve(role, model=None):
    parser = argparse.ArgumentParser(description=f"Solve extrinsics for {role}.")
    parser.parse_args()
    rows = load_samples(role, "calibration", model)
    pairs = pose_pairs(role, rows, model)
    cfg = read(config_path(ROOT, role))
    result = dict(role=role, serial=cfg["serial"], config=cfg, board=rows[0]["board"],
                  ids=[s["id"] for s in rows])
    if role != "head_camera" and len(rows) < 15:
        parser.error("At least 15 calibration samples are required.")
    if role == "head_camera":
        T_B_C, T_TCP_P = solve_head(pairs)
        result["model"] = model
        result["arm"] = rows[0]["arm"]
        result["robot_ip"] = rows[0]["robot_ip"]
        result["T_B_C"] = T_B_C.tolist()
        result["T_TCP_P"] = T_TCP_P.tolist()
        # 训练集闭合误差只用于检查求解，验收使用第 07 步独立样本
        result["fit_errors"] = validate_head(pairs, T_B_C, T_TCP_P)
        print("Camera to robot base (T_B_C):", T_B_C, sep="\n")
        print("Calibration residuals:", result["fit_errors"])
    else:
        result["T_TCP_C"] = solve_wrist(pairs).tolist()
    path = calibration_dir(ROOT, role, "results", model) / "extrinsics.json"
    save(path, result)
    print("Saved to", path)


def validate(role, model=None):
    parser = argparse.ArgumentParser(description=f"Validate extrinsics for {role}.")
    head = role == "head_camera"
    parser.add_argument("--max-mm", type=float, required=not head, default=1.0, help="Maximum translation error in mm")
    parser.add_argument("--max-deg", type=float, required=not head, default=0.5, help="Maximum rotation error in degrees")
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.max_mm, args.max_deg)):
        parser.error("Both limits must be finite and positive.")
    folder = calibration_dir(ROOT, role, "results", model)
    result = read(folder / "extrinsics.json")
    rows = load_samples(role, "validation", model)
    if (result["role"] != role or result["config"] != read(config_path(ROOT, role))
            or result["board"] != rows[0]["board"]):
        parser.error("Calibration and validation configurations differ.")
    ids = [s["id"] for s in rows]
    if set(result["ids"]).intersection(ids):
        parser.error("Calibration and validation samples overlap.")
    pairs = pose_pairs(role, rows, model)
    if role != "head_camera" and len(rows) < 10:
        parser.error("At least 10 independent validation samples are required.")
    if role == "head_camera":
        if rows[0]["arm"] != result["arm"] or rows[0]["robot_ip"] != result["robot_ip"]:
            parser.error("Use the same arm as in step 04.")
        report = validate_head(pairs, result["T_B_C"], result["T_TCP_P"])
        report["model"] = model
        report["arm"] = result["arm"]
        report["metric"] = f"Camera vs TCP board pose in the {model} base frame"
    else:
        report = validate_wrist(pairs, result["T_TCP_C"])
        report["metric"] = "Fixed board pose consistency in the robot base frame"
    passed = report["max_mm"] <= args.max_mm and report["max_deg"] <= args.max_deg
    report.update(role=role, serial=result["serial"], ids=ids, calibration_ids=result["ids"],
                  limits=dict(max_mm=args.max_mm, max_deg=args.max_deg),
                  conclusion="PASS" if passed else "FAIL")
    save(folder / "validation_report.json", report)
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)
