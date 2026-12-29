"""三机观测同一固定板，将板位姿变换到平台系并比较。"""
import argparse
from itertools import combinations
from common.devices import ROOT, ROLES, add_check_options, check


def compare(scene, root=ROOT):
    from common.calibration import errors, flange_pose, rigid
    from common.camera_io import config_path, read

    estimates = {}
    for role in ROLES:
        item = scene[role]
        candidate = read(root / role / "data/results/candidate.json")
        row = read(root / role / "data/validation" / item["id"] / "sample.json")
        if row["board"] != candidate["board"] or row["board"] != read(root / "board.json"):
            raise ValueError("棋盘格配置不一致")
        if (candidate["role"] != role or row["role"] != role or row["serial"] != candidate["serial"]
                or row["split"] != "validation" or row["id"] in candidate["ids"]
                or candidate["config"] != read(config_path(root, role))):
            raise ValueError(f"{role} 样本与标定不匹配")
        if role == "head_camera":
            world_camera = rigid(candidate["T_W_C"])
        else:
            world_camera = (rigid(item["T_W_B"]) @ flange_pose(row["tcp_pose"], row["tcp_offset"])
                            @ rigid(candidate["T_F_C"]))
        estimates[role] = world_camera @ rigid(row["T_C_P"])
    report = {a + " / " + b: errors([estimates[a]], [estimates[b]])
              for a, b in combinations(ROLES, 2)}
    if "T_W_P" in scene:
        for role, pose in estimates.items():
            report[role] = errors([pose], [scene["T_W_P"]])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="三台相机联合检查与平台坐标验证")
    commands = parser.add_subparsers(dest="command", required=True)
    add_check_options(commands.add_parser("check", help="配置与同时开流检查"))
    commands.add_parser("validate", help="比较三机观察的板位姿").add_argument("scene")
    args = parser.parse_args()
    try:
        if args.command == "check":
            check(args)
        else:
            from common.camera_io import read

            for key, stats in compare(read(args.scene)).items():
                print(key, stats)
    except (ImportError, RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
