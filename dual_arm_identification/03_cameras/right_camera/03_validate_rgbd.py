"""右腕 UR3e · 采集原始图、验证 RGB 和深度。"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.camera_io import factory
from common.calibration import validate_depth, validate_intrinsics
from common.devices import capture

ROLE = "right_camera"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    raw = tasks.add_parser("capture", help="采集一组原始 RGB-D，不连接机械臂")
    raw.add_argument("--live", action="store_true", required=True)
    tasks.add_parser("rgb", help="棋盘格重投影误差").add_argument("images", nargs="+")
    depth = tasks.add_parser("depth", help="平面靶深度偏差")
    depth.add_argument("images", nargs="+")
    depth.add_argument("--distance-m", type=float, required=True)
    args = parser.parse_args()
    if args.task == "capture":
        capture(ROLE, "raw")
    elif args.task == "rgb":
        validate_intrinsics(factory(ROLE), args.images)
    else:
        validate_depth(factory(ROLE), args.images, args.distance_m)


if __name__ == "__main__":
    main()
