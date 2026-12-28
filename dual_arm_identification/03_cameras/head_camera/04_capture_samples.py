"""固定头部 · 采集已知平台板位姿和相机图像。"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.camera_io import read
from common.devices import capture
from common.calibration import rigid

ROLE = "head_camera"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("fit", "validation"))
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--board", type=Path, required=True, help="实测 T_W_P 文件")
    args = parser.parse_args()
    world_board = rigid(read(args.board))
    capture(ROLE, args.split, board_pose_world=world_board.tolist())


if __name__ == "__main__":
    main()
