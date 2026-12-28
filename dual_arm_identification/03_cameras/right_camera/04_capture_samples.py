"""右腕 UR3e · 停稳后采集本臂 RTDE 位姿与相机图像。"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.camera_io import read
from common.devices import capture

ROLE = "right_camera"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("fit", "validation"))
    parser.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    cfg = read(HERE / "config.json")
    if not cfg.get("robot_ip") or cfg.get("tcp_offset") is None:
        parser.error("请先核实本臂 robot_ip 和 tcp_offset")
    capture(ROLE, args.split, robot_ip=cfg["robot_ip"], tcp_offset=cfg["tcp_offset"])


if __name__ == "__main__":
    main()
