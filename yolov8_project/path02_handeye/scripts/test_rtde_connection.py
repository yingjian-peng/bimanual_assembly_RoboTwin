"""Test UR RTDE connection and print current TCP pose."""

from __future__ import annotations

import argparse
from pathlib import Path

from capture_samples import DEFAULT_CONFIG, RtdeReceiveAdapter
from common import get_section_config, load_yaml_config


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    known, _ = pre_parser.parse_known_args()
    cfg = get_section_config(load_yaml_config(known.config), "capture")

    parser = argparse.ArgumentParser(description="Test UR RTDE actual_TCP_pose reading.")
    parser.add_argument("--config", default=known.config)
    parser.add_argument("--robot-ip", default=cfg.get("robot_ip", "192.168.1.102"))
    parser.add_argument("--rtde-port", type=int, default=int(cfg.get("rtde_port", 30004)))
    parser.add_argument("--rtde-frequency", type=int, default=int(cfg.get("rtde_frequency", 10)))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rtde = RtdeReceiveAdapter(args.robot_ip, args.rtde_port, args.rtde_frequency)
    print(f"Connecting UR RTDE: {args.robot_ip}:{args.rtde_port}", flush=True)
    try:
        rtde.connect()
        print(f"Connected mode: {rtde.mode}", flush=True)
        pose = rtde.get_tcp_pose()
        print("actual_TCP_pose:")
        print("  x  = {:.6f} m".format(pose[0]))
        print("  y  = {:.6f} m".format(pose[1]))
        print("  z  = {:.6f} m".format(pose[2]))
        print("  rx = {:.6f} rad".format(pose[3]))
        print("  ry = {:.6f} rad".format(pose[4]))
        print("  rz = {:.6f} rad".format(pose[5]))
    finally:
        rtde.disconnect()


if __name__ == "__main__":
    main()
