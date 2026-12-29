"""固定头部 D435 出厂内参。默认读取本机检查报告，--live 直接读取相机。"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.camera_io import check_profile, read, save
from common.devices import intrinsics, load_configs

ROLE = "head_camera"
OUTPUT = HERE / "data/intrinsics/factory.json"


def read_camera(cfg):
    # 只有实时读取时才需要 RealSense SDK，离线解析报告时无需连接相机。
    import pyrealsense2 as rs

    pipeline = rs.pipeline()
    settings = rs.config()
    # 锁定头部相机，并按配置开流。不同分辨率下的内参可能不同。
    settings.enable_device(cfg["serial"])
    for stream, fmt in ((rs.stream.color, rs.format.bgr8), (rs.stream.depth, rs.format.z16)):
        settings.enable_stream(stream, cfg["width"], cfg["height"], fmt, cfg["fps"])

    active = pipeline.start(settings)
    try:
        device = active.get_device()
        serial = device.get_info(rs.camera_info.serial_number)
        name = device.get_info(rs.camera_info.name)
        if serial != cfg["serial"] or "D435" not in name:
            raise ValueError("实际设备与本机 D435 配置不匹配")
        # 最多等待 5 秒确认两路都有数据。内参来自实际启用的流配置。
        frames = pipeline.wait_for_frames(5000)
        if not frames.get_color_frame() or not frames.get_depth_frame():
            raise RuntimeError("没有收到完整的 RGB-D 帧对")
        color = active.get_stream(rs.stream.color)
        depth = active.get_stream(rs.stream.depth)
        # 这里的外参描述相机内部深度坐标系 D 到彩色坐标系 C 的变换。
        ext = depth.get_extrinsics_to(color)
        return dict(serial=serial, name=name, time_utc=datetime.now(timezone.utc).isoformat(),
                    firmware=device.get_info(rs.camera_info.firmware_version),
                    color=intrinsics(color), depth=intrinsics(depth),
                    depth_scale_m=device.first_depth_sensor().get_depth_scale(),
                    T_C_D_rotation_column_major=list(ext.rotation),
                    T_C_D_translation_m=list(ext.translation))
    finally:
        # 即使读取失败也释放设备，方便后续脚本重新开流。
        pipeline.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--live", action="store_true", help="按本机序列号开流并读取内参")
    source.add_argument("--report", type=Path, default=HERE / "config/camera.json",
                        help="使用第 01 步报告，默认读取同目录的 config/camera.json")
    args = parser.parse_args()
    try:
        cfg = load_configs(root=HERE.parent, roles=(ROLE,))[ROLE]
        if not cfg["serial"]:
            parser.error("请先在本目录 config/config.json 绑定相机序列号")
        if OUTPUT.exists():
            parser.error(f"已有内参，请先归档 {OUTPUT}")
        if args.live:
            info = read_camera(cfg)
        else:
            report = read(args.report)
            info = report["cameras"][ROLE]
            if info["pairs"] <= 0:
                parser.error("报告中没有有效帧对")
            info["time_utc"] = report["time_utc"]

        # 核对序列号、分辨率和帧率，避免误用其他设备或旧配置的报告。
        check_profile(ROLE, info, root=HERE.parent)
        for key in ("color", "depth"):
            stream = info[key]
            # 分别构造两路内参矩阵 K。焦距 fx、fy 和主点坐标 ppx、ppy 的单位均为像素。
            K = np.array([[stream["fx"], 0, stream["ppx"]],
                          [0, stream["fy"], stream["ppy"]], [0, 0, 1]], dtype=float)
            if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
                parser.error(f"{key} 内参无效")
            stream["K"] = K.tolist()
            print(key, "K", K, "畸变", stream["model"], stream["coeffs"], sep="\n")
        # 原始深度值乘以 depth_scale_m 得到以米为单位的深度。原始值 0 表示无效。
        if not np.isfinite(info["depth_scale_m"]) or info["depth_scale_m"] <= 0:
            parser.error("深度尺度无效")
        # 对齐次列向量有 P_C = T_C_D @ P_D。用 order="F" 按列还原旋转矩阵，
        # 最后一列的前三项是平移量（米），最后一行保留 [0, 0, 0, 1]。
        transform = np.eye(4)
        transform[:3, :3] = np.reshape(info["T_C_D_rotation_column_major"], (3, 3), order="F")
        transform[:3, 3] = info["T_C_D_translation_m"]
        info.update(role=ROLE, T_C_D=transform.tolist())
        save(OUTPUT, info)
        print("深度尺度 (m)", info["depth_scale_m"], "已保存", OUTPUT)
    except (ImportError, RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
