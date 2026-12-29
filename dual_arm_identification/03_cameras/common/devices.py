"""D435 设备检查、开流与单帧采集。腕部外参采集只读 RTDE。"""
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from common.camera_io import config_path, ROOT, ROLES, board_parameters, check_profile, read, rgb_parameters, save




"""================================================================================
 * 检查D435相机的连接和配置
 ================================================================================"""
def load_configs(root=ROOT, roles=ROLES):
    configs = {}
    seen = set()
    for role in roles:
        config = read(config_path(root, role))
        sn = config["serial"]
        if sn is not None:
            if not isinstance(sn, str) or not sn or sn.strip() != sn or sn in seen:
                raise ValueError(f"{role} 序列号无效或重复，请使用唯一的字符串")
            seen.add(sn)
        for key in ("width", "height", "fps"):
            if type(config[key]) is not int or config[key] <= 0:
                raise ValueError(f"{role} 的 {key} 必须为正整数")
        configs[role] = config
    return configs




"""================================================================================
 * 检查D435相机的连接和配置
 ================================================================================"""
def inventory(rs):
    ctx = rs.context()
    devices = {}
    for device in ctx.query_devices():
        def info(field):
            return device.get_info(field) if device.supports(field) else None

        ci = rs.camera_info
        sn = info(ci.serial_number)
        devices[sn] = dict(name=info(ci.name), firmware=info(ci.firmware_version),
                           usb=info(ci.usb_type_descriptor))
    return devices




"""================================================================================
 * 检查D435相机的连接和配置
 ================================================================================"""
def intrinsics(profile):
    i = profile.as_video_stream_profile().get_intrinsics()
    return dict(width=i.width, height=i.height, fx=i.fx, fy=i.fy,
                ppx=i.ppx, ppy=i.ppy, model=str(i.model), coeffs=list(i.coeffs),
                fps=profile.fps(), format=str(profile.format()))




"""================================================================================
 * 检查D435相机的连接和配置
 ================================================================================"""
def monitor(rs, configs, devices, seconds, preview):
    if preview:
        import cv2
        import numpy as np
    pipelines, report = {}, {}
    with ExitStack() as stack:
        if preview:
            stack.callback(cv2.destroyAllWindows)
        for role, cfg in configs.items():
            sn = cfg["serial"]
            if not sn or sn not in devices or "D435" not in (devices[sn]["name"] or ""):
                raise ValueError(f"{role} 未绑定或未找到对应 D435，请先 --list")
        for role, cfg in configs.items():
            sn = cfg["serial"]
            pipe, settings = rs.pipeline(), rs.config()
            settings.enable_device(sn)
            for stream, fmt in ((rs.stream.color, rs.format.bgr8), (rs.stream.depth, rs.format.z16)):
                settings.enable_stream(stream, cfg["width"], cfg["height"], fmt, cfg["fps"])
            profile = pipe.start(settings)
            stack.callback(pipe.stop)
            pipelines[role] = pipe
            color = profile.get_stream(rs.stream.color)
            depth = profile.get_stream(rs.stream.depth)
            ext = depth.get_extrinsics_to(color)
            report[role] = dict(serial=sn, **devices[sn], color=intrinsics(color),
                                depth=intrinsics(depth),
                                depth_scale_m=profile.get_device().first_depth_sensor().get_depth_scale(),
                                T_C_D_rotation_column_major=list(ext.rotation),
                                T_C_D_translation_m=list(ext.translation),
                                pairs=0, color_gaps=0, depth_gaps=0)
        for pipe in pipelines.values():
            pipe.wait_for_frames(5000)
        previous = {}
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            for role, pipe in pipelines.items():
                frames = pipe.poll_for_frames()
                if not frames:
                    continue
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                if not color or not depth:
                    continue
                row = report[role]
                row["pairs"] += 1
                for label, frame in (("color", color), ("depth", depth)):
                    key = (role, label)
                    number = frame.get_frame_number()
                    if key in previous:
                        row[label + "_gaps"] += max(0, number - previous[key] - 1)
                    previous[key] = number
                if preview:
                    rgb = np.asanyarray(color.get_data())
                    raw = np.asanyarray(depth.get_data())
                    heat = cv2.applyColorMap(cv2.convertScaleAbs(
                        raw, alpha=127.5 * row["depth_scale_m"]), cv2.COLORMAP_JET)
                    cv2.imshow(role, np.hstack((rgb, heat)))
            if preview and cv2.waitKey(1) & 255 == ord("q"):
                break
            time.sleep(0.001)
        elapsed = time.monotonic() - start
        for row in report.values():
            row["observed_fps"] = round(row["pairs"] / elapsed, 2)
    return dict(time_utc=datetime.now(timezone.utc).isoformat(), seconds=elapsed, cameras=report)




"""================================================================================
 * 检查D435相机的连接和配置
 ================================================================================"""
def add_check_options(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="枚举设备，不开流")
    mode.add_argument("--live", action="store_true", help="按序列号开启所选相机")
    parser.add_argument("--preview", action="store_true", help="显示 RGB 和原始深度，q 退出")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--output", type=Path, help="新建实测报告 JSON")




"""================================================================================
 * 检查D435相机的连接和配置
 ================================================================================"""
def check(args, roles=ROLES):
    if args.seconds <= 0 or ((args.preview or args.output) and not args.live):
        raise ValueError("秒数应为正，--preview 和 --output 仅用于 --live")
    if args.list or args.live:
        import pyrealsense2 as rs
        devices = inventory(rs)
    if args.list:
        print(json.dumps(devices, indent=2))
        return
    configs = load_configs(roles=roles)
    if not args.live:
        print("仅检查配置，未访问硬件")
        for role, cfg in configs.items():
            print(role, cfg["serial"] or "待绑定", cfg["width"], cfg["height"], cfg["fps"])
        return
    report = monitor(rs, configs, devices, args.seconds, args.preview)
    content = json.dumps(report, indent=2)
    print(content)
    if args.output:
        save(args.output, report)
    if any(not row["pairs"] for row in report["cameras"].values()):
        raise ValueError("存在没有收到 RGB-D 帧对的相机")




"""================================================================================
 * 检查D435相机的连接和配置
 ================================================================================"""
def capture(role, split, *, robot_ip=None, tcp_offset=None, board_pose_world=None):
    import cv2
    import numpy as np
    from common.calibration import board_pose, ur_pose

    root = ROOT / role / "data"
    info = read(root / "intrinsics/factory.json")
    cfg = check_profile(role, info)
    sample = dict(role=role, serial=cfg["serial"], split=split, board=read(ROOT / "board.json"))
    raw = split == "raw"
    wrist = robot_ip is not None
    if wrist:
        if raw or role == "head_camera" or robot_ip != cfg["robot_ip"] or tcp_offset != cfg["tcp_offset"]:
            raise ValueError("机械臂与当前标定配置不一致")
        ur_pose(tcp_offset)
        sample.update(tcp_offset=tcp_offset, robot_ip=robot_ip)
    elif not raw:
        if role != "head_camera" or board_pose_world is None:
            raise ValueError("缺少标定参考位姿")
        sample["T_W_P"] = board_pose_world
    import pyrealsense2 as rs
    with ExitStack() as stack:
        pipe, config = rs.pipeline(), rs.config()
        config.enable_device(cfg["serial"])
        for stream, fmt in ((rs.stream.color, rs.format.bgr8), (rs.stream.depth, rs.format.z16)):
            config.enable_stream(stream, cfg["width"], cfg["height"], fmt, cfg["fps"])
        pipe.start(config)
        stack.callback(pipe.stop)
        if wrist:
            from rtde_receive import RTDEReceiveInterface
            robot = RTDEReceiveInterface(robot_ip)
            stack.callback(robot.disconnect)
        for _ in range(20):
            pipe.wait_for_frames(5000)
        if wrist:
            before = robot_state(robot)
        frames = pipe.wait_for_frames(5000)
        sample["frame_host_time_ns"] = time.monotonic_ns()
        if wrist:
            after = robot_state(robot)
            delta = np.linalg.inv(ur_pose(before["tcp_pose"])) @ ur_pose(after["tcp_pose"])
            if np.linalg.norm(delta[:3, 3]) > 0.0002 or np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]) > 0.001:
                raise ValueError("采集期间位姿发生变化")
            sample.update(before=before, **after)
        images = {}
        for key, frame in (("color", frames.get_color_frame()), ("depth", frames.get_depth_frame())):
            if not frame:
                raise ValueError("缺少 RGB 或深度帧")
            images[key] = np.asanyarray(frame.get_data()).copy()
            sample[key] = dict(number=frame.get_frame_number(), time_ms=frame.get_timestamp(),
                               domain=str(frame.get_frame_timestamp_domain()))
    if not raw:
        pose, err, images["corners"] = board_pose(images["color"], *rgb_parameters(info), **board_parameters(), annotate=True)
        sample.update(T_C_P=pose.tolist(), mean_px=float(err.mean()))
    sample["id"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder = root / split / sample["id"]
    folder.mkdir(parents=True, exist_ok=False)
    for key, image in images.items():
        if not cv2.imwrite(str(folder / (key + ".png")), image):
            raise OSError("保存图像失败")
    save(folder / "sample.json", sample)
    print(folder, "mean_px", sample.get("mean_px"))




"""================================================================================
 * 检查D435相机的连接和配置
 ================================================================================"""
def robot_state(robot):
    import numpy as np

    speed = np.array(robot.getActualTCPSpeed())
    if speed.shape != (6,) or not np.isfinite(speed).all() or np.linalg.norm(speed) > 0.001:
        raise ValueError("速度无效或未停稳，请静止后重新采集")
    return dict(tcp_pose=list(robot.getActualTCPPose()), q=list(robot.getActualQ()),
                robot_time=robot.getTimestamp(), host_time_ns=time.monotonic_ns())
