"""D435 设备检查、开流与单帧采集。腕部外参采集只读 RTDE。"""
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from common.camera_io import config_path, factory_path, ROOT, ROLES, board_parameters, check_profile, read, rgb_parameters, save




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
 * 枚举已连接的相机设备及其信息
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
 * 监控相机的实时状态并生成报告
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
 * 添加检查选项到命令行解析器
 ================================================================================"""
def add_check_options(parser):
    # 创建互斥参数组
    mode = parser.add_mutually_exclusive_group()
    
    # 枚举设备模式和实时开启相机模式互斥
    mode.add_argument("--list", action="store_true")        # 添加 --list 参数，列出已连接的相机
    mode.add_argument("--live", action="store_true")        # 添加 --live 参数，启动指定相机
    parser.add_argument("--preview", action="store_true")   # 添加 --preview 参数，开启图像预览
    parser.add_argument("--seconds", type=int, default=30)  # 设置检测时长，整数类型，默认 30 秒
    parser.add_argument("--output", type=Path)              # 设置检测报告的保存路径



"""================================================================================
 * 执行相机检查，包括列出设备、实时监控和生成报告
 ================================================================================"""
def check(args, roles=ROLES):
    # 检查参数合法性，确保秒数为正且 --preview 和 --output 仅在 --live 模式下使用
    if args.seconds <= 0 or ((args.preview or args.output) and not args.live):
        raise ValueError("秒数应为正，--preview 和 --output 仅用于 --live")
    
    # 枚举已连接的相机设备
    if args.list or args.live:
        import pyrealsense2 as rs
        devices = inventory(rs)
    
    # 如果仅列出设备，则打印设备信息并退出
    if args.list:
        print(json.dumps(devices, indent=2))
        return
    
    # 加载相机配置文件
    configs = load_configs(roles=roles)
    if not args.live:                           # 如果不是实时模式，仅检查配置文件，不访问硬件
        print("仅检查配置，未访问硬件")
        for role, cfg in configs.items():       # 打印每个角色对应的相机配置信息
            print(role, cfg["serial"] or "待绑定", cfg["width"], cfg["height"], cfg["fps"])
        return
    
    # 执行相机监控，获取检测报告
    report = monitor(rs, configs, devices, args.seconds, args.preview)  # 调用监控函数，获取相机检测报告
    content = json.dumps(report, indent=2)      # 将检测报告转换为 JSON 格式字符串并格式化输出
    print(content)
    
    # 如果指定了输出路径，则保存检测报告
    if args.output:
        save(args.output, report)
    
    # 检查是否有相机未收到 RGB-D 帧对，如果存在则抛出异常
    if any(not row["pairs"] for row in report["cameras"].values()):
        raise ValueError("存在没有收到 RGB-D 帧对的相机")




"""================================================================================
 * 采集相机数据，包括 RGB-D 帧和机械臂状态（如果适用）
 ================================================================================"""
def capture(role, split, *, robot_ip):
    import cv2
    import numpy as np
    from common.calibration import board_pose, ur_pose

    root = ROOT / role / "data"
    info = read(factory_path(ROOT, role))
    cfg = check_profile(role, info)
    sample = dict(role=role, serial=cfg["serial"], split=split, board=read(ROOT / "board.json"))
    if role == "head_camera" or not robot_ip or robot_ip != cfg["robot_ip"]:
        raise ValueError("Robot IP does not match the wrist camera configuration.")
    sample["robot_ip"] = robot_ip
    import pyrealsense2 as rs
    with ExitStack() as stack:
        pipe, config = rs.pipeline(), rs.config()
        config.enable_device(cfg["serial"])
        for stream, fmt in ((rs.stream.color, rs.format.bgr8), (rs.stream.depth, rs.format.z16)):
            config.enable_stream(stream, cfg["width"], cfg["height"], fmt, cfg["fps"])
        pipe.start(config)
        stack.callback(pipe.stop)
        from rtde_receive import RTDEReceiveInterface
        robot = RTDEReceiveInterface(robot_ip)
        stack.callback(robot.disconnect)
        for _ in range(20):
            pipe.wait_for_frames(5000)
        before = robot_state(robot)
        frames = pipe.wait_for_frames(5000)
        sample["frame_host_time_ns"] = time.monotonic_ns()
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
 * 采集相机数据，包括 RGB-D 帧和机械臂状态（如果适用）
 ================================================================================"""
def robot_state(robot):
    import numpy as np

    speed = np.array(robot.getActualTCPSpeed())
    if speed.shape != (6,) or not np.isfinite(speed).all() or np.linalg.norm(speed) > 0.001:
        raise ValueError("速度无效或未停稳，请静止后重新采集")
    return dict(tcp_pose=list(robot.getActualTCPPose()), q=list(robot.getActualQ()),
                robot_time=robot.getTimestamp(), host_time_ns=time.monotonic_ns())
