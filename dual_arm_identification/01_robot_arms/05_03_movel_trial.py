"""
左臂 UR3 裸法兰竖直移动。默认只读，右臂始终只读，不自动返回。
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


"""================================================================================
* 1.两臂均须停在离线检查过的起点
==================================================================================="""
folder = Path(__file__).parent / "data"
left_ip = "192.168.100.7"
up = np.array([np.sqrt(3)/2, 0., 0.5])


def add_direction(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--up-mm", type=int, choices=[1, 5], dest="mm", default=1)
    group.add_argument("--down-mm", type=int, choices=[20], dest="down_mm")


def distance_mm(args):
    return -args.down_mm if args.down_mm is not None else args.mm


def trial_start(mm):
    if mm == 1:
        path = folder / "05_03_live/sync_20261227_202454_203463.csv"
        row = np.loadtxt(path, delimiter=",", skiprows=1)[-1]
        if row.shape != (17,) or row[4] != 1 or not np.isfinite(row).all():
            raise RuntimeError("离线参考帧无效")
        return row[5:], [0.062017, -0.409967, 0.059179]
    if mm == 5:
        center = 9270.448
        tcp = [0.062880, -0.409969, 0.059687]
    elif mm == -20:
        # 5 mm 上移结束后 1 s 的停稳段，TCP 基准来自该段的末端反馈。
        center = 9596.344
        tcp = [0.067216, -0.409968, 0.062177]
    else:
        raise ValueError("没有该试验段")
    # 固定使用上次上移结束后的静止段，不能用每次启动时的当前位置替换。
    path = folder / "05_03_live/sync_20261227_204049_211215.csv"
    rows = np.loadtxt(path, delimiter=",", skiprows=1)
    samples = rows[(abs(rows[:, 2] - center) < 0.45) & (rows[:, 4] == 1), 5:]
    if samples.shape[1] != 12 or len(samples) < 20 or not np.isfinite(samples).all():
        raise RuntimeError("缺少上移后的有效参考帧")
    if np.ptp(samples, axis=0).max() > np.radians(0.03):
        raise RuntimeError("上次终点未停稳")
    return np.median(samples, axis=0), tcp


def stable_pose(left):
    # 使用不同控制器帧，避免把单帧波动作为整次试验的起点。
    samples = []
    stamp = left.getTimestamp()
    for _ in range(40):
        time.sleep(0.01)
        current = left.getTimestamp()
        if current <= stamp:
            continue
        pose = np.asarray(left.getActualTCPPose(), dtype=float)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise RuntimeError("TCP 数据异常")
        if not np.allclose(left.getActualQd(), 0, atol=0.002):
            raise RuntimeError("采样期间左臂未停稳")
        samples.append(pose)
        stamp = current
        if len(samples) == 15:
            return np.median(samples, axis=0)
    raise RuntimeError("TCP 新鲜帧不足")


def rotation_angle(a, b):
    # 旋转向量转单位四元数，用最短弧计算两姿态的夹角（rad）。
    def quaternion(v):
        half = np.linalg.norm(v) / 2
        return np.r_[np.cos(half), 0.5 * np.sinc(half / np.pi) * v]

    q1, q2 = quaternion(a), quaternion(b)
    if q1 @ q2 < 0:
        q2 = -q2
    return 4 * np.arctan2(np.linalg.norm(q1 - q2), np.linalg.norm(q1 + q2))


def compare_pose(start, pose, label):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise RuntimeError("TCP 数据异常")
    delta = (pose - start) * 1000
    print(label, "XYZ 差 (mm)", delta[:3].round(5), "旋转向量分量差 (mrad)", delta[3:].round(5))
    print("位置差 (mm)", round(np.linalg.norm(delta[:3]), 5),
          "相对转角 (mrad)", round(rotation_angle(start[3:], pose[3:])*1000, 5))
    if np.any(abs(delta[:3]) > 0.1):
        raise RuntimeError(f"{label}位置分量差超过 0.1 mm")
    if np.any(abs(delta[3:]) > 0.1):
        raise RuntimeError(f"{label}姿态分量差超过 0.1 mrad")


def absolute_goal():
    # 首次下行的首个静止反馈帧近似当时的起点，原指令的精确目标未写入 CSV。
    path = folder / "05_03_movel/ur3_down20mm_20261227_210003_503674.csv"
    initial = np.loadtxt(path, delimiter=",", skiprows=1, max_rows=1)[2:8]
    if not np.isfinite(initial).all() or np.linalg.norm(initial[:3] - trial_start(-20)[1]) > 0.0002:
        raise RuntimeError("原始下行记录与试验起点不一致")
    target = initial.copy()
    target[:3] -= 0.020 * up
    return target


def remaining(start, target):
    delta = (target[:3] - start[:3]) * 1000
    down = -delta @ up
    lateral = np.linalg.norm(delta + down * up)
    print("当前到固定终点：下移 %.3f mm，横向差 %.3f mm" % (down, lateral))
    if not -0.2 <= down <= 20.2 or not lateral <= 0.2:
        raise RuntimeError("当前位置超出原下行路径")
    return down


def check_start(left, right, reference, runtime):
    q_ref, tcp_ref = reference
    stamps = [left.getTimestamp(), right.getTimestamp()]
    for _ in range(10):
        time.sleep(0.03)
        for robot, q0 in [(left, q_ref[:6]), (right, q_ref[6:])]:
            if not robot.isConnected() or robot.getRobotMode() != 7 or robot.getSafetyMode() != 1:
                raise RuntimeError("连接、运行模式或安全模式异常")
            delta = np.degrees(np.asarray(robot.getActualQ()) - q0)
            if not np.allclose(delta, 0, atol=0.03, rtol=0):
                name = "UR3" if robot is left else "UR3e"
                raise RuntimeError(f"{name} 偏离本段起点，J1–J6 差值 (°) {delta.round(4)}")
            if not np.allclose(robot.getActualQd(), 0, atol=0.002):
                raise RuntimeError("机械臂未停稳")
    if not (left.getTimestamp() > stamps[0] and right.getTimestamp() > stamps[1]):
        raise RuntimeError("控制器时间戳未更新")
    if left.getRuntimeState() != runtime or right.getRuntimeState() != 1:
        raise RuntimeError("控制器程序状态不符合预期")
    pose = stable_pose(left)
    if np.linalg.norm(pose[:3] - tcp_ref) > 0.0002:
        raise RuntimeError("左臂 TCP 与上次只读核对位置相差超过 0.2 mm")
    return pose


"""================================================================================
* 2.仅执行一次直线运动，记录实测位置、速度和关节数据
==================================================================================="""
def move_once(control, left, right, start, writer, confirmed, mm):
    direction = "下移" if mm < 0 else "上移"
    length = abs(mm)
    target = start.copy()
    # 左臂基座绕平台 Y 轴倾斜 -60°，平台向上对应基座 +X、+Z。
    target[:3] += up * (mm / 1000)
    offset = np.asarray(control.getTCPOffset())
    if offset.shape != (6,) or not np.allclose(offset, 0, atol=1e-6):
        raise RuntimeError("左臂 TCP 偏移非零，取消运动")
    if not control.isPoseWithinSafetyLimits(target.tolist()):
        raise RuntimeError("目标未通过控制器限位检查")

    compare_pose(start, stable_pose(left), "下发前稳态")
    previous = control.getAsyncOperationProgress()
    if previous >= 0:
        raise RuntimeError("已有异步任务")
    if time.monotonic() - confirmed > 8:
        raise RuntimeError("控制连接准备耗时过长，取消运动")
    if left.getSafetyMode() != 1 or right.getSafetyMode() != 1:
        raise RuntimeError("下发前安全模式改变")
    if not np.allclose(right.getActualQd(), 0, atol=0.002):
        raise RuntimeError("下发前右臂未停稳")
    compare_pose(start, left.getActualTCPPose(), "下发前末帧")
    print(f"即将执行左臂{direction} {length} mm，速度 1 mm/s，不自动返回。", flush=True)
    begin = time.monotonic()
    stamp = left.getTimestamp()
    right_stamp = right.getTimestamp()
    updated = right_updated = begin
    try:
        # 单条异步指令。后面的循环只监测和记录，不连续发送目标点。
        if not control.moveL(target.tolist(), 0.001, 0.002, True):
            raise RuntimeError("moveL 未成功")
        while True:
            time.sleep(0.01)
            now = time.monotonic()
            if now - begin > length + 5:
                raise RuntimeError("运动超时")
            if not left.isConnected() or not right.isConnected() or not control.isConnected():
                raise RuntimeError("连接中断")
            if left.getSafetyMode() != 1 or right.getSafetyMode() != 1:
                raise RuntimeError("安全模式改变")
            if left.getRuntimeState() != 2 or right.getRuntimeState() != 1:
                raise RuntimeError("控制器程序状态改变")
            if not np.allclose(right.getActualQd(), 0, atol=0.002):
                raise RuntimeError("右臂发生运动")
            right_time = right.getTimestamp()
            if right_time > right_stamp:
                right_stamp, right_updated = right_time, now
            if now - min(updated, right_updated) > 0.15:
                raise RuntimeError("反馈停更或监测超时")
            current = left.getTimestamp()
            if not current > stamp:
                continue
            stamp, updated = current, now
            pose = np.asarray(left.getActualTCPPose())
            speed = left.getActualTCPSpeed()
            writer.writerow([stamp, now, *pose, *speed, *left.getActualQ(),
                             *left.getActualQd(), *left.getActualCurrent()])
            displacement = (pose[:3] - start[:3]) * 1000
            height = displacement @ up
            progress_mm = height * np.sign(mm)
            if not (-0.3 < progress_mm < length + 0.3 and np.linalg.norm(displacement) < length + 0.3):
                raise RuntimeError("位移反馈异常")
            if not np.linalg.norm(displacement - height * up) < 0.3:
                raise RuntimeError("侧向偏移异常")
            if not np.linalg.norm(speed[:3]) < 0.005:
                raise RuntimeError("速度反馈异常")
            progress = control.getAsyncOperationProgress()
            if progress < 0 and progress != previous:
                if not np.linalg.norm(pose[:3] - target[:3]) < 0.0002:
                    raise RuntimeError("终点偏差过大")
                print("左臂基座系实测位移 (mm)", ((pose[:3] - start[:3])*1000).round(4))
                return
    except BaseException:
        print("试验异常，尝试停止左臂。请现场确认已停稳。", flush=True)
        control.stopL(0.05)
        raise


"""================================================================================
* 3.默认仅检查。只有现场确认后才创建左臂控制接口
==================================================================================="""
def main(execute, mm=1):
    from rtde_receive import RTDEReceiveInterface

    reference = trial_start(mm)
    left = right = control = None
    try:
        left = RTDEReceiveInterface(left_ip)
        right = RTDEReceiveInterface("192.168.100.9")
        time.sleep(0.5)
        if mm == -20 and not execute:
            # 只读测量允许从路径中间检查，不要求左臂回到第一帧。
            target = absolute_goal()
            current = np.asarray(left.getActualQ())
            pose = stable_pose(left)
            reference = (np.r_[current, reference[0][6:]], pose[:3])
            print("原下行绝对终点估计 (m, rad)", target.round(7))
        start = check_start(left, right, reference, 1)
        print("左臂 TCP (m, rad)", start.round(6))
        if not execute:
            if mm == -20:
                remaining(start, target)
            compare_pose(start, stable_pose(left), "只读稳态")
            compare_pose(start, left.getActualTCPPose(), "只读末帧")
            print("只读检查结束，未创建控制连接。")
            return
        if not sys.stdin.isatty():
            raise RuntimeError("仅允许在现场交互终端确认")
        print("确认两臂空载、现场净空和防护有效、MuJoCo 显示 LIVE。")
        direction, tag = ("下移", "DOWN") if mm < 0 else ("上移", "UP")
        print(f"确认后将上传左臂控制脚本并{direction} {abs(mm)} mm，1 mm/s，约 {abs(mm) + 0.5} 秒，不回程。")
        code = f"UR3-{tag}-{abs(mm)}MM"
        prompt = time.monotonic()
        if input(f"输入 {code} 确认，其他输入取消 > ") != code:
            return
        confirmed = time.monotonic()
        if confirmed - prompt > 30:
            raise RuntimeError("确认超时")
        before = check_start(left, right, reference, 1)
        compare_pose(start, before, "现场确认后")
        from rtde_control import RTDEControlInterface

        output = folder / "05_03_movel"
        output.mkdir(exist_ok=True)
        filename = output / f"ur3_{tag.lower()}{abs(mm)}mm_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        with filename.open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["controller_s", "host_s", "x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad",
                             "vx_m_s", "vy_m_s", "vz_m_s", "wx_rad_s", "wy_rad_s", "wz_rad_s"] +
                            [f"{field}_J{i}" for field in ("q_rad", "qd_rad_s", "current_A") for i in range(1, 7)])
            control = RTDEControlInterface(left_ip)
            start = check_start(left, right, reference, 2)
            compare_pose(before, start, "控制连接后")
            move_once(control, left, right, start, writer, confirmed, mm)
            print("记录已保存", filename)
    finally:
        if control is not None:
            try:
                control.stopScript()
            finally:
                control.disconnect()
        if right is not None:
            right.disconnect()
        if left is not None:
            left.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_direction(parser)
    parser.add_argument("--execute", action="store_true", help="申请现场确认真机运动")
    try:
        args = parser.parse_args()
        main(args.execute, distance_mm(args))
    except (Exception, KeyboardInterrupt) as error:
        print("程序退出", error)
        raise SystemExit(1)
