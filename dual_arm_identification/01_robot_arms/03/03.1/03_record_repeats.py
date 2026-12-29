"""
文件名称: 03_record_repeats.py
功能说明: 左臂 UR3 多姿态重复采样，每次确认后只读采集一组 5 秒数据
"""

"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import csv
import argparse
from datetime import datetime
import time
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
POSES = ("01", "02", "03", "04", "05", "06", "07", "08")
REPEATS = 3
POSE_TOL = 0.001  # rad，重复姿态各轴均值相对首组的允许偏差


"""================================================================================
* 2.读取控制器状态，前 44 列与 02_record_static.py 一致
==================================================================================="""
def record(robot, seconds):
    rows = []
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        stamp = robot.getTimestamp()
        if rows and stamp == rows[-1][0]:
            continue

        host = time.perf_counter()
        q = robot.getActualQ()
        qd = robot.getActualQd()
        current = robot.getActualCurrent()
        temperature = robot.getJointTemperatures()
        tcp = robot.getActualTCPPose()
        speed = robot.getActualTCPSpeed()
        force = robot.getActualTCPForce()
        target_current = robot.getTargetCurrent()
        target_moment = robot.getTargetMoment()  # 控制器目标力矩，不能当作实测力矩
        target_q = robot.getTargetQ()
        target_qd = robot.getTargetQd()
        target_qdd = robot.getTargetQdd()
        raw = [None] * 6  # UR3 无原始腕部力传感器数据，保留历史 CSV 列位

        if stamp == robot.getTimestamp():
            rows.append([stamp, host, *q, *qd, *current, *temperature, *tcp, *speed, *force,
                         *target_current, *target_moment, *target_q, *target_qd, *target_qdd, *raw])
    return rows


"""================================================================================
* 3.保存数据与检查静止状态
==================================================================================="""
def save_csv(path, rows):
    header = ["controller_s", "host_s"]
    for field in ["q_rad", "qd_rad_s", "current_A", "temperature_C"]:
        for joint in range(1, 7):
            header.append(f"{field}_J{joint}")
    header += ["x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad"]
    header += ["vx_m_s", "vy_m_s", "vz_m_s", "wx_rad_s", "wy_rad_s", "wz_rad_s"]
    header += ["fx_N", "fy_N", "fz_N", "tx_Nm", "ty_Nm", "tz_Nm"]
    for field in ["target_current_A", "target_moment_Nm", "target_q_rad",
                  "target_qd_rad_s", "target_qdd_rad_s2"]:
        for joint in range(1, 7):
            header.append(f"{field}_J{joint}")

    header += ["raw_fx_N", "raw_fy_N", "raw_fz_N", "raw_tx_Nm", "raw_ty_Nm", "raw_tz_Nm"]
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def check(rows, reference=None):
    if len(rows) < 2 or any(len(row) != 80 for row in rows):
        raise ValueError("采样帧数或字段数量不足")
    data = np.asarray(rows, dtype=float)[:, :74]
    if not np.isfinite(data).all():
        raise ValueError("采样字段缺失或异常")
    dt = np.diff(data[:, 0])
    if (dt.min() <= 0 or dt.max() > 0.1 or dt.sum() < 4.9
            or np.any(np.diff(data[:, 1]) <= 0)):
        raise ValueError("采样时间不足或时间戳异常")
    q = data[:, 2:8]
    if np.abs(data[:, 8:14]).max() > 0.005 or np.ptp(q, axis=0).max() > 0.001:
        raise ValueError("未通过静止检查")
    mean = q.mean(axis=0)
    if reference is not None:
        diff = np.abs(mean - reference)
        if diff.max() > POSE_TOL:
            raise ValueError(f"J{diff.argmax()+1} 与首组相差 {diff.max():.6f} rad，请复核姿态")
    return mean


def progress(pose):
    """只统计本脚本生成的合格记录，00 试采和单次采集不计入。"""
    reference = None
    for index in range(1, REPEATS + 1):
        files = list((DATA / "05_static").glob(f"ur3_{pose}_r{index:02}_*.csv"))
        if not files:
            return index, reference
        if len(files) != 1:
            raise ValueError(f"第 {index} 组有多份记录，请先复核")
        rows = np.genfromtxt(files[0], delimiter=",", skip_header=1, ndmin=2)
        mean = check(rows, reference)
        if index == 1:
            reference = mean
    return REPEATS + 1, reference


def capture(pose, index, mode, reference):
    from rtde_receive import RTDEReceiveInterface

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    robot = RTDEReceiveInterface("192.168.100.7", 125.0)
    try:
        if not robot.isConnected():
            raise ConnectionError("左臂 UR3 连接失败")
        print("只读采集 5 秒，请保持静止")
        rows = record(robot, 5)
    finally:
        robot.disconnect()
        print("已断开左臂连接")

    name = f"ur3_{pose}_r{index:02}_{mode}_{stamp}.csv"
    pending = DATA / "03_rejected" / name
    pending.parent.mkdir(parents=True, exist_ok=True)
    save_csv(pending, rows)
    try:
        mean = check(rows, reference)
    except ValueError as error:
        raise SystemExit(f"{error}。未计入重复次数，原始数据保存在 {pending}") from error
    dest = DATA / "05_static" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending.rename(dest)
    print(f"姿态 {pose} 已完成 {index}/{REPEATS} 组，{len(rows)} 帧，文件 {dest}")
    print("关节均值 (rad)", np.round(mean, 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", nargs="?", choices=POSES, help="姿态编号 01～08")
    parser.add_argument("--status", action="store_true", help="离线查询进度")
    args = parser.parse_args()
    pose = args.pose
    if pose is None:
        if not args.status:
            parser.error("请指定姿态编号 01～08，或使用 --status 查看总进度")
        total = 0
        for number in POSES:
            count = progress(number)[0] - 1
            total += count
            print(f"姿态 {number} 已完成 {count}/{REPEATS} 组")
        print(f"左臂 UR3 总进度 {total}/{len(POSES) * REPEATS} 组")
        return
    index, reference = progress(pose)
    print(f"左臂 UR3 姿态 {pose} 已完成 {index-1}/{REPEATS} 组")
    if reference is not None:
        print("首组关节均值 (rad)", np.round(reference, 6))
    if args.status or index > REPEATS:
        return
    mode = "first"
    if index > 1:
        mode = input("与上次相比，连续静置输入 hold，离开后回位输入 return：").strip()
        if mode not in ("hold", "return"):
            raise SystemExit("已取消，未连接真机")
    answer = input(f"左臂姿态 {pose} 第 {index} 组，确认已停稳可采集后输入 {pose}：")
    if answer.strip() != pose:
        raise SystemExit("已取消，未连接真机")
    capture(pose, index, mode, reference)


if __name__ == "__main__":
    main()
