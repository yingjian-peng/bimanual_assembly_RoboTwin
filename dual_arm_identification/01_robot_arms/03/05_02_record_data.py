"""
文件名称: 05_02_record_data.py
功能说明: 每次只读采集一台机械臂，保存一个姿态的原始数据
"""

"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import csv
import sys
import time
from pathlib import Path
import numpy as np
from rtde_receive import RTDEReceiveInterface


"""================================================================================
* 2.读取控制器状态，前 44 列与 02_record_static.py 一致
==================================================================================="""
def record(robot, seconds, arm):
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
        raw = robot.getFtRawWrench() if arm == "ur3e" else [None] * 6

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
    data = np.asarray(rows, dtype=float)
    if len(rows) < 2 or data.shape[1] != len(header):
        raise ValueError("未收到完整的 RTDE 数据")
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    print(path.name, len(rows), "帧，已保存")

    dt = np.diff(data[:, 0])
    measured = data[:, :74] if rows[0][-1] is None else data
    if not np.isfinite(measured).all() or dt.min() <= 0 or dt.max() > 0.1 or dt.sum() < 4.9:
        raise ValueError("原始数据已保留，时间戳或数值异常，不能直接用于辨识")
    print("平均采样频率 (Hz)", round(1 / dt.mean(), 2))
    if np.abs(data[:, 8:14]).max() > 0.005 or np.ptp(data[:, 2:8], axis=0).max() > 0.001:
        raise ValueError("原始数据已保留，未通过静止检查")
    print("静止检查通过")


"""================================================================================
* 4.主函数
==================================================================================="""
def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("ur3", "ur3e") or not sys.argv[2].isdigit():
        raise SystemExit("请指定机械臂和姿态编号，例如 ur3 01 或 ur3e 01")
    arm, number = sys.argv[1:]
    folder = Path(__file__).resolve().parents[1] / "data" / "05_static"
    folder.mkdir(parents=True, exist_ok=True)
    print(arm, "姿态", number, "当前接收库未提供实际电流换算力矩")

    if arm == "ur3":
        robot = RTDEReceiveInterface("192.168.100.7", 125.0)
    else:
        fields = ["timestamp", "actual_q", "actual_qd", "actual_current", "joint_temperatures",
                  "actual_TCP_pose", "actual_TCP_speed", "actual_TCP_force", "target_current",
                  "target_moment", "target_q", "target_qd", "target_qdd", "ft_raw_wrench"]
        robot = RTDEReceiveInterface("192.168.100.9", 500.0, fields)
    try:
        if not robot.isConnected():
            raise ConnectionError("连接失败")
        print("连接成功，只读采集 5 秒")
        date = time.strftime("%Y%m%d_%H%M%S")
        rows = record(robot, 5, arm)
    finally:
        robot.disconnect()
        print("已断开连接")
    save_csv(folder / f"{arm}_{number}_{date}.csv", rows)


"""================================================================================
* 5.程序入口
==================================================================================="""
if __name__ == "__main__":
    main()
