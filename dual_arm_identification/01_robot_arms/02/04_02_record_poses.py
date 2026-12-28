"""
文件名称: 04_02_record_poses.py
功能说明: 示教器调整并停稳后，只读采集指定机械臂的一个姿态，采完退出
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
* 2.检查采样质量，阈值只用于筛选静止数据
==================================================================================="""
def check_static(rows):
    data = np.array(rows)
    if len(rows) < 2 or data.shape[1] != 20 or not np.isfinite(data).all():
        raise ValueError("采样数据不完整")
    dt = np.diff(data[:, 0])
    if dt.min() <= 0 or dt.max() > 0.1 or dt.sum() < 1.9:
        raise ValueError("时间戳异常或采样不足")
    if np.max(np.abs(data[:, 8:14])) > 0.005 or np.ptp(data[:, 2:8], axis=0).max() > 0.001:
        raise ValueError("关节未停稳，请检查后重新采集")


"""================================================================================
* 3.主函数
==================================================================================="""
def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("ur3", "ur3e") or sys.argv[2] not in ("02", "03", "04", "05"):
        raise SystemExit("用法: python 04_02_record_poses.py ur3 02  或  ur3e 02，编号 02 到 05")
    arm, number = sys.argv[1:]
    folder = Path(__file__).resolve().parents[1] / "data" / "04_poses"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{arm}_{number}.csv"
    if path.exists():
        raise SystemExit(f"{path.name} 已存在，不覆盖")

    if arm == "ur3":
        robot = RTDEReceiveInterface("192.168.100.7", 125.0)
    else:
        robot = RTDEReceiveInterface("192.168.100.9", 500.0)

    rows = []
    try:
        if not robot.isConnected():
            raise ConnectionError("连接失败")
        print(arm, number, "只读采集 2 秒")
        start = time.perf_counter()
        while time.perf_counter() - start < 2:
            stamp = robot.getTimestamp()
            if rows and stamp == rows[-1][0]:
                continue
            host = time.perf_counter()
            q = robot.getActualQ()
            qd = robot.getActualQd()
            tcp = robot.getActualTCPPose()
            if stamp == robot.getTimestamp():
                rows.append([stamp, host, *q, *qd, *tcp])
    finally:
        robot.disconnect()

    check_static(rows)
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["controller_s", "host_s", "q1", "q2", "q3", "q4", "q5", "q6",
                         "qd1", "qd2", "qd3", "qd4", "qd5", "qd6",
                         "x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad"])
        writer.writerows(rows)
    print(path.name, len(rows), "帧，已断开连接")


"""================================================================================
* 4.程序入口
==================================================================================="""
if __name__ == "__main__":
    main()
