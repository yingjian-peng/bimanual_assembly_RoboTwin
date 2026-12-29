"""
文件名称: 02_record_static.py
功能说明: 只读采集两台裸臂的静态数据，分别保存为 CSV
"""

"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import csv
import time
from pathlib import Path
from rtde_receive import RTDEReceiveInterface


"""================================================================================
* 2.读取一帧数据，跳过重复时间戳
==================================================================================="""
def read_frame(robot, rows):
    stamp = robot.getTimestamp()            # 控制器时间戳
    if rows and stamp == rows[-1][0]:       # 若时间戳与上一帧相同，跳过
        return

    host_time = time.perf_counter()
    q = robot.getActualQ()                  # 关节位置
    qd = robot.getActualQd()                # 关节速度
    current = robot.getActualCurrent()      # 关节电流
    temperature = robot.getJointTemperatures()  # 关节温度
    pose = robot.getActualTCPPose()         # TCP位姿
    speed = robot.getActualTCPSpeed()       # TCP速度
    force = robot.getActualTCPForce()       # TCP力/力矩

    # 读取过程中若控制器已更新，下一轮重新读取
    if robot.getTimestamp() == stamp:
        rows.append([stamp, host_time, *q, *qd, *current, *temperature, *pose, *speed, *force])


"""================================================================================
* 3.保存原始数据
==================================================================================="""
def save_csv(path, rows):
    header = ["controller_s", "host_s"]
    for field in ["q_rad", "qd_rad_s", "current_A", "temperature_C"]:
        for joint in range(1, 7):
            header.append(f"{field}_J{joint}")
    header += ["x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad"]
    header += ["vx_m_s", "vy_m_s", "vz_m_s", "wx_rad_s", "wy_rad_s", "wz_rad_s"]
    header += ["fx_N", "fy_N", "fz_N", "tx_Nm", "ty_Nm", "tz_Nm"]

    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    print(path.name, len(rows), "帧")


"""================================================================================
* 4.主函数
==================================================================================="""
def main():
    ur3 = None
    ur3e = None
    left = []
    right = []
    folder = Path(__file__).resolve().parent / "data" / "02_static"
    folder.mkdir(parents=True, exist_ok=True)

    try:
        ur3 = RTDEReceiveInterface("192.168.100.7", 125.0)
        if not ur3.isConnected():
            raise ConnectionError("左臂 UR3 连接失败")
        print("左臂 UR3 连接成功")

        ur3e = RTDEReceiveInterface("192.168.100.9", 500.0)
        if not ur3e.isConnected():
            raise ConnectionError("右臂 UR3e 连接失败")
        print("右臂 UR3e 连接成功")
        time.sleep(2)

        print("开始采集 30 秒")
        date = time.strftime("%Y%m%d_%H%M%S")
        start = time.perf_counter()
        while time.perf_counter() - start < 30:
            read_frame(ur3, left)
            read_frame(ur3e, right)

        save_csv(folder / f"ur3_static_{date}.csv", left)
        save_csv(folder / f"ur3e_static_{date}.csv", right)
        if not ur3.isConnected() or not ur3e.isConnected():
            raise ConnectionError("采集期间连接中断，请检查数据")
    finally:
        if ur3 is not None:
            ur3.disconnect()
        if ur3e is not None:
            ur3e.disconnect()


"""================================================================================
* 5.程序入口
==================================================================================="""
if __name__ == "__main__":
    main()
