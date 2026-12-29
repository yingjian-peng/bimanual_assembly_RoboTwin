"""
文件名称: 01_check_rtde.py
功能说明: 建立左臂 UR3 接收与控制连接，不发送运动命令，打印关节角和 TCP 位姿
"""


"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import time
import numpy as np
from rtde_receive import RTDEReceiveInterface
from rtde_control import RTDEControlInterface



"""================================================================================
* 2.主函数
==================================================================================="""
def main():
    ip = "192.168.100.7"
    ur3_receive = None
    ur3_control = None
    try:
        # (1)ur3机械臂获取与控制连接
        ur3_receive = RTDEReceiveInterface(ip)
        if not ur3_receive.isConnected():
            raise ConnectionError("左臂 UR3 连接失败")

        ur3_control = RTDEControlInterface(ip)
        if not ur3_control.isConnected():
            raise ConnectionError("左臂 UR3 控制连接失败")
        print("左臂 UR3 控制连接成功")

        time.sleep(1)

        # (2)获取左臂 UR3 当前关节角和 TCP 位姿
        ur3_q = ur3_receive.getActualQ()
        ur3_tcp = ur3_receive.getActualTCPPose()

        print("左臂 UR3 关节角 (°)", np.degrees(ur3_q).round(2))        # np.degrees(ur3_q).round(2) 弧度转角度并保留2位小数
        print("左臂 UR3 TCP 位姿 (m, rad)", np.round(ur3_tcp, 6))       # np.round(ur3_tcp, 6) 保留6位小数

        # (3)tcp控制向x轴移动5cm
        ur3_tcp[0] = ur3_tcp[0] + 0.05                      # TCP 在 x 方向移动 5cm
        ur3_control.moveL(ur3_tcp, 0.5, 0.5, True)          # 目标位置, 速度, 加速度, 阻塞模式(是否等待运动完成，True 表示等待)

        # (4)再次获取左臂 UR3 当前关节角和 TCP 位姿
        ur3_q = ur3_receive.getActualQ()
        ur3_tcp = ur3_receive.getActualTCPPose()

        print("左臂 UR3 关节角 (°)", np.degrees(ur3_q).round(2))        # np.degrees(ur3_q).round(2) 弧度转角度并保留2位小数
        print("左臂 UR3 TCP 位姿 (m, rad)", np.round(ur3_tcp, 6))       # np.round(ur3_tcp, 6) 保留6位小数

    except Exception as error:
        print("程序退出，原因为", error)
        raise SystemExit(1)
    finally:
        try:
            if ur3_control is not None:
                try:
                    if ur3_control.isConnected():
                        ur3_control.stopScript()
                finally:
                    ur3_control.disconnect()
        finally:
            if ur3_receive is not None:
                ur3_receive.disconnect()




"""================================================================================
* 3.程序入口
==================================================================================="""
if __name__ == "__main__":
    main()
