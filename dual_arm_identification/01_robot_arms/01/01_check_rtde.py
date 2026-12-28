"""
文件名称: 01_check_rtde.py
功能说明: 只读连接 UR3 和 UR3e，打印关节角和 TCP 位姿
"""


"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import time
import numpy as np
from rtde_receive import RTDEReceiveInterface



"""================================================================================
* 2.主函数
==================================================================================="""
def main():
    ur3 = None
    ur3e = None
    try:
        print("正在连接左臂 UR3")
        ur3 = RTDEReceiveInterface("192.168.100.7")
        if not ur3.isConnected():
            raise ConnectionError("左臂 UR3 连接失败")
        print("左臂 UR3 连接成功")

        print("正在连接右臂 UR3e")
        ur3e = RTDEReceiveInterface("192.168.100.9")
        if not ur3e.isConnected():
            raise ConnectionError("右臂 UR3e 连接失败")
        print("右臂 UR3e 连接成功")

        time.sleep(1)

        ur3_q = ur3.getActualQ()
        print("左臂 UR3 关节角 (°)", np.degrees(ur3_q).round(2))        # np.degrees(ur3_q).round(2) 弧度转角度并保留2位小数

        ur3_tcp = ur3.getActualTCPPose()
        print("左臂 UR3 TCP 位姿 (m, rad)", np.round(ur3_tcp, 6))       # np.round(ur3_tcp, 6) 保留6位小数

        ur3e_q = ur3e.getActualQ()
        print("右臂 UR3e 关节角 (°)", np.degrees(ur3e_q).round(2))

        ur3e_tcp = ur3e.getActualTCPPose()
        print("右臂 UR3e TCP 位姿 (m, rad)", np.round(ur3e_tcp, 6))

    except Exception as error:
        print("程序退出，原因为", error)
        raise SystemExit(1)
    finally:
        if ur3 is not None:
            ur3.disconnect()
        if ur3e is not None:
            ur3e.disconnect()




"""================================================================================
* 3.程序入口
==================================================================================="""
if __name__ == "__main__":
    main()
