"""
文件名称: 04_01_read_calibration.py
功能说明: 只接收 UR Primary 只读端口 30011 的运动学校准数据
"""

"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import json
import socket
import struct
import time
from pathlib import Path


"""================================================================================
* 2.读取 Robot State 消息中的 Kinematics Info 子包
==================================================================================="""
def read_dh(stream):
    end = time.monotonic() + 6
    while time.monotonic() < end:
        size, kind = struct.unpack(">IB", stream.read(5))
        if not 5 <= size <= 1000000:
            raise ValueError("消息长度异常")
        packet = stream.read(size - 5)
        if kind != 16:
            continue

        while packet:
            length, subtype = struct.unpack(">IB", packet[:5])
            if not 5 <= length <= len(packet):
                raise ValueError("子包长度异常")
            if subtype == 5:
                values = struct.unpack(">6I24dI", packet[5:length])
                return dict(checksum=values[:6], theta_rad=values[6:12],
                            a_m=values[12:18], d_m=values[18:24],
                            alpha_rad=values[24:30], calibration_status=values[30])
            packet = packet[length:]
    raise TimeoutError("未收到运动学校准子包")


"""================================================================================
* 3.分别读取并保存，不写入控制器或 URDF
==================================================================================="""
def record(name, ip):
    try:
        with socket.create_connection((ip, 30011), timeout=4,
                                      source_address=("192.168.100.19", 0)) as client:
            with client.makefile("rb") as stream:
                dh = read_dh(stream)
        folder = Path(__file__).resolve().parents[1] / "data" / "04_calibration"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        with path.open("x", encoding="utf-8") as file:
            json.dump(dict(ip=ip, **dh), file, indent=2, allow_nan=False)
        print(name, path.name, dh)
        return True
    except (OSError, ValueError, struct.error) as error:
        print(name, "读取失败", error)
        return False


"""================================================================================
* 4.程序入口
==================================================================================="""
if __name__ == "__main__":
    left = record("ur3", "192.168.100.7")
    right = record("ur3e", "192.168.100.9")
    if not left or not right:
        raise SystemExit(1)
