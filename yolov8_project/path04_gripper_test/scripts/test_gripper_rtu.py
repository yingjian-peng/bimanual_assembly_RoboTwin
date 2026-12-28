#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal Ubuntu/Windows test for the DH Modbus-RTU gripper.

The register map and command sequence are taken from DH_gripper.py in
 dual_arm_force_ws. This is not the OnRobot protocol.
"""

import sys
import time
import inspect
from pymodbus.exceptions import ModbusException

try:
    # pymodbus 2.5.x, used by the original DH_gripper.py
    from pymodbus.client.sync import ModbusSerialClient
    _PYMODBUS_VERSION = "2.x"
except ImportError:
    # Compatibility with pymodbus 3.x
    from pymodbus.client import ModbusSerialClient
    _PYMODBUS_VERSION = "3.x"


PORT = "/dev/ttyUSB0"
BAUDRATE = 115200
BYTESIZE = 8
PARITY = "N"
STOPBITS = 1
SLAVE_ID = 1
TIMEOUT = 1.0

# DH gripper Modbus holding-register map.
REG_INIT = 0x0100
REG_FORCE = 0x0101
REG_POSITION = 0x0103
REG_VELOCITY = 0x0104
REG_INIT_FEEDBACK = 0x0200
REG_STATUS = 0x0201

# Position convention from DH_gripper.py:
# 1000 = open, 100 = close.
OPEN_POSITION = 1000
CLOSE_POSITION = 730
TEST_VELOCITY = 20
TEST_FORCE = 20


def _request(client, method_name, **kwargs):
    """Call a pymodbus request with the installed version's unit keyword."""
    method = getattr(client, method_name)
    parameters = inspect.signature(method).parameters
    if "device_id" in parameters:
        kwargs["device_id"] = SLAVE_ID
    elif "slave" in parameters:
        kwargs["slave"] = SLAVE_ID
    elif "unit" in parameters:
        kwargs["unit"] = SLAVE_ID
    else:
        raise RuntimeError(
            f"Unsupported pymodbus API for {method_name}: "
            f"expected device_id, slave, or unit; got {list(parameters)}"
        )
    return method(**kwargs)


def make_client():
    kwargs = {
        "port": PORT,
        "baudrate": BAUDRATE,
        "bytesize": BYTESIZE,
        "parity": PARITY,
        "stopbits": STOPBITS,
        "timeout": TIMEOUT,
    }
    # pymodbus 2.x expects method="rtu"; pymodbus 3.x uses RTU by default
    # and rejects the old keyword.
    if _PYMODBUS_VERSION == "2.x":
        kwargs["method"] = "rtu"
    return ModbusSerialClient(**kwargs)


def _is_error(response):
    return response is None or (
        hasattr(response, "isError") and response.isError()
    )


def read_register(client, address):
    try:
        response = _request(
            client,
            "read_holding_registers",
            address=address,
            count=1,
        )
    except ModbusException as exc:
        raise RuntimeError(
            f"读取寄存器 0x{address:04X} 无响应: {exc}"
        ) from exc
    if _is_error(response) or not getattr(response, "registers", None):
        raise RuntimeError(
            f"读取寄存器 0x{address:04X} 失败: {response}"
        )
    return response.registers[0]


def write_register(client, address, value):
    try:
        response = _request(
            client,
            "write_register",
            address=address,
            value=value,
        )
    except ModbusException as exc:
        raise RuntimeError(
            f"写入寄存器 0x{address:04X} = {value} 无响应: {exc}"
        ) from exc
    if _is_error(response):
        raise RuntimeError(
            f"写入寄存器 0x{address:04X} = {value} 失败: {response}"
        )
    time.sleep(0.1)


def describe_status(value):
    return {
        0: "正在运动",
        1: "停止运动，未夹到物体",
        2: "停止运动，已夹到物体",
        3: "夹住物体后物体掉落",
    }.get(value, f"未知状态 {value}")


def initialize(client):
    # 0x01 is the normal initialization command in DH_gripper.py.
    write_register(client, REG_INIT, 0x01)
    print("初始化命令已发送，请等待夹爪完成初始化。")
    time.sleep(2.0)
    try:
        feedback = read_register(client, REG_INIT_FEEDBACK)
        print(f"初始化反馈: {feedback}")
    except RuntimeError as exc:
        print(f"初始化反馈读取失败: {exc}")


def move_open(client):
    # Match DH_gripper.py: set velocity, then position.
    write_register(client, REG_VELOCITY, TEST_VELOCITY)
    write_register(client, REG_POSITION, OPEN_POSITION)
    print(f"打开命令已发送：速度={TEST_VELOCITY}，位置={OPEN_POSITION}")


def move_close(client):
    # Match DH_gripper.py: set velocity, force, then position.
    write_register(client, REG_VELOCITY, TEST_VELOCITY)
    write_register(client, REG_FORCE, TEST_FORCE)
    write_register(client, REG_POSITION, CLOSE_POSITION)
    print(
        f"关闭命令已发送：速度={TEST_VELOCITY}，"
        f"力={TEST_FORCE}，位置={CLOSE_POSITION}"
    )


def show_feedback(client):
    status = read_register(client, REG_STATUS)
    position = read_register(client, REG_POSITION)
    print(f"状态: {status} ({describe_status(status)})")
    print(f"目标位置寄存器 0x{REG_POSITION:04X}: {position}")


def main():
    print(
        f"Connecting DH gripper: {PORT}, "
        f"{BAUDRATE} baud, {BYTESIZE}-{PARITY}-{STOPBITS}, "
        f"slave {SLAVE_ID}"
    )

    client = make_client()

    try:
        if not client.connect():
            print(f"TEST FAILED: 无法打开串口 {PORT}")
            print("请检查 /dev/ttyUSB0 是否存在、是否被占用，以及当前用户是否有串口权限。")
            return 1

        print("串口已连接。读取 DH 夹爪反馈...")
        try:
            init_feedback = read_register(client, REG_INIT_FEEDBACK)
            status = read_register(client, REG_STATUS)
            print(
                f"连接测试通过：初始化反馈={init_feedback}，"
                f"状态={status} ({describe_status(status)})"
            )
        except RuntimeError as exc:
            print("TEST FAILED: 串口已打开，但 DH Modbus 读反馈失败。")
            print(exc)
            return 1

        print("\n命令: i=初始化, o=打开, c=关闭, s=读取状态, q=退出")
        while True:
            try:
                command = input("> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            try:
                if command == "i":
                    initialize(client)
                elif command == "o":
                    move_open(client)
                elif command == "c":
                    move_close(client)
                elif command == "s":
                    show_feedback(client)
                elif command == "q":
                    break
                elif command:
                    print("请输入 i、o、c、s 或 q。")
            except Exception as exc:
                print(f"命令执行失败: {exc}")

        return 0
    finally:
        client.close()
        print("夹爪连接已关闭。")


if __name__ == "__main__":
    sys.exit(main())
