#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DH_gripper functions - 最终修复版
Copyright © 2023 venka <venkaa@88.com>

Python implementation of DH gripper control via Modbus RTU
适用于 pymodbus 3.x 版本
"""

# sudo chmod 666 /dev/ttyUSB0





import time
import sys
import serial
from pymodbus.client import ModbusSerialClient



class DHGripper:
    """
    DH二指夹爪控制类
    通过Modbus RTU协议控制夹爪
    适用于 pymodbus 3.x 版本
    """
    
    # Modbus寄存器地址定义
    REG_INIT = 0x0100           # 初始化寄存器
    REG_FORCE = 0x0101          # 力设置寄存器
    REG_POSITION = 0x0103       # 位置设置寄存器
    REG_VELOCITY = 0x0104       # 速度设置寄存器
    
    REG_INIT_FEEDBACK = 0x0200  # 初始化反馈寄存器
    REG_GRIPPER_FEEDBACK = 0x0201  # 夹爪状态反馈寄存器
    REG_CURRENT = 0x0204        # 电流读取寄存器
    
    REG_SAVE_PARAMS = 0x0300    # 保存参数寄存器
    REG_DIRECTION = 0x0301      # 初始化方向寄存器
    REG_GRIPPER_ID = 0x0302     # 夹爪ID寄存器
    REG_BAUD_MODE = 0x0303      # 波特率模式寄存器
    REG_STOP_BIT = 0x0304       # 停止位寄存器
    REG_VERIFY_BIT = 0x0305     # 校验位寄存器

    # 波特率模式对应表
    BAUD_MODES = {
        0: 115200,
        1: 57600,
        2: 38400,
        3: 19200,
        4: 9600,
        5: 4800,
    }

    # 夹爪状态定义
    GRIPPER_STATUS = {
        0: "正在运动",
        1: "停止运动，未夹到物体",
        2: "停止运动，已夹到物体",
        3: "夹住物体后物体掉落",
    }

    def __init__(self, port: str, baud: int = 115200, parity: str = 'N', 
                 data_bits: int = 8, stop_bits: int = 1, slave_id: int = 1,
                 command_delay: float = 0.1):
        """
        初始化夹爪连接
        
        Args:
            port: 串口端口 (如 '/dev/ttyUSB0')
            baud: 波特率 (默认 115200)
            parity: 校验位 ('N': 无校验, 'O': 奇校验, 'E': 偶校验)
            data_bits: 数据位 (默认 8)
            stop_bits: 停止位 (默认 1)
            slave_id: Modbus从站地址 (默认 1)
            command_delay: 命令间隔延迟（秒，默认0.1）
        """
        self.port = port
        self.baud = baud
        self.parity = parity
        self.data_bits = data_bits
        self.stop_bits = stop_bits
        self.slave_id = slave_id
        self.command_delay = command_delay
        self.client = None
        
        try:
            # 创建Modbus RTU客户端
            self.client = ModbusSerialClient(
                port=self.port,
                baudrate=self.baud,
                parity=self.parity,
                bytesize=self.data_bits,
                stopbits=self.stop_bits,
                timeout=1.0
            )
            
            # 连接到设备
            if not self.client.connect():
                raise ConnectionError(f"无法连接到串口 {self.port}")
            
            print(f"已连接到夹爪，端口: {self.port}, 从站ID: {self.slave_id}")
            time.sleep(0.1)
        except Exception as e:
            self.client = None
            print(f"连接失败: {e}")
            raise


    def _write_register(self, address: int, value: int) -> bool:
        """
        写入单个寄存器
        
        Args:
            address: 寄存器地址
            value: 要写入的值
            
        Returns:
            bool: 操作是否成功
        """
        if not self.client:
            print("错误: 未连接到设备")
            return False
        
        try:
            # 注意：pymodbus 3.x 中所有参数都必须是关键字参数
            result = self.client.write_register(address=address, value=value, slave=self.slave_id)
            
            if hasattr(result, 'isError') and result.isError():
                print(f"写入寄存器 0x{address:04X} 失败")
                return False
            
            time.sleep(self.command_delay)
            return True
            
        except Exception as e:
            print(f"写入寄存器 0x{address:04X} 时发生错误: {e}")
            return False



    def _read_register(self, address: int, count: int = 1) -> int:
        """
        读取寄存器
        
        Args:
            address: 寄存器地址
            count: 要读取的寄存器数量（默认为1）
            
        Returns:
            int: 寄存器值，失败返回 -1
        """
        if not self.client:
            print("错误: 未连接到设备")
            return -1
        
        try:
            # 注意：pymodbus 3.x 中所有参数都必须是关键字参数
            result = self.client.read_holding_registers(address=address, count=count, slave=self.slave_id)
            
            if hasattr(result, 'isError') and result.isError():
                print(f"读取寄存器 0x{address:04X} 失败")
                return -1
            
            if hasattr(result, 'registers') and result.registers:
                time.sleep(self.command_delay)
                if count == 1:
                    return result.registers[0]
                return result.registers
            
            return -1
            
        except Exception as e:
            print(f"读取寄存器 0x{address:04X} 时发生错误: {e}")
            return -1



    def init_gripper(self) -> bool:
        """
        初始化夹爪（普通初始化）
        
        Returns:
            bool: 操作是否成功
        """
        return self._write_register(self.REG_INIT, 0x01)



    def init_full_gripper(self) -> bool:
        """
        完全初始化夹爪（包含参数保存）
        需要等待约10秒完成
        
        Returns:
            bool: 操作是否成功
        """
        result = self._write_register(self.REG_INIT, 0xA5)
        if not result:
            return False
        
        print("正在完全初始化，请等待7秒...")
        time.sleep(7)
        
        # 保存参数
        self._write_register(self.REG_SAVE_PARAMS, 0x02)
        print("正在保存参数，请等待3秒...")
        time.sleep(3)
        
        return True



    def set_force(self, force_value: int) -> bool:
        """
        设置夹爪力（范围: 20-100）
        
        Args:
            force_value: 力值 (20-100)
            
        Returns:
            bool: 操作是否成功
        """
        if not (20 <= force_value <= 100):
            print("力值范围应为 20 到 100")
            return False
        return self._write_register(self.REG_FORCE, force_value)



    def read_force(self) -> int:
        """
        读取当前设置的力值
        
        Returns:
            int: 力值，失败返回 -1
        """
        return self._read_register(self.REG_FORCE)



    def read_current(self) -> int:
        """
        读取电流值
        
        Returns:
            int: 电流值，失败返回 -1
        """
        return self._read_register(self.REG_CURRENT)



    def set_position(self, position: int) -> bool:
        """
        设置夹爪位置（范围: 0-1000）
        0表示完全张开，1000表示完全闭合
        
        Args:
            position: 位置值 (0-1000)
            
        Returns:
            bool: 操作是否成功
        """
        if not (0 <= position <= 1000):
            print("位置范围应为 0 到 1000")
            return False
        return self._write_register(self.REG_POSITION, position)



    def read_set_position(self) -> int:
        """
        读取设定的目标位置
        
        Returns:
            int: 目标位置值，失败返回 -1
        """
        return self._read_register(self.REG_POSITION)



    def read_current_position(self) -> int:
        """
        读取当前实际位置
        
        Returns:
            int: 当前位置值，失败返回 -1
        """
        return self._read_register(self.REG_POSITION)



    def wait_arrive_position(self, timeout: float = 10.0) -> bool:
        """
        等待夹爪到达目标位置
        
        Args:
            timeout: 超时时间（秒）
            
        Returns:
            bool: 是否到达目标位置
        """
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            feedback = self._read_register(self.REG_GRIPPER_FEEDBACK)
            
            if feedback == 0:  # 0表示正在运动
                pass
            elif feedback == 1:
                # print("  ...夹爪已停止，未夹到物体")
                return True
            elif feedback == 2:
                print("  ...夹爪已停止，已夹到物体")
                return True
            elif feedback == 3:
                print("  ...夹住物体后物体掉落")
                return True
            elif feedback == -1:
                print("  ...读取状态失败")
                return False
            else:
                print(f"  ...未知状态: {feedback}")
                return True
            
            time.sleep(0.2)  # 200ms轮询间隔
        
        print("等待位置超时")
        return False



    def set_velocity(self, velocity: int) -> bool:
        """
        设置夹爪速度（范围: 1-100）
        
        Args:
            velocity: 速度值 (1-100)
            
        Returns:
            bool: 操作是否成功
        """
        if not (1 <= velocity <= 100):
            print("速度范围应为 1 到 100")
            return False
        return self._write_register(self.REG_VELOCITY, velocity)



    def read_velocity(self) -> int:
        """
        读取设置的速度值
        
        Returns:
            int: 速度值，失败返回 -1
        """
        return self._read_register(self.REG_VELOCITY)



    def get_init_feedback(self) -> int:
        """
        获取初始化状态反馈
        
        Returns:
            int: 0-未初始化, 1-初始化成功, 2-正在初始化, -1-读取失败
        """
        return self._read_register(self.REG_INIT_FEEDBACK)



    def get_gripper_feedback(self) -> int:
        """
        获取夹爪状态反馈
        
        Returns:
            int: 0-正在运动, 1-停止且未夹物, 2-停止且已夹物, 3-物体掉落, -1-读取失败
        """
        return self._read_register(self.REG_GRIPPER_FEEDBACK)



    def get_gripper_status_text(self) -> str:
        """
        获取夹爪状态的文字描述
        
        Returns:
            str: 状态描述
        """
        status = self.get_gripper_feedback()
        return self.GRIPPER_STATUS.get(status, f"未知状态: {status}")



    def set_init_direction(self, direction: int) -> bool:
        """
        设置初始化方向
        
        Args:
            direction: 0-张开状态, 1-闭合状态
            
        Returns:
            bool: 操作是否成功
        """
        if direction not in [0, 1]:
            print("方向值应为 0 或 1")
            return False
        return self._write_register(self.REG_DIRECTION, direction)



    def set_gripper_id(self, gripper_id: int) -> bool:
        """
        设置夹爪ID
        
        Args:
            gripper_id: ID值 (0-247)
            
        Returns:
            bool: 操作是否成功
        """
        if not (0 <= gripper_id <= 247):
            print("ID范围应为 0 到 247")
            return False
        return self._write_register(self.REG_GRIPPER_ID, gripper_id)



    def read_gripper_id(self) -> int:
        """
        读取夹爪ID
        
        Returns:
            int: 夹爪ID，失败返回 -1
        """
        return self._read_register(self.REG_GRIPPER_ID)



    def set_baud_mode(self, baud_mode: int) -> bool:
        """
        设置波特率模式
        
        Args:
            baud_mode: 
                0: 115200
                1: 57600
                2: 38400
                3: 19200
                4: 9600
                5: 4800
                
        Returns:
            bool: 操作是否成功
        """
        if baud_mode not in self.BAUD_MODES:
            print("波特率模式说明：")
            for mode, rate in self.BAUD_MODES.items():
                print(f"  模式 {mode}: {rate} baud")
            return False
        return self._write_register(self.REG_BAUD_MODE, baud_mode)



    def read_baud_mode(self) -> int:
        """
        读取波特率模式
        
        Returns:
            int: 波特率模式，失败返回 -1
        """
        return self._read_register(self.REG_BAUD_MODE)



    def set_stop_bits(self, stop_bit: int) -> bool:
        """
        设置停止位
        
        Args:
            stop_bit: 0 或 1
            
        Returns:
            bool: 操作是否成功
        """
        if stop_bit not in [0, 1]:
            print("停止位应为 0 或 1")
            return False
        return self._write_register(self.REG_STOP_BIT, stop_bit)



    def read_stop_bits(self) -> int:
        """
        读取停止位设置
        
        Returns:
            int: 停止位值，失败返回 -1
        """
        return self._read_register(self.REG_STOP_BIT)



    def set_verify_bit(self, verify_bit: int) -> bool:
        """
        设置校验位
        
        Args:
            verify_bit: 0-无校验, 1-奇校验, 2-偶校验
            
        Returns:
            bool: 操作是否成功
        """
        if verify_bit not in [0, 1, 2]:
            print("校验位说明：")
            print("  0: 无校验")
            print("  1: 奇校验")
            print("  2: 偶校验")
            return False
        return self._write_register(self.REG_VERIFY_BIT, verify_bit)



    def read_verify_bit(self) -> int:
        """
        读取校验位设置
        
        Returns:
            int: 校验位值，失败返回 -1
        """
        return self._read_register(self.REG_VERIFY_BIT)



    def open_gripper(self, velocity: int = 50) -> bool:
        """
        打开夹爪（便捷方法）
        
        Args:
            velocity: 速度 (1-100)
            
        Returns:
            bool: 操作是否成功
        """
        self.set_velocity(velocity)
        time.sleep(0.05)
        return self.set_position(1000)



    def close_gripper(self, velocity: int = 50, force: int = 50) -> bool:
        """
        关闭夹爪（便捷方法）
        
        Args:
            velocity: 速度 (1-100)
            force: 力值 (20-100)
            
        Returns:
            bool: 操作是否成功
        """
        self.set_velocity(velocity)
        time.sleep(0.05)
        self.set_force(force)
        time.sleep(0.05)
        return self.set_position(100)



    def grasp_gripper(self, position: int = 200, velocity: int = 50, force: int = 50, 
              wait: bool = True) -> bool:
        """
        执行夹爪抓取动作
        
        Args:
            position: 目标位置 (0-1000)
            velocity: 速度 (1-100)
            force: 力值 (20-100)
            wait: 是否等待到达位置
            
        Returns:
            bool: 操作是否成功
        """
        self.set_force(force)
        time.sleep(0.05)
        self.set_velocity(velocity)
        time.sleep(0.05)
        result = self.set_position(position)
        if wait and result:
            self.wait_arrive_position()
        return result


    def close(self):
        """
        关闭Modbus连接
        """
        if hasattr(self, 'client') and self.client:
            self.client.close()
            self.client = None
            print("夹爪连接已关闭")



    def __enter__(self):
        """支持with语句"""
        return self



    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出with语句时自动关闭连接"""
        self.close()




# 使用示例
if __name__ == "__main__":
    """
    基本使用示例
    """
    try:
        # 创建夹爪对象
        gripper = DHGripper(
            port="/dev/ttyUSB0",
            baud=115200,
            parity='N',
            data_bits=8,
            stop_bits=1,
            slave_id=1
        )
        
        # 初始化夹爪
        print("初始化夹爪...")
        gripper.init_gripper()
        time.sleep(2)
        
        # 设置参数
        gripper.set_force(30)
        gripper.set_velocity(30)
        
        # 打开夹爪
        print("打开夹爪...")
        gripper.open_gripper(velocity=30)
        time.sleep(2)
        
        # 移动到中间位置
        print("移动到位置 500...")
        gripper.set_position(500)
        time.sleep(2)
        
        # 关闭夹爪
        print("关闭夹爪...")
        gripper.close_gripper(velocity=30, force=30)
        time.sleep(2)
        
        # 读取状态
        print("\n当前状态:")
        print(f"位置: {gripper.read_current_position()}")
        print(f"力: {gripper.read_force()}")
        print(f"速度: {gripper.read_velocity()}")
        print(f"状态: {gripper.get_gripper_status_text()}")
        
        # 关闭连接
        gripper.close()
        
    except Exception as e:
        print(f"错误: {e}")


