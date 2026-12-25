#!/usr/bin/env python3
"""
文件名称: left_ur3_control_class.py
功能说明: 基于RTDE Python接口的双臂机器人左臂UR3机械臂控制类(不包含夹爪控制)
说明:
    - 机械臂型号: UR3 (非 e 系列)
    - 安装方式: 与右臂 UR3e 左右对称安装
"""

"""================================================================================
* 1.库/支持包引用
================================================================================"""
# ----------------------- python默认接口库 -----------------------------
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
# ----------------------- UR机械臂控制接口 ------------------------------
from rtde_control import RTDEControlInterface as RTDEControl        # UR机械臂控制接口
from rtde_receive import RTDEReceiveInterface as RTDEReceive        # UR机械臂通讯接口




"""================================================================================
* 2.左臂 UR3 控制类
* 功能: 封装UR3机械臂的连接和控制功能(含左右对称的运动学/动力学变换接口)
================================================================================"""
class left_ur3_class:
    #*********************** 类建立基本函数 ******************************************
    """----------------------------------------------------------------------------
    参数: ip_address: 机械臂的IP地址
    注意: 如果连接失败，构造函数会直接退出程序
    ----------------------------------------------------------------------------"""
    def __init__(self, ip_address="192.168.100.7"):
        self.ip_address = ip_address
        self.rtde_control = None
        self.rtde_receive = None

        if not self._connect_to_robot():                                      # 尝试连接机械臂
            print(f"错误: 无法连接到左臂UR3 (IP: {ip_address})")
            sys.exit(1)                                                       # 连接失败，直接退出程序

        print(f"成功连接到左臂UR3 (IP: {self.ip_address})")


    """----------------------------------------------------------------------------
    连接到UR3机械臂
    返回值: bool: 连接成功返回True,失败返回False
    ----------------------------------------------------------------------------"""
    def _connect_to_robot(self):
        try:
            # 使用 ExternalControl URCap 模式:
            # 第2个参数为频率(Hz), 第3个参数为标志位(这里启用 FLAG_USE_EXT_UR_CAP)
            rtde_frequency = 500.0
            self.rtde_control = RTDEControl(self.ip_address)
            self.rtde_receive = RTDEReceive(self.ip_address)                  # 创建接收接口
            if (self.rtde_control.isConnected() and self.rtde_receive.isConnected()):
                return True
            else:
                print(f"连接到左臂UR3失败 (IP: {self.ip_address})")
                return False
        except Exception as e:
            print(f"连接左臂UR3时发生异常: {e}")
            return False


    """----------------------------------------------------------------------------
    检查机械臂连接状态
    返回值: bool: 如果连接正常返回True
    ----------------------------------------------------------------------------"""
    def is_connected(self):
        if (self.rtde_control and self.rtde_receive and
            self.rtde_control.isConnected() and self.rtde_receive.isConnected()):
            return True
        return False


    """----------------------------------------------------------------------------
    断开机械臂连接
    ----------------------------------------------------------------------------"""
    def disconnect(self):
        try:
            if self.rtde_control:
                self.rtde_control.disconnect()
            if self.rtde_receive:
                self.rtde_receive.disconnect()
            print(f"已断开左臂UR3连接 (IP: {self.ip_address})")
        except Exception as e:
            print(f"断开左臂UR3连接时发生异常: {e}")


    """----------------------------------------------------------------------------
    析构函数,确保连接被正确关闭
    ----------------------------------------------------------------------------"""
    def __del__(self):
        self.disconnect()


    #*********************** 基础 UR3 功能函数 **************************************
    """----------------------------------------------------------------------------
    获取当前关节位置
    返回值: list: 关节位置列表(弧度,rad)
    ----------------------------------------------------------------------------"""
    def get_joint_positions(self):
        if self.is_connected() and self.rtde_receive:
            return self.rtde_receive.getActualQ()
        return None


    """----------------------------------------------------------------------------
    获取当前TCP位置
    返回值: list: [x, y, z, rx, ry, rz] TCP位姿
    ----------------------------------------------------------------------------"""
    def get_tcp_position(self):
        if self.is_connected() and self.rtde_receive:
            return self.rtde_receive.getActualTCPPose()
        return None


    """----------------------------------------------------------------------------
    获取当前TCP六维力/力矩
    返回值: list: [Fx, Fy, Fz, Tx, Ty, Tz] TCP六维力/力矩
    注: 若无力传感器, 此接口返回的为 UR 内部估算/恒为0, 视具体硬件而定
    ----------------------------------------------------------------------------"""
    def get_tcp_force(self):
        if self.is_connected() and self.rtde_receive:
            return self.rtde_receive.getActualTCPForce()
        return None


    """----------------------------------------------------------------------------
    关节空间运动
    参数: joint_positions: 目标关节位置(弧度,rad)
         acceleration: 加速度                    velocity: 速度
    返回值: bool: 运动命令是否成功发送
    ----------------------------------------------------------------------------"""
    def movej(self, joint_positions, acceleration=1.0, velocity=0.5, asynchronous=False):
        if self.is_connected() and self.rtde_control:
            return self.rtde_control.moveJ(joint_positions, velocity, acceleration, asynchronous)
        return False


    """----------------------------------------------------------------------------
    直线运动
    参数: tcp_pose: 目标TCP位姿 [x, y, z, rx, ry, rz]
        acceleration: 加速度                     velocity: 速度
    返回值: bool: 运动命令是否成功发送
    ----------------------------------------------------------------------------"""
    def movel(self, tcp_pose, acceleration=1.0, velocity=0.1, asynchronous=False):
        if self.is_connected() and self.rtde_control:
            return self.rtde_control.moveL(tcp_pose, velocity, acceleration, asynchronous)
        return False


    """----------------------------------------------------------------------------
    等待异步运动结束(基于TCP速度范数判断)
    参数: timeout_s: 最大等待时间(s)
         speed_threshold: 认为停止的速度阈值(m/s)
    ----------------------------------------------------------------------------"""
    def wait_for_asynchronous_motion(self, timeout_s: float = 30.0, speed_threshold: float = 1e-3):
        if not self.is_connected():
            print("警告: 左臂UR3未连接, 无法等待异步运动结束!")
            return False

        start_time = time.time()
        while True:
            speed_vec = self.rtde_receive.getActualTCPSpeed()
            if speed_vec is None:
                print("警告: 无法获取左臂UR3当前TCP速度, 提前结束等待.")
                return False

            lin_speed = np.linalg.norm(speed_vec[:3])
            if lin_speed < speed_threshold:
                return True

            if time.time() - start_time > timeout_s:
                print("警告: 等待左臂UR3异步运动结束超时.")
                return False

            time.sleep(0.01)


    #*********************** 运动学相关函数 ******************************************
    """----------------------------------------------------------------------------
    位姿变换函数(仅针对运动学)
    参数: input_data: 位姿[x, y, z, rx, ry, rz](单位：米和弧度)
          to_from: 变换方向(0, base->world; 1, world->base)
    返回值: 位姿[x, y, z, rx, ry, rz](单位：米和弧度)
    说明:
        - 与右臂相比, 左臂在 world 坐标系下左右对称:
            * 平移:  +0.174/2 -> -0.174/2 (沿 X 轴对称)
            * 旋转:  +60°     -> -60°     (绕 Y 轴对称)
    ----------------------------------------------------------------------------"""
    def trans_to_position(self, input_data, to_from=0):
        return_value = [0.0] * 6

        # 检查输入有效性
        if input_data is None:
            print("错误: 输入数据为None!")
            return return_value
        if len(input_data) != 6:
            print(f"错误: 输入向量必须有6个元素, 当前有{len(input_data)}个元素!")
            return return_value

        # 提取位置和旋转向量
        position = np.array(input_data[:3])
        axis_angle = np.array(input_data[3:])

        # 构建4×4齐次变换矩阵(输入位姿)
        H_input = np.eye(4)

        # 处理旋转部分
        angle = np.linalg.norm(axis_angle)
        if angle > 1e-10:                                                   # 构建旋转矩阵
            rotation = R.from_rotvec(axis_angle).as_matrix()
            H_input[:3, :3] = rotation

        # 填充平移部分
        H_input[:3, 3] = position

        # 构建工作台 world 到 左臂 base 坐标系的变换矩阵
        # 相对于右臂: 平移取反, 旋转角度取反
        translation = np.array([-0.174 / 2, 0, 0])                          # 在X轴方向平移-0.174/2米
        rotation_y = R.from_euler('y', -np.pi / 3).as_matrix()              # 绕Y轴旋转-60度(−π/3)

        # 构建齐次变换矩阵 H_world_to_base_left
        H_world_to_base = np.eye(4)
        H_world_to_base[:3, :3] = rotation_y
        H_world_to_base[:3, 3] = translation

        # 进行对应的齐次变换
        if to_from == 0:                                                    # left_base -> left_world
            H_result = np.dot(H_world_to_base, H_input)
        elif to_from == 1:                                                  # left_world -> left_base
            H_result = np.dot(np.linalg.inv(H_world_to_base), H_input)
        else:
            print(f"错误: 无效的to_from值({to_from}),必须为0或1.返回原始值")
            return input_data

        # 提取结果获得最终向量
        return_value[0] = H_result[0, 3]                                    # 提取平移 X 部分
        return_value[1] = H_result[1, 3]                                    # 提取平移 Y 部分
        return_value[2] = H_result[2, 3]                                    # 提取平移 Z 部分

        # 提取旋转向量(轴角表示)
        rot_matrix = H_result[:3, :3]
        rotation_obj = R.from_matrix(rot_matrix)
        rot_vec = rotation_obj.as_rotvec()

        return_value[3] = rot_vec[0]                                        # 提取 Rx
        return_value[4] = rot_vec[1]                                        # 提取 Ry
        return_value[5] = rot_vec[2]                                        # 提取 Rz

        return return_value


    """----------------------------------------------------------------------------
    位姿转欧拉角打印显示调试函数
    参数: input_pose: 位姿[x, y, z, rx, ry, rz](单位：米和弧度)
         frame: 坐标系名称(如"world"或"base")
    返回值: None,打印位姿[单位：米和度]
    ----------------------------------------------------------------------------"""
    def show_current_pose(self, input_pose, frame=""):
        # 检查输入有效性
        if input_pose is None or len(input_pose) != 6:
            print("错误: 输入位姿必须为长度为6的向量!")
            return

        # 提取位置和旋转向量
        position = np.array(input_pose[:3])
        rot_vec = np.array(input_pose[3:])

        # 将旋转向量转换为ZYX欧拉角
        angle = np.linalg.norm(rot_vec)
        if angle < 1e-6:                                                    # 零旋转，欧拉角为[0, 0, 0]
            euler_zyx_rad = np.array([0.0, 0.0, 0.0])
        else:                                                               # 将旋转向量转换为旋转矩阵,然后提取ZYX欧拉角
            rotation = R.from_rotvec(rot_vec)
            euler_zyx_rad = rotation.as_euler('zyx')

        # 转换为角度制
        euler_zyx_deg = np.degrees(euler_zyx_rad)

        # 确定输出的坐标系标签
        frame_label = f"{frame} pose:"
        if frame.lower() == "world":
            frame_label = "world pose:"
        elif frame.lower() == "base":
            frame_label = "base pose:"
        else:
            print(f"警告: 未知的坐标系 '{frame}'. 使用默认输出")

        # 输出结果,保留3位小数,对齐显示
        print(f"{frame_label:<13} "
              f"P[{position[0]:>6.3f}, {position[1]:>6.3f}, {position[2]:>6.3f}]m, "
              f"R[{euler_zyx_deg[0]:>6.3f}, {euler_zyx_deg[1]:>6.3f}, {euler_zyx_deg[2]:>6.3f}]°")


    """----------------------------------------------------------------------------
    位姿变换函数(针对动力学)
    参数: input_data: 六维力[x, y, z, rx, ry, rz](单位: N, Nm)
         to_from: 变换方向(0, base->world; 1, world->base)
    返回值: 六维力[x, y, z, rx, ry, rz](单位: N, Nm)
    说明:
        - 与右臂相同, 这里对力/力矩做左右对称的坐标变换:
            * 平移:  tx = -0.174/2
            * 旋转:  θ  = -60°
    ----------------------------------------------------------------------------"""
    def trans_to_force(self, input_data, to_from=0):
        # 检查输入有效性
        if input_data is None:
            print("错误: 输入数据为None!")
            return [0.0] * 6
        if len(input_data) != 6:
            print(f"错误: 输入向量必须有6个元素, 当前有{len(input_data)}个元素!")
            return [0.0] * 6

        # 提取力和力矩
        f = np.array(input_data[:3])                                        # 力分量
        τ = np.array(input_data[3:])                                        # 力矩分量

        # 变换参数(左右对称)
        tx = -0.174 / 2                                                     # 平移量
        θ = -np.pi / 3                                                      # 旋转角度

        # 世界到 base 的旋转矩阵
        c, s = np.cos(θ), np.sin(θ)
        R_w2b = np.array([
            [c,  0, s],
            [0,  1, 0],
            [-s, 0, c]])

        # 世界到 base 的平移向量
        p_w2b = np.array([tx, 0, 0])

        if to_from == 0:                                                    # base -> world
            R_b2w = R_w2b.T                                                 # base到world的旋转矩阵
            p_b2w = -np.dot(R_b2w, p_w2b)                                   # base到world的平移向量
            p_cross = np.array([                                            # 构造反对称矩阵
                [0,          -p_b2w[2],  p_b2w[1]],
                [p_b2w[2],    0,        -p_b2w[0]],
                [-p_b2w[1],   p_b2w[0],  0      ]
            ])
            T = np.zeros((6, 6))                                            # 构建6×6变换矩阵
            T[0:3, 0:3] = R_b2w                                             # 左上：力旋转
            T[3:6, 0:3] = p_cross @ R_b2w                                   # 左下：平移引起的耦合项
            T[3:6, 3:6] = R_b2w                                             # 右下：力矩旋转
            result = T @ np.concatenate([f, τ])                             # 应用变换
        elif to_from == 1:                                                  # world -> base
            # world到base的旋转矩阵 R_w2b
            p_cross = np.array([                                            # 构造反对称矩阵
                [0,          -p_w2b[2],  p_w2b[1]],
                [p_w2b[2],    0,        -p_w2b[0]],
                [-p_w2b[1],   p_w2b[0],  0      ]
            ])
            T = np.zeros((6, 6))                                            # 构建6×6变换矩阵
            T[0:3, 0:3] = R_w2b                                             # 左上：力旋转
            T[3:6, 0:3] = p_cross @ R_w2b                                   # 左下：平移引起的耦合项
            T[3:6, 3:6] = R_w2b                                             # 右下：力矩旋转
            result = T @ np.concatenate([f, τ])                             # 应用变换
        else:
            print(f"错误: 无效的to_from值({to_from}), 必须为0或1. 返回原始值")
            return input_data

        return result.tolist()


    """----------------------------------------------------------------------------
    六维力数据打印函数
    参数: wrench: 六维力数据 [Fx, Fy, Fz, Mx, My, Mz]（单位：牛顿[N]和牛顿米[Nm])
         frame: 坐标系标识（\"base\"、\"world\")
    返回值: None, 打印格式化后的六维力数据
    ----------------------------------------------------------------------------"""
    def show_wrench_data(self, wrench, frame="base"):
        # 检查输入有效性
        if wrench is None or len(wrench) != 6:
            print("错误: 输入wrench必须有6个元素 (Fx, Fy, Fz, Mx, My, Mz)")
            return

        # 提取力和力矩分量
        force = wrench[:3]                                                  # Fx, Fy, Fz
        torque = wrench[3:]                                                 # Mx, My, Mz

        # 确定输出的坐标系标签
        frame_label = f"{frame} wrench:"
        if frame.lower() == "world":
            frame_label = "world wrench:"
        elif frame.lower() == "base":
            frame_label = "base wrench:"
        else:
            print(f"警告: 未知的坐标系 '{frame}'. 使用默认输出")

        # 输出结果，保留3位小数，对齐显示
        print(f"{frame_label:<13} "
              f"F[{force[0]:>6.3f}, {force[1]:>6.3f}, {force[2]:>6.3f}]N, "
              f"M[{torque[0]:>6.3f}, {torque[1]:>6.3f}, {torque[2]:>6.3f}]Nm")


















"""================================================================================
* 3.测试代码
*    注意:
*      - 运行本文件将实际连接左臂 UR3 和 2FG7 夹爪, 请确保现场环境安全!
================================================================================"""
if __name__ == "__main__":
    #===================== 1) 连接左臂 UR3 =====================
    print("========== [left_ur3_control_class] 测试程序启动 ==========")


    # 根据实际 IP 修改
    robot = left_ur3_class("192.168.100.7")





    #===================== 2) 测试几何变换函数 ===================
    print("\n===================== 测试位姿变换函数 ===================")
    test_pose = [0.100, 0.200, 0.300, 0.000, 0.000, 0.000]
    pose_world = robot.trans_to_position(test_pose, 0)                  # 0: base->world
    print(f"raw pose:    {test_pose}")
    print(f"base->world: {pose_world}")

    robot.show_current_pose(test_pose, "base")
    robot.show_current_pose(pose_world, "world")

    print("\n===================== 测试力变换函数 ===================")
    test_wrench = [5.0, -2.5, 2.0, 0.6, -0.5, 1.0]
    world_wrench = robot.trans_to_force(test_wrench, 0)                 # 0: base->world
    print(f"force data : {test_wrench}")
    print(f"base->world: {world_wrench}")




    print("\n========== [left_ur3_control_class] 测试程序结束 ==========")


