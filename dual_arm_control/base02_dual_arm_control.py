#!/usr/bin/env python3
"""
文件名称: base01_dual_arm_control.py
功能说明: 基于RTDE Python接口的双臂机器人基础控制程序
理论描述: 建立双臂base_link坐标系与底座(world_link)之间的运动学关系与接口
"""





"""================================================================================
* 1.库/支持包引用
==================================================================================="""
# ----------------------- python默认接口库 ------------------------------------------
import time
import signal
import sys
import math
import csv
# ----------------------- 从自定义模块导入右臂控制类 -----------------------------------
from right_ur3e_control_class import right_ur3e_class
from left_ur3_control_class import left_ur3_class
# ----------------------- 矩阵运算接口库 ---------------------------------------------
import numpy as np
from scipy.spatial.transform import Rotation as R





"""================================================================================
* 2.全局变量定义
==================================================================================="""
M_PI = math.pi
rightur3e_world_pose_complete = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # 记录right_ur3e当前位姿(世界坐标系)




"""================================================================================
* 3.功能函数
==================================================================================="""
# ------------------- 标志函数 --------------------------------------------------- 
# 信号处理函数,用于优雅退出
def signal_handler(sig, frame):
    global dual_arm
    print("接收到中断信号,正在关闭...")
    if dual_arm:
        dual_arm.disconnect()
    sys.exit(0)


# 等待用户按键后继续（按 Enter 键）
def wait_key_continue(prompt=">>> 请按 Enter 键继续..."):
    """程序在此暂停，直到用户在终端按下 Enter 后继续执行。"""
    input(prompt)






# ------------------- 双臂业务功能类 --------------------------------------------------- 
class dual_arm_function_class:
    """----------------------------------------------------------------------------
    参数: ip_address: 机械臂的IP地址
    注意: 如果连接失败,构造函数会直接退出程序
    ----------------------------------------------------------------------------"""
    def __init__(self, ip_right="192.168.100.9", ip_left="192.168.100.7"):
        self.right_ur3e = None
        self.left_ur3 = None 
        self.dual_arm_ready = False

        self.data_log_file = None
        self.data_log_writer = None
        self.data_log_start_time = None
        try:
            self.right_ur3e = right_ur3e_class(ip_right)
            self.left_ur3 = left_ur3_class(ip_left)            
        except SystemExit:
            print("程序因连接失败而退出")
            self.disconnect()
            raise
    
    """----------------------------------------------------------------------------
    功能: 初始化双臂数据记录CSV文件
    说明: 只记录世界坐标系下的TCP笛卡尔位姿和六维力
    ----------------------------------------------------------------------------"""
    def init_data_logger(self):
        log_name = time.strftime("dual_arm_pose_force_log_%Y%m%d_%H%M%S.csv")

        self.data_log_file = open(log_name, "w", newline="", encoding="utf-8")
        self.data_log_writer = csv.writer(self.data_log_file)
        self.data_log_start_time = time.perf_counter()
        header = [
            "time_s", "phase",

            "right_world_x", "right_world_y", "right_world_z",
            "right_world_rx", "right_world_ry", "right_world_rz",

            "right_world_fx", "right_world_fy", "right_world_fz",
            "right_world_tx", "right_world_ty", "right_world_tz",

            "left_world_x", "left_world_y", "left_world_z",
            "left_world_rx", "left_world_ry", "left_world_rz",

            "left_world_fx", "left_world_fy", "left_world_fz",
            "left_world_tx", "left_world_ty", "left_world_tz",
        ]

        self.data_log_writer.writerow(header)
        self.data_log_file.flush()

        print(f"===>>>双臂位姿/力数据记录文件已创建: {log_name}")


    """----------------------------------------------------------------------------
    功能: 记录一次双臂世界坐标系下TCP笛卡尔位姿和六维力
    ----------------------------------------------------------------------------"""
    def record_dual_arm_pose_force_once(self, phase=""):
        if self.data_log_writer is None:
            self.init_data_logger()

        # ---------------- right_ur3e ----------------
        right_base_pose = self.right_ur3e.get_tcp_position()
        right_world_pose = self.right_ur3e.trans_to_position(right_base_pose, 0)

        right_base_wrench = self.right_ur3e.get_tcp_force()
        right_world_wrench = self.right_ur3e.trans_to_force(right_base_wrench, 0)

        # ---------------- left_ur3 ----------------
        left_base_pose = self.left_ur3.get_tcp_position()
        left_world_pose = self.left_ur3.trans_to_position(left_base_pose, 0)

        left_base_wrench = self.left_ur3.get_tcp_force()
        left_world_wrench = self.left_ur3.trans_to_force(left_base_wrench, 0)

        current_time = time.perf_counter() - self.data_log_start_time

        row = [
            f"{current_time:.4f}", phase,

            *[f"{x:.4f}" for x in right_world_pose],
            *[f"{x:.4f}" for x in right_world_wrench],

            *[f"{x:.4f}" for x in left_world_pose],
            *[f"{x:.4f}" for x in left_world_wrench],
        ]

        self.data_log_writer.writerow(row)
        self.data_log_file.flush()


    """----------------------------------------------------------------------------
    功能: 断开连接
    ----------------------------------------------------------------------------"""
    def disconnect(self):
        if self.data_log_file:
            self.data_log_file.close()
            self.data_log_file = None
            self.data_log_writer = None
        if self.right_ur3e:
            self.right_ur3e.disconnect()
        if self.left_ur3:
            self.left_ur3.disconnect()
    
    """----------------------------------------------------------------------------
    功能: 双臂开机初始化
    ----------------------------------------------------------------------------"""
    def dual_world_init(self):
        # [1] 获取双臂当前位姿并打印
        ## a.right_ur3e机械臂
        rightur3e_tcp_base_pose_init = self.right_ur3e.get_tcp_position()
        rightur3e_tcp_world_pose_init = self.right_ur3e.trans_to_position(rightur3e_tcp_base_pose_init, 0)  # 0: base->world
        self.right_ur3e.show_current_pose(rightur3e_tcp_base_pose_init, "base")
        self.right_ur3e.show_current_pose(rightur3e_tcp_world_pose_init, "world")

        rightur3e_tcp_base_wrench_init = self.right_ur3e.get_tcp_force()
        rightur3e_tcp_world_wrench_init = self.right_ur3e.trans_to_force(rightur3e_tcp_base_wrench_init, 0) # 0: base->world
        self.right_ur3e.show_wrench_data(rightur3e_tcp_base_wrench_init, "base")
        self.right_ur3e.show_wrench_data(rightur3e_tcp_world_wrench_init, "world")
        print("\n")
        
        ## b.left_ur3机械臂
        leftur3_tcp_base_pose_init = self.left_ur3.get_tcp_position()
        leftur3_tcp_world_pose_init = self.left_ur3.trans_to_position(leftur3_tcp_base_pose_init, 0)  # 0: base->world
        self.left_ur3.show_current_pose(leftur3_tcp_base_pose_init, "base")
        self.left_ur3.show_current_pose(leftur3_tcp_world_pose_init, "world")

        leftur3_tcp_base_wrench_init = self.left_ur3.get_tcp_force()
        leftur3_tcp_world_wrench_init = self.left_ur3.trans_to_force(leftur3_tcp_base_wrench_init, 0) # 0: base->world
        self.left_ur3.show_wrench_data(leftur3_tcp_base_wrench_init, "base")
        self.left_ur3.show_wrench_data(leftur3_tcp_world_wrench_init, "world")
        print("\n")


        # [2] 双臂运行至预抓取位姿
        ## a.right_ur3e机械臂
        rightur3e_tcp_world_init = [0.10, -0.40, 0.10, 0.00, -math.radians(89.999), 0.0]
        rightur3e_tcp_base_init = self.right_ur3e.trans_to_position(rightur3e_tcp_world_init, 1)        # 1: world->base
        self.right_ur3e.movel(rightur3e_tcp_base_init, acceleration=0.25, velocity=0.1, asynchronous = True)
        
        ## b.left_ur3机械臂
        leftur3_tcp_world_init = [-0.10, -0.40, 0.10, 0.00, math.radians(89.999), 0.0]
        leftur3_tcp_base_init = self.left_ur3.trans_to_position(leftur3_tcp_world_init, 1)        # 1: world->base
        self.left_ur3.movel(leftur3_tcp_base_init, acceleration=0.25, velocity=0.1, asynchronous = True)

        # [3] 等待双臂运动结束
        self.right_ur3e.wait_for_asynchronous_motion()
        self.left_ur3.wait_for_asynchronous_motion()

        # [4] 夹爪初始化
        ## a.right_ur3e机械臂
        state_flag = self.right_ur3e.gripper_init()                         # right_ur3e夹爪初始化
        if not state_flag:                                                  # right_ur3e夹爪初始化失败
            print("===>>>right_ur3e夹爪初始化失败,终止程序执行! err code: {state_flag}")
            return False    
        print("===>>>right_ur3e夹爪已就绪...")
        
        ## b.left_ur3机械臂
        # None, 左臂夹爪初始化
        time.sleep(1.0)

        # [5] 双臂运行至开机初始状态
        self.dual_arm_ready = True
        print("===>>>双臂已就绪，可以开始具体任务操作...\n")
        return True

    
    """----------------------------------------------------------------------------
    功能: 双臂各自抓取航空插头/座任务(task_01)
    ----------------------------------------------------------------------------"""
    def PickUp_AirFreight_Task01(self):
        if(self.dual_arm_ready != True):
            print("\n===>>>task_01失败...")
            return False
        
        # [1] 运行至预抓取位姿
        ## a.right_ur3e机械臂
        rightur3e_tcp_world_init1 = [0.10, -0.40, 0.10, 0.00, -math.radians(89.999), 0.0]
        rightur3e_tcp_base_init1 = self.right_ur3e.trans_to_position(rightur3e_tcp_world_init1, 1)    # 1: world->base
        self.right_ur3e.movel(rightur3e_tcp_base_init1, acceleration=1.0, velocity=0.1, asynchronous = True)
        
        ## b.left_ur3机械臂
        leftur3_tcp_world_init1 = [-0.10, -0.40, 0.10, 0.00, math.radians(89.999), 0.0]
        leftur3_tcp_base_init1 = self.left_ur3.trans_to_position(leftur3_tcp_world_init1, 1)        # 1: world->base
        self.left_ur3.movel(leftur3_tcp_base_init1, acceleration=1.0, velocity=0.1, asynchronous = True)

        ## c.等待双臂运动结束
        self.right_ur3e.wait_for_asynchronous_motion()
        self.left_ur3.wait_for_asynchronous_motion()


        # [2] right_ur3e运行至航空插头正上方
        ## a.right_ur3e机械臂
        rightur3e_tcp_world_target = [0.15, -0.342, -0.17, 0.0, -math.radians(180), 0.0]
        rightur3e_tcp_base_target = self.right_ur3e.trans_to_position(rightur3e_tcp_world_target, 1)    # 1: world->base
        self.right_ur3e.movel(rightur3e_tcp_base_target, acceleration=1.0, velocity=0.1,  asynchronous = True)
        
        ## b.left_ur3机械臂
        leftur3_tcp_world_target = [-0.15, -0.342, -0.17, 0.0, math.radians(180), 0.0]
        leftur3_tcp_base_target = self.left_ur3.trans_to_position(leftur3_tcp_world_target, 1)        # 1: world->base
        self.left_ur3.movel(leftur3_tcp_base_target, acceleration=1.0, velocity=0.1, asynchronous = True)

        ## c.等待双臂运动结束
        self.right_ur3e.wait_for_asynchronous_motion()
        self.left_ur3.wait_for_asynchronous_motion()


        # [3] 运行至航空插头抓取位置
        ## a.right_ur3e机械臂
        rightur3e_tcp_world_target[2] -= 0.032                                           # World_Z方向下移1cm
        rightur3e_tcp_base_target = self.right_ur3e.trans_to_position(rightur3e_tcp_world_target, 1)    # 1: world->base
        self.right_ur3e.movel(rightur3e_tcp_base_target, acceleration=0.2, velocity=0.05, asynchronous = True)
        
        ## b.left_ur3机械臂
        leftur3_tcp_world_target[2] -= 0.020                                           # World_Z方向下移1cm
        leftur3_tcp_base_target = self.left_ur3.trans_to_position(leftur3_tcp_world_target, 1)        # 1: world->base
        self.left_ur3.movel(leftur3_tcp_base_target, acceleration=0.2, velocity=0.05, asynchronous = True)

        ## c.等待双臂运动结束
        self.right_ur3e.wait_for_asynchronous_motion()
        self.left_ur3.wait_for_asynchronous_motion()


        # [4] 夹爪抓取航空插头
        ## a.right_ur3e机械臂   
        self.right_ur3e.gripper.grasp_gripper(260, wait=True)
        ## b.left_ur3机械臂
        wait_key_continue(">>> 请按 Enter 键继续执行（左臂夹爪抓取等后续步骤）...")
        # None, 左臂夹爪抓取
        time.sleep(1.0)
        

        # [5] 返回至航空插头正上方
        ## a.right_ur3e机械臂
        rightur3e_tcp_world_target[2] += 0.04                                           # World_Z方向上移1cm
        rightur3e_tcp_base_target = self.right_ur3e.trans_to_position(rightur3e_tcp_world_target, 1)    # 1: world->base
        self.right_ur3e.movel(rightur3e_tcp_base_target, acceleration=0.2, velocity=0.05, asynchronous = True)
        
        ## b.left_ur3机械臂
        leftur3_tcp_world_target[2] += 0.04                                           # World_Z方向上移1cm
        leftur3_tcp_base_target = self.left_ur3.trans_to_position(leftur3_tcp_world_target, 1)        # 1: world->base
        self.left_ur3.movel(leftur3_tcp_base_target, acceleration=0.2, velocity=0.05, asynchronous = True)

        ## c.等待双臂运动结束
        self.right_ur3e.wait_for_asynchronous_motion()
        self.left_ur3.wait_for_asynchronous_motion()


        # [6] 返回至预抓取位姿    
        ## a.right_ur3e机械臂
        rightur3e_tcp_world_init2 = [0.10, -0.40, 0.10, 0.00, -math.radians(89.999), 0.0]
        rightur3e_tcp_base_init2 = self.right_ur3e.trans_to_position(rightur3e_tcp_world_init2, 1)    # 1: world->base
        self.right_ur3e.movel(rightur3e_tcp_base_init2, acceleration=1.0, velocity=0.1, asynchronous = True)
        
        ## b.left_ur3机械臂
        leftur3_tcp_world_init2 = [-0.10, -0.40, 0.10, 0.00, math.radians(89.999), 0.0]
        leftur3_tcp_base_init2 = self.left_ur3.trans_to_position(leftur3_tcp_world_init2, 1)        # 1: world->base
        self.left_ur3.movel(leftur3_tcp_base_init2, acceleration=1.0, velocity=0.1, asynchronous = True)

        ## c.等待双臂运动结束
        self.right_ur3e.wait_for_asynchronous_motion()
        self.left_ur3.wait_for_asynchronous_motion()

        return True

    
    """----------------------------------------------------------------------------
    功能: 双臂交互实现装配插头任务(task_02)
    ----------------------------------------------------------------------------"""
    def Interaction_Assembly_Task02(self):
        if(self.dual_arm_ready != True):
            print("\n===>>>task_02失败...")
            return False
        
        # [1] 相向各自靠近2cm
        ## a.right_ur3e机械臂
        rightur3e_base_pose_inter = self.right_ur3e.get_tcp_position()
        rightur3e_world_pose_inter = self.right_ur3e.trans_to_position(rightur3e_base_pose_inter, 0)    # 0: base->world
        rightur3e_world_pose_inter[0] -= 0.05                                                           # 向内运行2cm
        rightur3e_base_pose_inter = self.right_ur3e.trans_to_position(rightur3e_world_pose_inter, 1)    # 1: world->base
        self.right_ur3e.movel(rightur3e_base_pose_inter, acceleration=1.0, velocity=0.06, asynchronous = True)
        ## b.left_ur3机械臂
        leftur3_base_pose_inter = self.left_ur3.get_tcp_position()
        leftur3_world_pose_inter = self.left_ur3.trans_to_position(leftur3_base_pose_inter, 0)          # 0: base->world
        leftur3_world_pose_inter[0] += 0.05   
        leftur3_base_pose_inter = self.left_ur3.trans_to_position(leftur3_world_pose_inter, 1)          # 1: world->base
        self.left_ur3.movel(leftur3_base_pose_inter, acceleration=1.0, velocity=0.06, asynchronous = True)

        ## c.等待双臂运动结束
        self.right_ur3e.wait_for_asynchronous_motion()
        self.left_ur3.wait_for_asynchronous_motion()


        # [2] right_ur3e恒力靠近公头（阻抗控制恒力靠近金属面）
        ## a.力控设置
        self.right_ur3e.rtde_control.zeroFtSensor()
        constant_frame0 = [0, 0, 0, 0, -math.radians(60.0), 0]           # 定义力控参考坐标系
        constant_vector0 = [1, 0, 0, 0, 0, 0]                            # 力控自由度 0禁止 1使能
        constant_wrench0 = [-3.5, 0, 0, 0, 0, 0]                         # 期望力/力矩 [Fx,Fy,Fz,Tx,Ty,Tz]
        constant_limits0 = [1.0, 0.5, 0.5, 0.05, 0.05, 0.05]             # 各方向速度限制
        self.right_ur3e.rtde_control.forceModeSetDamping(0.020) 
        ## b. Z轴力接近（恒力靠近）                                       
        last_log_time0 = time.perf_counter()

        # 记录恒力靠近阶段开始
        self.record_dual_arm_pose_force_once("constant_approach_start")

        while True:
            loop_start0 = time.perf_counter()
            self.right_ur3e.rtde_control.forceMode(constant_frame0, constant_vector0, constant_wrench0, 2, constant_limits0)
            
            rightur3e_base_force_cur0 = self.right_ur3e.get_tcp_force()
            rightur3e_world_force_cur0 = self.right_ur3e.trans_to_force(rightur3e_base_force_cur0, 0)

            if time.perf_counter() - last_log_time0 >= 0.02:
                self.record_dual_arm_pose_force_once("constant_approach")
                last_log_time0 = time.perf_counter()

            if abs(rightur3e_world_force_cur0[0]) >= 2.0:
                break
                
            loop_elapsed0 = time.perf_counter() - loop_start0
            if loop_elapsed0 < 0.002:                                    # 500Hz 控制周期
                time.sleep(0.002 - loop_elapsed0)
        # 记录恒力靠近阶段结束
        self.record_dual_arm_pose_force_once("constant_approach_end")
        ## c.退出Z轴力接近过程
        constant_wrench0 = [0, 0, 0, 0, 0, 0]
        self.right_ur3e.rtde_control.forceMode(constant_frame0, constant_vector0, constant_wrench0, 2, constant_limits0)
        self.right_ur3e.rtde_control.forceModeStop()
        time.sleep(1.0)
        print("\n===>>>航空插头公头恒力靠近航空插头母头平面过程结束...")


        # [3] right_ur3e螺旋对准公头（纯力控螺旋寻孔）
        ## a.生成阿基米德螺旋线路径点 (r=a+b*theta, a=0, b=0.1)
        num_points = int(10.0 / 0.002 + 1)
        step = 7.0 / (num_points - 1)
        j_a, j_b = 0.0, 0.10
        Fx, Fy = [], []
        for i in range(num_points):
            r = i * step
            theta = r / j_b
            Fx.append((j_a + j_b * theta) * math.cos(theta))
            Fy.append((j_a + j_b * theta) * math.sin(theta))
        
        ## b.力控参数设置 (X/Y/Z 平移方向使能)
        self.right_ur3e.rtde_control.zeroFtSensor()
        spiral_frame1 = [0, 0, 0, 0, -math.radians(60.0), 0]
        spiral_fvector1 = [1, 1, 1, 1, 1, 1]
        spiral_wrench1 = [-3.0, 0, 0, -0.5, 0, 0]
        spiral_limits1 = [1.0, 1.0, 1.0, 0.02, 0.01, 0.01]
        self.right_ur3e.rtde_control.forceModeSetDamping(0.008)
        
        ## c.主控制循环
        spiral_aligned = False
        rightur3e_base_pose_spiral1 = self.right_ur3e.get_tcp_position()
        rightur3e_world_pose_spiral1 = self.right_ur3e.trans_to_position(rightur3e_base_pose_spiral1, 0)

        last_log_time1 = time.perf_counter()

        # 记录螺旋寻孔阶段开始
        self.record_dual_arm_pose_force_once("spiral_search_start")

        while (spiral_aligned == False):
            loop_start1 = time.perf_counter()

            i = i + 1
            if (i >= num_points):
                i = 1000

            spiral_wrench1[0] = -3.0
            spiral_wrench1[1] = 0.5 * Fx[i]
            spiral_wrench1[2] = 0.5 * Fy[i]
            self.right_ur3e.rtde_control.forceMode(spiral_frame1, spiral_fvector1, spiral_wrench1, 2, spiral_limits1)

            rightur3e_base_pose_cur1 = self.right_ur3e.get_tcp_position()
            rightur3e_world_pose_cur1 = self.right_ur3e.trans_to_position(rightur3e_base_pose_cur1, 0)    # 0: base->world
            spiral_pose_x = rightur3e_world_pose_cur1[0] - rightur3e_world_pose_spiral1[0]
            spiral_pose_limit =  (abs(spiral_pose_x) >= 0.005)

            rightur3e_base_force_cur1 = self.right_ur3e.get_tcp_force()
            rightur3e_world_force_cur1 = self.right_ur3e.trans_to_force(rightur3e_base_force_cur1, 0)
            spiral_rx_limit = (abs(rightur3e_world_force_cur1[1]) >= 0.35)
            spiral_force_limit = (abs(rightur3e_world_force_cur1[1]) >= 1.2) or (abs(rightur3e_world_force_cur1[2]) >= 1.2)

            if time.perf_counter() - last_log_time1 >= 0.02:
                self.record_dual_arm_pose_force_once("spiral_search")
                last_log_time1 = time.perf_counter()

            if spiral_pose_limit and spiral_force_limit and spiral_rx_limit:
                self.record_dual_arm_pose_force_once("spiral_search_end")
                spiral_aligned = True
                break

            loop_elapsed1 = time.perf_counter() - loop_start1
            if loop_elapsed1 < 0.002:
                time.sleep(0.002 - loop_elapsed1)
        
        ## d.退出力控螺旋寻孔过程
        spiral_wrench1 = [0, 0, 0, 0, 0, 0]
        self.right_ur3e.rtde_control.forceMode(spiral_frame1, spiral_fvector1, spiral_wrench1, 2, spiral_limits1)
        self.right_ur3e.rtde_control.forceModeStop()
        time.sleep(1.0)
        print("===>>>right_ur3e力控螺旋寻孔成功...")


        # [4] right_ur3e零力状态 && left_ur3进给
        # ----------------------------------------------------------------------------
        ## a.left_ur3机械臂进给
        leftur3_base_pose_feed = self.left_ur3.get_tcp_position()
        leftur3_world_pose_feed = self.left_ur3.trans_to_position(leftur3_base_pose_feed, 0)          # 0: base->world
        leftur3_world_pose_feed[0] += 0.005   
        leftur3_base_pose_feed = self.left_ur3.trans_to_position(leftur3_world_pose_feed, 1)          # 1: world->base
        self.left_ur3.movel(leftur3_base_pose_feed, acceleration=1.0, velocity=0.02, asynchronous = True)
        # ----------------------------------------------------------------------------
 
        # ----------------------------------------------------------------------------
        ## b.right_ur3e力控设置
        self.right_ur3e.rtde_control.zeroFtSensor()
        constant_frame2 = [0, 0, 0, 0, -math.radians(60.0), 0]           # 定义力控参考坐标系
        constant_vector2 = [0, 0, 0, 0, 1, 1]                            # 力控自由度 0禁止 1使能
        constant_wrench2 = [0, 0, 0, 0, 0, 0]                             # 期望力/力矩 [Fx,Fy,Fz,Tx,Ty,Tz]
        constant_limits2 = [1.0, 1.0, 1.0, 0.02, 0.02, 0.02]             # 各方向速度限制
        self.right_ur3e.rtde_control.forceModeSetDamping(0.020)
        
        ## c.保持零力状态
        last_log_time2 = time.perf_counter()

        # 进入零力保持阶段时，先记录一次，避免阶段太短没有数据
        self.record_dual_arm_pose_force_once("zero_force_feed_start")

        while True:
            loop_start2 = time.perf_counter()
            self.right_ur3e.rtde_control.forceMode(constant_frame2, constant_vector2, constant_wrench2, 2, constant_limits2)
            
            rightur3e_base_force_cur2 = self.right_ur3e.get_tcp_force()
            rightur3e_world_force_cur2 = self.right_ur3e.trans_to_force(rightur3e_base_force_cur2, 0)
            
            if time.perf_counter() - last_log_time2 >= 0.02:
                self.record_dual_arm_pose_force_once("zero_force_feed")
                last_log_time2 = time.perf_counter()

            if (abs(rightur3e_world_force_cur2[1]) >= 1.0):
                self.record_dual_arm_pose_force_once("zero_force_feed_end")
                print("Y轴力:")
                print(rightur3e_world_force_cur2[1])            
                break

            loop_elapsed2 = time.perf_counter() - loop_start2
            if loop_elapsed2 < 0.002:
                time.sleep(0.002 - loop_elapsed2)

        ## d.退出零力状态保持
        constant_wrench2 = [0, 0, 0, 0, 0, 0]
        self.right_ur3e.rtde_control.forceMode(constant_frame2, constant_vector2, constant_wrench2, 2, constant_limits2)
        self.right_ur3e.rtde_control.forceModeStop()
        time.sleep(1.0)
        print("\n===>>>right_ur3e零力状态保持过程结束...\n")

        ## b.等待left_ur3机械臂运动结束
        self.left_ur3.wait_for_asynchronous_motion()


        # [5] right_ur3e张开夹爪退回至预抓取位姿
        ## a.张开夹爪
        self.right_ur3e.gripper.grasp_gripper(500, wait=True)
        time.sleep(0.5)

        ## b.退回至预抓取位姿
        rightur3e_base_pose_end = self.right_ur3e.get_tcp_position()
        rightur3e_world_pose_end = self.right_ur3e.trans_to_position(rightur3e_base_pose_end, 0)    # 0: base->world
        rightur3e_world_pose_end[0] += 0.08
        rightur3e_base_pose_end = self.right_ur3e.trans_to_position(rightur3e_world_pose_end, 1)    # 1: world->base
        self.right_ur3e.movel(rightur3e_base_pose_end, acceleration=1.0, velocity=0.1)

        return True


    """----------------------------------------------------------------------------
    功能: 双臂各自将接插件公/母头放回放置的位置任务(task_03)
    ----------------------------------------------------------------------------"""
    def Return_Plug_To_Place_Task03(self):
        if(self.dual_arm_ready != True):
            print("\n===>>>task_03失败...")
            return False

        # [1] 双臂分别返回对接初始位置
        ## a.right_ur3e机械臂
        rightur3e_tcp_world_ready = [0.10, -0.40, 0.10, 0.00, -math.radians(89.999), 0.0]
        rightur3e_tcp_base_ready = self.right_ur3e.trans_to_position(rightur3e_tcp_world_ready, 1)    # 1: world->base
        self.right_ur3e.movel(rightur3e_tcp_base_ready, acceleration=1.0, velocity=0.1, asynchronous = True)
        
        ## b.left_ur3机械臂
        leftur3_tcp_world_ready = [-0.10, -0.40, 0.10, 0.00, math.radians(89.999), 0.0]
        leftur3_tcp_base_ready = self.left_ur3.trans_to_position(leftur3_tcp_world_ready, 1)        # 1: world->base
        self.left_ur3.movel(leftur3_tcp_base_ready, acceleration=1.0, velocity=0.1, asynchronous = True)

        ## c.等待双臂运动结束
        self.right_ur3e.wait_for_asynchronous_motion()
        self.left_ur3.wait_for_asynchronous_motion()

        # [2] left_ur3机械臂放置正上方
        ## a.left_ur3机械臂
        leftur3_tcp_world_target = [-0.10, -0.38, -0.08, 0.0, math.radians(180), 0.0]
        leftur3_tcp_base_target = self.left_ur3.trans_to_position(leftur3_tcp_world_target, 1)        # 1: world->base
        self.left_ur3.movel(leftur3_tcp_base_target, acceleration=1.0, velocity=0.1, asynchronous = True)

        ## b.等待双臂运动结束
        self.left_ur3.wait_for_asynchronous_motion()

        # # [4] 夹爪放置航空插头
        wait_key_continue(">>>请按 Enter 键执行放置航空接插件...")

        # [5] 返回至预抓取位姿
        ## a.left_ur3机械臂
        leftur3_tcp_world_init2 = [-0.10, -0.40, 0.10, 0.00, math.radians(89.999), 0.0]
        leftur3_tcp_base_init2 = self.left_ur3.trans_to_position(leftur3_tcp_world_init2, 1)        # 1: world->base
        self.left_ur3.movel(leftur3_tcp_base_init2, acceleration=1.0, velocity=0.1, asynchronous = True)

        ## b.等待双臂运动结束
        self.left_ur3.wait_for_asynchronous_motion()

        return True






"""================================================================================
* 4.主函数
==================================================================================="""
# ------------------- 主函数 ------------------------------------------------------- 
def main():
    global dual_arm
    
    # (1)注册信号处理,用于优雅退出
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)                               # 添加SIGTERM处理

    # (2) 创建双臂实例(left_ur3 & right_UR3e)
    dual_arm = dual_arm_function_class("192.168.100.9", "192.168.100.7")

    # (3)运行主控制程序
    try:
        dual_arm.dual_world_init()                                              # 开机初始状态设置

        dual_arm.PickUp_AirFreight_Task01()                                     # 执行任务1

        dual_arm.Interaction_Assembly_Task02()                                  # 执行任务2

        dual_arm.Return_Plug_To_Place_Task03()                                  # 执行任务3

    except KeyboardInterrupt:
        print("程序被用户中断")
    except Exception as e:
        print(f"程序运行时发生异常: {e}")
    finally:                                                                    # 确保连接被正确关闭
        if dual_arm:
            dual_arm.disconnect()
        print("dual_arm程序已安全退出.")
    
    return 0



# ------------------- 入口函数 ----------------------------------------------------- 
if __name__ == "__main__":
    exit(main())













