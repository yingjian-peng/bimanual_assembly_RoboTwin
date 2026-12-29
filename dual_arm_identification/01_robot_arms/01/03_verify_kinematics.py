"""
文件名称: 03_verify_kinematics.py
功能说明: 用第二轮静止数据离线复现裸臂姿态，比较控制器与 MuJoCo 的法兰位姿
"""

"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np

folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(folder.parents[1] / "dual_arm_model" / "mujoco_preview"))
from preview import build, launch_preview
from platform_preview import assemble



"""================================================================================
* 2.显示裸臂法兰坐标系
==================================================================================="""
def bare_scene(scene, files):
    assemble(scene, files)
    scene.set("model", "03 | UR3 + UR3e | Bare flanges")
    for arm in ("ur3", "ur3e"):
        flange = scene.find(f".//body[@name='{arm}_robottool0']")
        ET.SubElement(flange, "site", name=arm+"_tool0", size="0.001")



"""================================================================================
* 3.比较同一采样帧的关节角和 TCP 位姿
* model: MuJoCo 模型对象
* data: MuJoCo 数据对象
* arm: 机械臂名称 ("ur3" 或 "ur3e")
* path: CSV 文件路径
==================================================================================="""
def verify(model, data, arm, path):
    # 读取 CSV 文件并选取中间帧作为验证样本
    samples = np.genfromtxt(path, delimiter=",", names=True)    # 读取 CSV 文件，返回结构化数组
    row = samples[len(samples) // 2]                            # 静止记录的中间帧

    # 将 CSV 文件中的关节角度赋值给仿真模型
    joints = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    for i, joint in enumerate(joints, 1):
        data.joint(arm + "_robot" + joint + "_joint").qpos[0] = row[f"q_rad_J{i}"]
    mj.mj_forward(model, data)

    # 获取仿真末端位姿
    base = data.body(arm + "_robotbase_link_inertia")
    tool = data.body(arm + "_robottool0")
    world_to_base = base.xmat.reshape(3, 3).T
    position = world_to_base @ (tool.xpos - base.xpos)
    rotation = world_to_base @ tool.xmat.reshape(3, 3)

    # 获取测量的末端位姿和旋转向量
    measured = np.array([row["x_m"], row["y_m"], row["z_m"]])
    rotvec = np.array([row["rx_rad"], row["ry_rad"], row["rz_rad"]])
    
    # 计算姿态误差
    simulated = np.empty(4)
    actual = np.array([1., 0., 0., 0.])
    error = np.empty(3)
    mj.mju_mat2Quat(simulated, rotation.flatten())
    mj.mju_quatIntegrate(actual, rotvec, 1.0)
    mj.mju_subQuat(error, simulated, actual)

    # 打印验证结果
    print(f"{arm} 控制器时间 (s) {row['controller_s']:.6f}")
    with np.printoptions(formatter={"float_kind": "{:.6f}".format}):
        print("控制器位置 (mm)", measured * 1000)
        print("仿真位置 (mm)", position * 1000)
    print(f"位置误差 (mm) {np.linalg.norm(position - measured) * 1000:.6f}")
    print(f"姿态误差 (°) {np.degrees(np.linalg.norm(error)):.6f}")



"""================================================================================
* 4.主函数
==================================================================================="""
def main():
    model, data = build("dual", bare=True, zero=True, decorate=bare_scene)
    if model.nq != 12:
        raise ValueError("裸臂模型应只有 12 个关节")
    
    records = Path(__file__).resolve().parent / "data" / "02_static"
    verify(model, data, "ur3", records / "ur3_static_20261227_185409.csv")
    verify(model, data, "ur3e", records / "ur3e_static_20261227_185409.csv")
    
    if "--check" not in sys.argv:
        launch_preview(model, data)



"""================================================================================
* 5.程序入口
==================================================================================="""
if __name__ == "__main__":
    main()

