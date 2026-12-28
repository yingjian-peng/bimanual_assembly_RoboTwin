"""
文件名称: 05_plan_dynamics.py
功能说明: 离线检查裸臂已有姿态，计算理论重力补偿力矩，不连接控制器
"""

"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import csv
import sys
from pathlib import Path
import mujoco as mj
import numpy as np

folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(folder.parents[1] / "dual_arm_model" / "mujoco_preview"))
from preview import build


"""================================================================================
* 2.分别计算各姿态的重力补偿力矩
==================================================================================="""
def analyze(model, data, arm, writer):
    names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    ids = [model.joint(arm + "_robot" + name + "_joint").id for name in names]
    records = folder / "data"
    torques = []
    print(arm, "重力补偿力矩 J1–J6 (N·m)")

    for number in ("01", "02", "03", "04", "05"):
        if number == "01":
            path = folder / "01" / "02_static" / f"{arm}_static_20261227_185409.csv"
        else:
            path = records / "04_poses" / f"{arm}_{number}.csv"
        rows = np.loadtxt(path, delimiter=",", skiprows=1)
        q = rows[:, 2:8].mean(axis=0)
        if not np.isfinite(rows).all() or np.abs(rows[:, 8:14]).max() > 0.005:
            raise ValueError(f"{path.name} 存在无效数据或关节未停稳")

        limits = model.jnt_range[ids]
        outside = (q < limits[:, 0]) | (q > limits[:, 1])
        in_range = not np.any(outside & model.jnt_limited[ids].astype(bool))

        mj.mj_resetData(model, data)
        data.qpos[model.jnt_qposadr[ids]] = q
        mj.mj_forward(model, data)
        # 速度为零时，偏置项只包含重力补偿力矩。
        gravity = data.qfrc_bias[model.jnt_dofadr[ids]]
        torques.append(gravity)
        print(number, gravity.round(4), "限位内" if in_range else "超出模型限位")

        current = [""] * 6
        if number == "01":
            current = rows[:, 14:20].mean(axis=0)
        writer.writerow([arm, number, len(rows), in_range, *q, *gravity, *current])

    print("各轴最大值减最小值 (N·m)", np.ptp(torques, axis=0).round(4))


"""================================================================================
* 3.主函数
==================================================================================="""
def main():
    model, data = build("dual", zero=True, bare=True)
    if model.nq != 12:
        raise ValueError("请检查裸臂模型")
    path = folder / "data" / "05_gravity_plan.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        header = ["arm", "pose", "frames", "within_urdf_limits"]
        for field in ("q_rad", "gravity_Nm", "current_A"):
            for joint in range(1, 7):
                header.append(f"{field}_J{joint}")
        writer.writerow(header)
        analyze(model, data, "ur3", writer)
        analyze(model, data, "ur3e", writer)


"""================================================================================
* 4.程序入口
==================================================================================="""
if __name__ == "__main__":
    main()
