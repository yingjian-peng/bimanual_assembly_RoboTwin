"""
文件名称: 03_verify_poses.py
功能说明: 离线比较各姿态的标称 URDF、校准 DH 和控制器 TCP
"""

"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(folder.parents[1] / "dual_arm_model"))
from solve_pregrasp import ROOT, chain, forward


"""================================================================================
* 2.按控制器给出的标准 DH 参数计算法兰位姿
==================================================================================="""
def calibrated_pose(q, dh):
    pose = np.eye(4)
    for i in range(6):
        theta = q[i] + dh["theta_rad"][i]
        alpha = dh["alpha_rad"][i]
        a = dh["a_m"][i]
        d = dh["d_m"][i]
        c, s = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        pose = pose @ np.array([[c, -s*ca,  s*sa, a*c],
                                [s,  c*ca, -c*sa, a*s],
                                [0,    sa,    ca,   d],
                                [0,     0,     0,   1]])
    return pose


"""================================================================================
* 3.各姿态取同一帧的关节角与 TCP，比较位置差和相对旋转角
==================================================================================="""
def compare(arm, filename):
    dh = json.loads((folder / "02/data/04_calibration" / filename).read_text())
    urdf = ET.parse(ROOT / "dual_pgi.urdf.b0")
    joints = {j.find("child").get("link"): j for j in urdf.findall("joint")}
    base = forward(chain(joints, arm + "_robotbase_link_inertia"))
    path = chain(joints, arm + "_robottool0")
    print(arm, "姿态 | 标称误差 (mm, °) | 校准误差 (mm, °)")
    previous = []
    for number in ("01", "02", "03", "04", "05"):
        if number == "01":
            file = folder / "01" / "data" / "02_static" / f"{arm}_static_20261227_185409.csv"
        else:
            file = folder / "02/data/04_poses" / f"{arm}_{number}.csv"
            if not file.exists():
                continue
        rows = np.loadtxt(file, delimiter=",", skiprows=1)
        row = rows[len(rows)//2]
        q = row[2:8]
        tcp = row[26:32] if number == "01" else row[14:20]
        if any(np.max(np.abs(np.sin((q-old)/2))) < 0.001 for old in previous):
            print(number, "与已采姿态接近，请复核")
        previous.append(q)
        nominal = np.linalg.inv(base) @ forward(path, q)
        calibrated = calibrated_pose(q, dh)
        print(number, end="")
        for pose in (nominal, calibrated):
            distance = np.linalg.norm(pose[:3, 3] - tcp[:3]) * 1000
            rotation = Rotation.from_matrix(pose[:3, :3])
            angle = (rotation.inv() * Rotation.from_rotvec(tcp[3:])).magnitude()
            print(f" | {distance:.6g} mm, {np.degrees(angle):.6g}°", end="")
        print()


"""================================================================================
* 4.程序入口
==================================================================================="""
if __name__ == "__main__":
    compare("ur3", "ur3_20261227_191014.json")
    compare("ur3e", "ur3e_20261227_191015.json")
