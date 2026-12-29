"""
文件名称: 04_calibrate_urdf.py
功能说明: 离线转换两套 DH 参数，默认只验证，--apply 才写入共用模型
"""

"""================================================================================
* 1.库/支持包引用
==================================================================================="""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(folder.parents[1] / "dual_arm_model"))
from solve_pregrasp import ROOT, chain, forward, transform


"""================================================================================
* 2.把各关节零位旋转轴转换到接近原模型的连杆坐标系
==================================================================================="""
def convert(text, arm, filename):
    dh = json.loads((folder / "02/data/04_calibration" / filename).read_text())
    joints = {j.find("child").get("link"): j for j in ET.fromstring(text).findall("joint")}
    path = chain(joints, arm + "_robottool0")
    moving = [(j, offset) for j, offset in path if j.get("type") != "fixed"]
    nominal = np.eye(4)
    frame = np.eye(4)
    parent = np.eye(4)
    for i, (joint, offset) in enumerate(moving):
        nominal = nominal @ offset
        frame = frame @ transform([0, 0, dh["d_m"][i]], Rotation.from_euler("z", dh["theta_rad"][i]))
        # 沿关节轴平移、绕该轴转动坐标系均不改变关节运动。最后一轴保留法兰基准。
        link = frame.copy()
        if i < 5:
            z = frame[:3, 2]
            link[:3, 3] += z * np.dot(z, nominal[:3, 3] - frame[:3, 3])
            y = np.cross(z, nominal[:3, 0])
            y /= np.linalg.norm(y)
            link[:3, 0] = np.cross(y, z)
            link[:3, 1] = y
        local = np.linalg.inv(parent) @ link
        xyz = " ".join(map(str, local[:3, 3]))
        rpy = " ".join(map(str, Rotation.from_matrix(local[:3, :3]).as_euler("xyz")))
        name = joint.get("name")
        pattern = f'(<joint name="{name}" type="[^"]+">(?:(?!</joint>)[\\s\\S])*?)<origin [^>]+/>'
        text, count = re.subn(pattern, lambda m: m[1] + f'<origin rpy="{rpy}" xyz="{xyz}"/>', text)
        if count != 1 or np.linalg.norm(local[:3, 3] - offset[:3, 3]) > .01:
            raise ValueError(name)
        parent = link
        frame = frame @ transform([dh["a_m"][i], 0, 0], Rotation.from_euler("x", dh["alpha_rad"][i]))
    return text


"""================================================================================
* 3.重新解析生成的 URDF，逐帧核对控制器基座到 tool0 的变换
==================================================================================="""
def verify(text, arm):
    joints = {j.find("child").get("link"): j for j in ET.fromstring(text).findall("joint")}
    base = np.linalg.inv(forward(chain(joints, arm + "_robotbase_link_inertia")))
    path = chain(joints, arm + "_robottool0")
    records = folder / "02/data"
    first = np.loadtxt(folder / "01" / "data" / "02_static" / f"{arm}_static_20261227_185409.csv", delimiter=",", skiprows=1)
    groups = [first[:, np.r_[0:14, 26:32]]]
    for number in ("02", "03", "04", "05"):
        groups.append(np.loadtxt(records / "04_poses" / f"{arm}_{number}.csv", delimiter=",", skiprows=1))
    rows = np.vstack(groups)
    poses = np.array([base @ forward(path, row[2:8]) for row in rows])
    mm = np.linalg.norm(poses[:, :3, 3] - rows[:, 14:17], axis=1) * 1000
    delta = Rotation.from_matrix(poses[:, :3, :3]).inv() * Rotation.from_rotvec(rows[:, 17:20])
    degrees = np.degrees(delta.magnitude())
    print(arm, len(rows), "最大位置差 mm", mm.max(), "最大姿态差 °", degrees.max())
    if not (mm.max() < 1e-6 and degrees.max() < 1e-6):
        raise ValueError("运动学复验未通过")


"""================================================================================
* 4.程序入口
==================================================================================="""
if __name__ == "__main__":
    model = ROOT / "dual_pgi.urdf"
    text = model.read_bytes().decode()
    if "--apply" in sys.argv:
        original = (ROOT / "dual_pgi.urdf.b0").read_bytes()
        text = convert(original.decode(), "ur3", "ur3_20261227_191014.json")
        text = convert(text, "ur3e", "ur3e_20261227_191015.json")
    verify(text, "ur3")
    verify(text, "ur3e")
    if "--apply" in sys.argv:
        if model.read_bytes() not in (original, text.encode()):
            raise ValueError("当前模型有其他修改，停止覆盖")
        model.write_bytes(text.encode())
