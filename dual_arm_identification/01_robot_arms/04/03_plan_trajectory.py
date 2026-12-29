"""
文件名称: 03_plan_trajectory.py
功能说明: 右臂 UR3e · 离线预演本臂轨迹，另一臂静止参与碰撞检查，结果保存到 `data/05_03_simulation/`
"""
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

folder = Path(__file__).resolve().parents[1]
platform = folder.parents[1] / "dual_arm_model"
sys.path.insert(0, str(platform / "mujoco_preview"))
from preview import build


"""================================================================================
* 1.六轴采用不同频率，四次正弦包络保证两端速度和加速度为零
==================================================================================="""
def trajectory(q0, group, profile="default"):
    t = np.linspace(0, 12, 1201)[:, None]
    cycles = [3, 4, 5, 6, 7, 8] if group == "train" else [5, 3, 4, 8, 6, 7]
    shift = 0.7 if group == "train" else -0.9
    amplitude = np.radians([5, 4, 4, 3, 3, 3])
    if profile == "slow":
        # 独立的小幅核对段。末端平移慢时也要限制腕部角速度。
        amplitude = np.radians([0.10, 0.08, 0.10, 0.20, 0.20, 0.40])
    if profile == "dynamic":
        cycles = [4, 3, 5, 7, 6, 9] if group == "train" else [3, 5, 4, 6, 8, 10]
        amplitude = np.radians([7, 7, 6, 4, 5 if group == "train" else 3.7, 2.35])
        shift = 1.2 if group == "train" else -1.1
    w = np.array(cycles) * (2 * np.pi / 12)
    phase = w * t + np.arange(6) * shift
    wave = np.sin(phase)
    k = np.pi / 12
    s, c = np.sin(k*t), np.cos(k*t)
    envelope = s**4
    speed = 4*k*s**3*c
    accel = 4*k*k*(3*s*s*c*c - s**4)
    q = q0 + amplitude * envelope * wave
    dq = amplitude * (speed*wave + envelope*w*np.cos(phase))
    ddq = amplitude * (accel*wave + 2*speed*w*np.cos(phase) - envelope*w*w*np.sin(phase))
    return q, dq, ddq


"""================================================================================
* 2.检查运动连杆与非相邻连杆、另一臂和固定平台的网格凸包距离
==================================================================================="""
def split_stand(scene, files):
    # 整个 L 形支架的凸包会封住立柱和横梁之间的空区。
    body = scene.find(".//body[@name='base_camera_link']")
    original = body.find("geom")
    body.remove(original)
    for part in ("post.stl", "beam.stl", "bracket.stl"):
        files[part] = (platform / "modules/camera_stand" / part).read_bytes()
        ET.SubElement(scene.find("asset"), "mesh", name=part, file=part)
        ET.SubElement(body, "geom", dict(original.attrib, mesh=part))


def geometry_pairs(model, moving):
    body = model.geom_bodyid
    i, j = np.triu_indices(model.ngeom, 1)
    a, b = body[i], body[j]
    check = np.isin(a, moving) | np.isin(b, moving)
    check &= (a != b) & (model.body_parentid[a] != b) & (model.body_parentid[b] != a)
    return i[check], j[check]


def clearance(model, data, pairs, closest):
    # 先用世界坐标包围盒排除不可能更近的几何对。
    box = model.geom_aabb
    rotation = data.geom_xmat.reshape(-1, 3, 3)
    center = data.geom_xpos + np.einsum("ijk,ik->ij", rotation, box[:, :3])
    half = np.einsum("ijk,ik->ij", abs(rotation), box[:, 3:])
    i, j = pairs
    gap = abs(center[i] - center[j]) - half[i] - half[j]
    candidates = np.flatnonzero(np.max(gap, axis=1) < closest[0])
    for index in candidates:
        a, b = int(i[index]), int(j[index])
        distance = mj.mj_geomDistance(model, data, a, b, closest[0], None)
        if distance < closest[0]:
            names = [model.body(model.geom_bodyid[g]).name for g in (a, b)]
            closest = (distance, *names)
            if distance <= 0:
                raise ValueError(f"凸包接触需复核 {closest}")
    return closest


"""================================================================================
* 3.逆动力学和激励检查。分别计算六个连杆对关节力矩的贡献
==================================================================================="""
def simulate(model, data, arm, ids, group, limits, writer, profile="default"):
    q, dq, ddq = trajectory(data.qpos[ids], group, profile)
    np.testing.assert_allclose(q[[0, -1]], [data.qpos[ids]] * 2, atol=1e-12)
    np.testing.assert_allclose([dq[[0, -1]], ddq[[0, -1]]], 0, atol=1e-12)
    tool = model.body(arm + "_robottool0").id
    jac = np.empty((6, model.nv))
    twist = np.empty_like(q)
    position = np.empty((len(q), 3))
    links = model.jnt_bodyid[ids]
    pairs = geometry_pairs(model, links)
    closest = (2.0, "", "")
    tau = np.zeros_like(q)
    force = np.zeros(model.nv)
    columns = np.zeros((len(q), 6, 6))

    for n in range(len(q)):
        data.qpos[ids] = q[n]
        data.qvel[ids] = dq[n]
        mj.mj_forward(model, data)
        mj.mj_jacBody(model, data, jac[:3], jac[3:], tool)
        twist[n] = jac @ data.qvel
        position[n] = data.xpos[tool]
        data.qacc[:] = 0
        data.qacc[ids] = ddq[n]
        mj.mj_rne(model, data, 1, force)
        tau[n] = force[ids]
        closest = clearance(model, data, pairs, closest)

        # 逐一去掉连杆空间惯量，差值为该连杆的力矩贡献，计算后立即恢复。
        for j, link in enumerate(links):
            inertia = data.cinert[link].copy()
            data.cinert[link] = 0
            mj.mj_rne(model, data, 1, force)
            data.cinert[link] = inertia
            columns[n, :, j] = tau[n] - force[ids]

    np.testing.assert_allclose(columns.sum(axis=2), tau, atol=1e-9)
    # 各轴另加黏性摩擦、平滑库仑摩擦和常值偏置，共 24 列。
    viscous = dq[:, :, None] * np.eye(6)
    bias = np.broadcast_to(np.eye(6), columns.shape)
    matrix = np.concatenate([columns, viscous, np.tanh(viscous/0.02), bias], axis=2)
    matrix = matrix.reshape(-1, 24)
    normalized = matrix / np.linalg.norm(matrix, axis=0)
    rank = np.linalg.matrix_rank(normalized)
    condition = np.linalg.cond(normalized)

    low, high = model.jnt_range[ids].T
    outside = (q.min(axis=0) < low) | (q.max(axis=0) > high)
    if np.any(outside & model.jnt_limited[ids].astype(bool)):
        raise ValueError("关节位置超出模型范围")
    vmax, amax, peak = [np.max(abs(x), axis=0) for x in (dq, ddq, tau)]
    if np.any(vmax > limits[:, 0]) or np.any(peak > limits[:, 1]):
        raise ValueError("超出 URDF 速度或力矩限制")
    if np.degrees(vmax.max()) > 20 or np.degrees(amax.max()) > 70:
        raise ValueError("超出本轮离线设计值")
    speed = np.linalg.norm(twist[:, :3], axis=1).max() * 1000
    spin = np.degrees(np.linalg.norm(twist[:, 3:], axis=1).max())
    travel = np.linalg.norm(position - position[0], axis=1).max() * 1000
    if profile == "slow" and (speed > 5 or spin > 5 or np.degrees(vmax.max()) > 5):
        raise ValueError(f"慢速核对段超限 {speed:.3f} mm/s, {spin:.3f} °/s")
    print(arm, profile, group, "峰值 °/s、°/s²、Nm", np.round([np.degrees(vmax.max()),
          np.degrees(amax.max()), peak.max()], 3), "秩", rank, "条件数", round(condition, 1),
          "最近 mm", round(closest[0]*1000, 3), *closest[1:])
    print("法兰峰值 mm/s、°/s，最大偏移 mm", np.round([speed, spin, travel], 3),
          "J6 力矩 RMS (mNm)", round(1000*np.sqrt(np.mean(tau[:, 5]**2)), 5))
    for j in range(6):
        writer.writerow([arm, group, j+1, np.degrees(q[:, j].min()), np.degrees(q[:, j].max()),
                         np.degrees(vmax[j]), np.degrees(amax[j]), peak[j], rank, condition,
                         closest[0]*1000, *closest[1:], profile, speed, spin, travel,
                         np.sqrt(np.mean(tau[:, j]**2))])
    return matrix, tau.ravel()


"""================================================================================
* 4.单臂依次仿真，另一臂固定。留出轨迹只用于验证
==================================================================================="""
def replay(model, data, arms, profile):
    import time
    from mujoco import viewer

    home = data.qpos.copy()
    clips = [(arm, group, ids, trajectory(home[ids], group, profile)[0])
             for group in ("train", "test") for arm, ids in arms.items()]
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = [0, -0.16, 1.07]
            window.cam.azimuth = 83
            window.cam.elevation = -18
            window.cam.distance = 1.65
        start = time.monotonic()
        while window.is_running():
            frame = int((time.monotonic() - start) * 100)
            arm, group, ids, path = clips[(frame // 1200) % len(clips)]
            n = frame % 1200
            with window.lock():
                data.qpos[:] = home
                data.qpos[ids] = path[n]
                data.qvel[:] = 0
                mj.mj_forward(model, data)
            label = "Left UR3" if arm == "ur3" else "Right UR3e"
            window.set_texts((None, None, "OFFLINE  " + profile.upper() + "\n" + label,
                              f"{group.upper()}\n{n/100:4.1f} / 12 s"))
            window.sync()
            time.sleep(1/60)


def main():
    arm = "ur3e"
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["default", "baseline", "slow", "dynamic"], default="default")
    parser.add_argument("--ui", action="store_true")
    args = parser.parse_args()
    profile = args.profile
    model, data = build("dual", bare=True, zero=False, decorate=split_stand)
    urdf = ET.parse(platform / "dual_pgi.urdf")
    arms = {arm: np.arange(6, 12)}
    output = Path(__file__).resolve().parent / "data/05_03_simulation"
    output.mkdir(exist_ok=True)
    filename = "summary.csv"
    if profile != "default":
        source = folder / "02/data/05_03_live/sync_20261227_202454_203463.csv"
        rows = np.loadtxt(source, delimiter=",", skiprows=1)
        if rows.shape[1] != 17 or not np.isfinite(rows).all() or rows[-1, 4] != 1:
            raise ValueError("示教记录末帧不可用")
        data.qpos[:] = rows[-1, 5:]
        filename = profile + ".csv"
    with (output / (filename + ".tmp")).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("arm,group,joint,min_deg,max_deg,peak_deg_s,peak_deg_s2,peak_Nm,rank,condition,min_mm,body_a,body_b,profile,tool_mm_s,tool_deg_s,offset_mm,rms_Nm".split(","))
        for arm, ids in arms.items():
            names = [model.joint(i).name for i in ids]
            expected = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
            if model.nv != 12 or names != [arm + "_robot" + name + "_joint" for name in expected]:
                raise ValueError("裸臂关节顺序不匹配")
            print(arm, "仿真起点 °", np.degrees(data.qpos[ids]).round(3))

        for arm, ids in arms.items():
            limits = []
            for i in ids:
                limit = urdf.find(f"joint[@name='{model.joint(i).name}']/limit")
                limits.append([float(limit.get("velocity")), float(limit.get("effort"))])
            train, torque = simulate(model, data, arm, ids, "train", np.array(limits), writer, profile)
            test, reference = simulate(model, data, arm, ids, "test", np.array(limits), writer, profile)
            params = np.linalg.lstsq(train, torque, rcond=None)[0]
            print("留出轨迹同模型力矩 RMSE (Nm)", np.sqrt(np.mean((test @ params - reference)**2)))

    (output / (filename + ".tmp")).replace(output / filename)
    if args.ui:
        replay(model, data, arms, profile)


if __name__ == "__main__":
    main()
