"""
左臂裸法兰沿平台 Z 轴移动。仅检查离线路径，不连接控制器。
"""
import importlib
import argparse

import mujoco as mj
import numpy as np

plan = importlib.import_module("05_03_plan")
trial = importlib.import_module("05_03_movel_trial")


"""================================================================================
* 1.每段与真机试验使用相同的固定参考起点
==================================================================================="""
def main(mm, show=False, resume=False):
    q_ref, tcp_ref = trial.trial_start(mm)
    if resume:
        if mm != -20:
            raise ValueError("只支持上次中断的下行段")
        log = trial.folder / "05_03_live/sync_20261227_205917_553542.csv"
        rows = np.loadtxt(log, delimiter=",", skiprows=1)
        stopped = rows[(abs(rows[:, 2] - 10129) < 0.45) & (rows[:, 4] == 1), 5:]
        if len(stopped) < 15 or np.ptp(stopped, axis=0).max() > np.radians(0.03):
            raise ValueError("没有有效停稳段")
        q_ref = np.median(stopped, axis=0)

    model, data = plan.build("dual", bare=True, zero=True, decorate=plan.split_stand)
    joints = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    names = [arm + "_robot" + j + "_joint" for arm in ("ur3", "ur3e") for j in joints]
    if [model.joint(i).name for i in range(model.njnt)] != names:
        raise ValueError("裸臂关节顺序异常")
    data.qpos[:] = q_ref
    mj.mj_forward(model, data)
    home = data.qpos.copy()
    tool = data.body("ur3_robottool0")
    start = tool.xpos.copy()
    rotation = tool.xmat.copy()
    up = data.body("platform_frame").xmat.reshape(3, 3)[:, 2].copy()

    # 左臂基座有倾角，平台竖直方向与控制器基座 Z 轴不同。
    base = data.body("ur3_robotbase_link_inertia")
    world_to_base = base.xmat.reshape(3, 3).T
    np.testing.assert_allclose(world_to_base @ up, trial.up, atol=1e-10)
    actual = world_to_base @ (start-base.xpos)
    if resume:
        goal = trial.absolute_goal()
        mm = -trial.remaining(actual, goal)
        if mm >= -0.2:
            raise ValueError("已在终点附近")
        displacement = world_to_base.T @ (goal[:3] - actual)
    elif np.linalg.norm(actual - tcp_ref) >= 0.0002:
        raise ValueError("参考关节角与 TCP 不符")
    else:
        displacement = up * mm / 1000
    print("左臂基座位移 (mm)", world_to_base @ displacement * 1000)

    # 2. 每 0.01 mm 求解一次逆运动学，保持法兰朝向，右臂固定。
    pairs = plan.geometry_pairs(model, model.jnt_bodyid[:6])
    closest = (2.0, "", "")
    jac = np.empty((6, model.nv))
    peak = np.zeros(6)
    count = int(np.ceil(abs(mm) * 100))
    steps = list(range(count + 1))
    frames = []
    wrist = np.flatnonzero(np.isin(model.geom_bodyid, model.jnt_bodyid[3:6]))
    def heights(i):
        mesh = model.mesh(model.geom_dataid[i])
        first = mesh.vertadr[0]
        vertices = model.mesh_vert[first:first + mesh.vertnum[0]]
        return vertices @ data.geom_xmat[i].reshape(3, 3)[2] + data.geom_xpos[i, 2]

    desk = model.body("base_desk_link").id
    top = max(heights(i).max() for i in np.flatnonzero(model.geom_bodyid == desk))
    wrist_gap = np.inf
    if mm == 1:
        steps += list(range(99, -1, -1))
    for step in steps:
        target = start + displacement * (step / count)
        for _ in range(5):
            mj.mj_forward(model, data)
            error = target - tool.xpos
            # 在世界系同时校正微小角度残差，防止长路径累计姿态漂移。
            rot = rotation.reshape(3, 3) @ tool.xmat.reshape(3, 3).T
            skew = (rot - rot.T) / 2
            angle_error = skew[[2, 0, 1], [1, 2, 0]]
            if np.linalg.norm(error) < 1e-10 and np.linalg.norm(angle_error) < 1e-10:
                break
            mj.mj_jacBody(model, data, jac[:3], jac[3:], tool.id)
            data.qpos[:6] += np.linalg.solve(jac[:, :6], np.r_[error, angle_error])
        else:
            raise ValueError("直线位置未收敛")
        np.testing.assert_allclose(tool.xmat, rotation, atol=1e-7, rtol=0)
        low, high = model.jnt_range.T
        outside = (data.qpos < low) | (data.qpos > high)
        if np.any(outside & model.jnt_limited.astype(bool)):
            raise ValueError("超出模型关节限位")
        closest = plan.clearance(model, data, pairs, closest)
        frames.append(data.qpos.copy())
        wrist_gap = min(wrist_gap, min(heights(i).min() for i in wrist) - top)
        peak = np.maximum(peak, abs(data.qpos[:6] - home[:6]))

    np.testing.assert_allclose(data.qpos[6:], home[6:], atol=1e-7, rtol=0)
    if mm == 1:
        np.testing.assert_allclose(data.qpos, home, atol=1e-7, rtol=0)
    print("采样点数", len(steps), "末帧平台位移 (mm)", (tool.xpos-start)*1000)
    print("左臂相对起点的最大关节变化 (°)", np.degrees(peak).round(5))
    print("最小模型间距 (mm)", round(closest[0]*1000, 3), *closest[1:])
    print("腕部最低点相对工作台网格最高点的高度差 (mm)", round(wrist_gap*1000, 3))
    print("末帧法兰中心相对工作台网格最高点的高度差 (mm)", round((tool.xpos[2]-top)*1000, 3))
    if resume:
        # 离线梯形速度曲线，速度 5 mm/s，加速度 2 mm/s²。
        length = np.linalg.norm(displacement)*1000
        speed = min(5., np.sqrt(2*length))
        ramp = speed / 2
        duration = length/speed + ramp
        t = np.linspace(0, duration, round(duration*100)+1)
        s = np.where(t < ramp, t*t, np.where(t > duration-ramp,
                     length-(duration-t)**2, speed*(t-ramp/2)))
        print("仅仿真：峰值 %.3f mm/s，预计 %.3f 秒" % (speed, duration))
        steps = s / length * abs(mm) * 100
        frames = np.array(frames)[np.rint(s/length*count).astype(int)]
    if show:
        replay(model, data, frames, steps, mm)


def replay(model, data, frames, steps, mm):
    import time
    from mujoco import viewer

    start = time.monotonic()
    def restart(key):
        nonlocal start
        if key == ord("R"):
            start = time.monotonic()

    data.qpos[:] = frames[0]
    mj.mj_forward(model, data)
    tip = data.body("ur3_robottool0")
    origin = tip.xpos.copy()
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False,
                               key_callback=restart) as window:
        with window.lock():
            window.cam.lookat[:] = [-0.05, -0.27, 0.985]
            window.cam.azimuth = 65
            window.cam.elevation = -16
            window.cam.distance = 1.38
            if mm < 0:
                window.cam.lookat[:] = origin + [-0.045, 0, -0.02]
                window.cam.azimuth = 108
                window.cam.elevation = -6
                window.cam.distance = 0.43
        start = time.monotonic()
        while window.is_running():
            elapsed = (time.monotonic() - start) % (len(frames)/100 + 14)
            index = min(len(frames)-1, max(0, int((elapsed-6)*100)))
            with window.lock():
                data.qpos[:] = frames[index]
                mj.mj_forward(model, data)
                if mm < 0:
                    scene = window.user_scn
                    for i, (z, color) in enumerate([
                        (origin[2], [0.1, 0.9, 0.4, 1]),
                        (origin[2]+mm/1000, [1., 0.45, 0.05, 1]),
                        (tip.xpos[2], [0.1, 0.75, 1., 1])]):
                        pos = np.array([origin[0]+(0.022 if i == 2 else 0.04), origin[1]-0.03, z])
                        mj.mjv_initGeom(scene.geoms[i], mj.mjtGeom.mjGEOM_BOX,
                                        np.array([0.007, 0.001, 0.0015]), pos, np.eye(3).ravel(),
                                        np.array(color, dtype=np.float32))
                    scene.ngeom = 3
            label = "START" if index == 0 else "END" if index == len(frames)-1 else "PATH"
            window.set_texts((None, None, "OFFLINE  |  UR3   [R] Replay\n" + label,
                              f"Platform Z\n{np.sign(mm)*steps[index]/100:+.2f} mm"))
            window.sync()
            time.sleep(1/60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    trial.add_direction(parser)
    parser.add_argument("--ui", action="store_true")
    parser.add_argument("--resume-preview", action="store_true")
    args = parser.parse_args()
    main(trial.distance_mm(args), args.ui, args.resume_preview)
