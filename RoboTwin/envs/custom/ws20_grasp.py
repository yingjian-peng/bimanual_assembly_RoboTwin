"""WS20 双臂抓取物理抓取预览。只使用本地模型，无实机接口。"""
import sys
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import sapien
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from assets.custom.b0 import load_b0, platform_frame
from envs.custom._ws20_contact import MeshCheck
from envs.custom._ws20_grip import Physics, GripLoss, SimDHGripper

# 兼容从 RoboTwin 目录直接按 envs.<任务名> 加载，复用同级整机模型的运动学。
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))
from dual_arm_model.solve_pregrasp import chain, forward

ROOT = Path(__file__).resolve().parents[2] / "assets/custom/b0"
FPS = 30
STAGES = ["默认位姿", "规划至接近起点", "竖直下降", "闭合夹爪", "竖直提升", "携带工件返回默认位姿"]


class ws20_grasp:
    """B0 双臂分别抓取公母头并带件返回，使用SAPIEN 运动学规划与 PhysX 接触求解。"""

    def __init__(self):
        self.scene = None
        self.plan_success = False
        self.failure = None

    def setup_demo(self, *, seed=None, light_seed=None):
        """加载平台，随机摆放工件并让线缆在重力下稳定。"""
        self.plan_success = False
        self.failure = None
        self.scene = sapien.Scene()
        self.scene.add_ground(0)
        self.robot, self.cameras, self.parts = load_b0(
            self.scene, light_seed=light_seed, cable_seed=seed)
        settle_cables(self.robot, self.parts)
        self.grippers = {}

    def play_once(self):
        """规划并逐帧检查六阶段动作，返回运动实体和回放帧。"""
        if self.scene is None:
            raise RuntimeError("请先调用 setup_demo 初始化 B0 场景")
        self.plan_success = False
        self.failure = None
        moving, frames, self.failure = plan_grasp(self.robot, self.parts, self.grippers)
        self.plan_success = self.failure is None
        return moving, frames

    def check_success(self):
        """规划通过要求支柱释放、双臂回位、两端面相向同轴且无未解决的干涉。"""
        return self.plan_success


def _vertical(robot, parts, assignment, cfg, heights, home, joint_names):
    """每隔约 4 mm 求一次连续逆解，按高度插值，保持工具姿态不变。"""
    scene = json.loads((ROOT / "scene.json").read_text())
    source = ElementTree.parse(ROOT / scene["model_dir"] / scene["urdf"])
    joints = {j.find("child").get("link"): j for j in source.findall("joint")}
    ref = platform_frame(robot)
    table_z = scene["table_height_world_m"]
    points = np.tile(home.astype(float), (len(heights), 1))
    targets = {}
    for side, name in assignment.items():
        path = chain(joints, side + "_pgi_tool_Link")
        ids = [joint_names.index(j.get("name")) for j, _ in path if j.get("type") != "fixed"]
        q = home[ids].astype(float)
        obj = parts.clips[name].connector.get_pose().to_transformation_matrix()
        goal = obj.astype(float)
        goal[:3, :3] = ref[:3, :3] @ np.diag([-1., 1., -1.])
        goal[:3, :3] = goal[:3, :3] @ Rotation.from_euler("z", cfg["tool_roll_deg"][side], degrees=True).as_matrix()
        if not np.allclose(goal[:3, 2], obj[:3, 2], atol=1e-5):
            raise ValueError("当前直线抓取仅适用于竖放工件")
        targets[side] = goal
        def residual(angles):
            pose = forward(path, angles)
            rot = Rotation.from_matrix(goal[:3, :3].T @ pose[:3, :3])
            return np.r_[pose[:3, 3] - goal[:3, 3], 0.2 * rot.as_rotvec()]
        for i, z in enumerate(heights):
            goal[2, 3] = table_z + z
            sol = least_squares(residual, q, bounds=robot.qlimits[ids].T, gtol=1e-11)
            if np.linalg.norm(sol.fun) > 1e-7 or (i and max(abs(sol.x - q)) > 0.2):
                raise ValueError(f"{side} 在桌面上方 {z*1000:.2f} mm 处缺少连续逆解")
            q = sol.x
            points[i, ids] = q
    return CubicSpline(heights[::-1], points[::-1]), targets


def _ramp(seconds):
    for t in np.linspace(0, 1, round(seconds * FPS) + 1)[1:]:
        yield t*t*t*(10 + t*(-15 + 6*t))


def settle_cables(robot, parts):
    ws = json.loads((ROOT / "ws20.json").read_text())
    assignment = {ws[name]["arm"]: name for name in ("plug", "socket")}
    # 仅在初始化时排除与桌架、另一支座等相交的自由落线方向；不改变接插件角度。
    check = MeshCheck(robot, parts, assignment, STAGES, FPS)
    for name, cable in parts.cables.items():
        initial = cable.direction.copy()
        keys = {e.name for e in cable.segments}
        pairs = [(a,b) for a,b in check.pairs + check.soft if a in keys or b in keys]
        for angle in [0] + [d*s for d in range(15,181,15) for s in (1,-1)]:
            if angle:
                cable.direction = Rotation.from_euler("z", angle, degrees=True).apply(initial)
                cable.update(0)
            check.update()
            if not any(check.hit(a,b) for a,b in pairs):
                if angle:
                    print(f"{name} 初始线缆与场景相交，重新铺放偏转 {angle}°")
                break
        else:
            raise ValueError("找不到无初始穿透的落线方向")


def plan_grasp(robot, parts, grippers=None):
    if grippers is None:
        grippers = {}
    ws = json.loads((ROOT / "ws20.json").read_text())
    cfg = ws["grasp_preview"]
    assignment = {ws[name]["arm"]: name for name in ("plug", "socket")}
    if set(assignment) != {"left", "right"}:
        raise ValueError("两个接插件须分别指定给左右臂")
    # 用自由下垂后的护套中心线求初始开口朝向，选择离标称腕角最近的等价解。
    platform = platform_frame(robot)
    rolls = {}
    facing = {}
    for side, name in assignment.items():
        cable = parts.cables[name]
        x, y, _ = platform[:3, :3].T @ (cable.nodes[cable.sleeve_end] - cable.head.get_pose().p)
        nominal = cfg["tool_roll_deg"][side]
        rolls[side] = nominal + (-np.degrees(np.arctan2(y, x))-nominal+90) % 180 - 90
        # 选择让落线在回程结束时仍能从同一侧离开夹指的等价腕角。
        facing[side] = rolls[side]
        if (x*np.cos(np.radians(rolls[side])) - y*np.sin(np.radians(rolls[side]))) * (1 if side=="left" else -1) > 0:
            facing[side] -= np.copysign(180., rolls[side])
    candidates = [(cfg["tcp_height_m"], 0), (cfg["tcp_height_m"], None), *cfg["alternatives_m_deg"]]
    trials = [(height, cfg["tool_roll_deg"] if delta is None else
               {k: v+delta for k,v in rolls.items()}) for height, delta in candidates]
    # 夹指关于工具轴有两种相反的进给朝向，腕部相机和支架并不对称。
    opposite = {k: v - np.copysign(180., v) if abs(v)>45 else v for k,v in rolls.items()}
    if opposite != rolls:
        trials.insert(1, (cfg["tcp_height_m"], opposite))
    combined = {k: opposite[k] if opposite[k] != rolls[k] else facing[k] for k in rolls}
    if combined not in (rolls, facing, opposite):
        trials.insert(1, (cfg["tcp_height_m"], combined))
    if facing != rolls and facing != opposite:
        trials.insert(1, (cfg["tcp_height_m"], facing))
    # 反向抓取若受腕部支架限制，再试标称角的反向解，另一臂仍按落线方向抓取。
    if facing != rolls:
        reverse = {k: cfg["tool_roll_deg"][k] + 180 if facing[k] != rolls[k] else v
                   for k, v in facing.items()}
        trials.insert(2, (cfg["tcp_height_m"], reverse))
    for height, angles in trials:
        trial = dict(cfg, tcp_height_m=height, tool_roll_deg=angles)
        print(f"候选抓取高度 {height*1000:.1f} mm，左右腕角 (°)", np.round(list(trial["tool_roll_deg"].values()), 2))
        try:
            grippers.clear()
            return _attempt(robot, parts, assignment, trial, ws, grippers)
        except ValueError as exc:
            if grippers:
                raise RuntimeError("执行阶段出错，本次终止") from exc
            print(f"放弃候选轨迹：{exc}")
    raise RuntimeError("未找到通过检查的抓取轨迹，本场景不采集")


def _attempt(robot, parts, assignment, cfg, ws, grippers):
    home = robot.qpos.copy()
    names = [j.name for j in robot.active_joints]
    fingers = [names.index(side + "_pgi_" + finger + "_joint")
               for side in assignment for finger in ("up", "down")]
    high, low, lift = (cfg[k] for k in ("approach_m", "tcp_height_m", "lift_m"))
    if not 0 < low < low + lift < high:
        raise ValueError("请检查抓取高度、提升量和接近起点")
    line, targets = _vertical(robot, parts, assignment, cfg,
                              np.linspace(high, low, int(np.ceil((high-low)/.004))+1), home, names)
    check = MeshCheck(robot, parts, assignment, STAGES, FPS)
    tools = {side: robot.find_link_by_name(side + "_pgi_tool_Link") for side in assignment}
    clips = [parts.clips[n] for n in assignment.values()]
    moving = [c.connector for c in clips] + [post.entity for c in clips for post in c.posts]
    moving.extend(parts.pads.entities.values())
    moving.extend(e for cable in parts.cables.values() for e in cable.segments)
    original = [e.get_pose() for e in moving]
    frames = []
    physics = None
    limits = cfg["physics"]
    failure = None
    reference = {}
    lost = dict.fromkeys(assignment, 0)
    peak_normal = np.zeros(2)
    peak_slip = np.zeros(2)

    def relative(side):
        return (tools[side].entity_pose.inv()*parts.clips[assignment[side]].connector.pose).p.copy()

    def step_contact(q):
        q = q.copy()
        q[fingers] = 0
        robot.set_qpos(q)
        parts.pads.sync(np.zeros(4))
        q[fingers] = physics.advance(True)
        robot.set_qpos(q)
        parts.pads.sync(np.zeros(4))
        return q

    arm_ids = np.delete(np.arange(home.size), fingers)
    wrist = {side: names.index(arm + "_robotwrist_3_joint")
             for side, arm in (("left", "ur3"), ("right", "ur3e"))}

    disturbed = False

    def sample(stage, q, z=None):
        nonlocal disturbed
        previous = {c:(c.nodes,c.velocity,c.tangents,c.bends) for c in parts.cables.values()}
        if np.any(q < robot.qlimits[:, 0]) or np.any(q > robot.qlimits[:, 1]):
            raise ValueError("轨迹超出关节限位")
        robot.set_qpos(q)
        if z is not None:
            for side, tool in tools.items():
                expected = targets[side].copy()
                expected[2, 3] += z - low
                np.testing.assert_allclose(tool.entity_pose.to_transformation_matrix(), expected, atol=5e-6)
        if physics is not None:
            q = step_contact(q)
            if stage == 4:
                np.maximum(peak_normal, physics.post_normal, out=peak_normal)
            if stage == 5 and max(abs(q[j]-frames[-1][1][j]) for j in wrist.values()) * FPS > np.pi:
                raise GripLoss("腕部回程速度过快")
            for i, side in enumerate(assignment):
                if side not in reference:
                    if min(physics.normal[2*i:2*i+2]) >= 1.:
                        reference[side] = relative(side)
                    continue
                slip = np.linalg.norm(relative(side)-reference[side])
                peak_slip[i] = max(slip, peak_slip[i])
                held = min(physics.normal[2*i:2*i+2]) > 0.01
                lost[side] = 0 if held else lost[side]+1
                if slip > limits["slip_m"] or lost[side] >= limits["loss_frames"]:
                    grippers[side].status = SimDHGripper.LOST
                    raise GripLoss(f"{side} 夹持失稳，相对位移 {slip*1000:.2f} mm，连续失去双指接触 {lost[side]} 帧")
        else:
            parts.pads.sync(np.zeros(4))
        if physics is not None or disturbed:
            parts.update_cables(1/FPS)
        contacts = check.contact_frames
        check.verify(stage, cfg, previous)
        disturbed |= check.contact_frames > contacts
        frames.append((stage, q.copy(), [e.get_pose() for e in moving]))

    try:
        sample(0, home)
        frames.extend([frames[-1]] * FPS)
        for t in _ramp(3.0):
            sample(1, home + t*(line(high)-home))
        for t in _ramp(3.2):
            z = high + t*(low-high)
            sample(2, line(z), z)
        # 从这里起只执行一次。先让扭簧支柱在重力下与工件平衡，再发闭合指令。
        physics = Physics(parts, assignment, grippers, ws, FPS)
        for _ in range(6):
            physics.advance(False)
        duration = max(abs(d.target)/d.speed for d in grippers.values()) + .15
        for _ in range(int(np.ceil(duration*FPS))):
            sample(3, line(low), low)
        for i, (side, driver) in enumerate(grippers.items()):
            forces = physics.normal[2*i:2*i+2]
            driver.status = driver.HELD if min(forces) > .01 else driver.EMPTY
            print(f"{side} 目标 {driver.read_set_position()}，实际 {driver.read_current_position()}，"
                  f"双指法向力 {forces.round(2)} N，状态 {driver.status}")
            reference.setdefault(side, relative(side))
        if any(d.status != d.HELD for d in grippers.values()):
            raise GripLoss("未形成双指夹持，取消提升")
        for t in _ramp(2.0):
            z = low + lift*t
            q = line(z)
            sample(4, q, z)
        for clip in clips:
            if max(p.angle for p in clip.posts) > 1e-5:
                raise ValueError("支撑座未完全释放")
        # 先经上方安全点，再恢复初始臂姿。夹指继续保持闭合。
        for t in _ramp(1.2):
            z = low + lift + t*(high-low-lift)
            q = line(z)
            sample(5, q, z)
        # 夹紧后按固定关节轨迹回程。线缆接触只修正柔性杆，不对腕角施加反馈。
        start = line(high)
        target = home.copy()
        for t in _ramp(3.0):
            sample(5, start + t*(target-start))
        np.testing.assert_allclose(frames[-1][1][arm_ids], home[arm_ids], atol=1e-6)
        # 回位后保持一秒，继续求解接触并检查滑落。
        for _ in range(FPS):
            sample(5, target)
        print("提升时左右座支柱法向力之和峰值 (N)", peak_normal.round(3), "最大相对位移 (mm)", (peak_slip*1000).round(3))
        print(f"线缆接触修正 {check.contact_frames} 帧，回程线尾触台 {check.table_frames} 帧")
        for name, cable in parts.cables.items():
            print(f"{name} 水平回程后线尾下垂 {-1000*cable.tip_offset[2]:.3f} mm")
        ends = [c.connector.get_pose().to_transformation_matrix() for c in clips]
        direction = ends[0][:3, 2]
        delta = ends[1][:3, 3] - ends[0][:3, 3]
        error = np.linalg.norm(np.cross(delta, direction))
        angle = np.degrees(np.arccos(np.clip(-direction @ ends[1][:3,2], -1, 1)))
        print(f"端面横向偏差 {error*1000:.3f} mm，相向角误差 {angle:.3f}°")
        if direction @ ends[1][:3, 2] > -0.99999 or delta @ direction <= 0 or error > .0001:
            raise GripLoss("已带件回位，但未满足原有同轴验收条件")
        print(f"六阶段检查通过，共 {len(frames)} 帧，端面间距 {np.linalg.norm(delta)*1000:.2f} mm")
    except (GripLoss, ValueError) as exc:
        if physics is None:
            raise
        for d in grippers.values():
            if d.status == d.MOVING:
                d.status = d.EMPTY
        failure = str(exc)
        print(f"本次失败，不重抓、不采集：{failure}")
        # 停住手腕，继续计算自由下落和台面碰撞；失败状态不可恢复为成功。
        hold = robot.qpos.copy()
        for _ in range(round(limits["settle_s"]*FPS)):
            q = step_contact(hold)
            for i, (side, d) in enumerate(grippers.items()):
                if d.status == d.HELD:
                    held = min(physics.normal[2*i:2*i+2]) > .01
                    lost[side] = 0 if held else lost[side]+1
                    if (lost[side] >= limits["loss_frames"] or
                            np.linalg.norm(relative(side)-reference[side]) > limits["slip_m"]):
                        d.status = d.LOST
            try:
                parts.update_cables(1/FPS)
            except ValueError:
                break
            frames.append((frames[-1][0], q.copy(), [e.get_pose() for e in moving]))
    finally:
        robot.set_qpos(home)
        for e, pose in zip(moving, original):
            e.set_pose(pose)
        parts.pads.sync(np.zeros(4))
        parts.update_clips(0)
        parts.update_cables(0)
    return moving, frames, failure
