"""WS20 双臂抓取物理抓取预览。只使用本地模型，无实机接口。"""
import sys
import json
from itertools import product
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import sapien
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from assets.custom.b0 import load_b0, platform_frame
from envs.custom._ws20_contact import MeshCheck, WristConflict
from envs.custom._ws20_grip import Physics, GripLoss, SimDHGripper

# 兼容从 RoboTwin 目录直接按 envs.<任务名> 加载，复用同级整机模型的运动学。
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))
from dual_arm_model.solve_pregrasp import chain, forward

ROOT = Path(__file__).resolve().parents[2] / "assets/custom/b0"
FPS = 30  # 轨迹更新频率
CAMERA_FPS = 15
CAMERA_STRIDE = FPS // CAMERA_FPS
if FPS % CAMERA_FPS:
    raise ValueError("轨迹频率必须是相机频率的整数倍")
INITIAL_HOLD_S = 2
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
        """规划并逐帧检查抓取动作，返回运动实体和回放帧。"""
        if self.scene is None:
            raise RuntimeError("请先调用 setup_demo 初始化 B0 场景")
        self.plan_success = False
        self.failure = None
        moving, frames, self.failure = plan_grasp(
            self.robot, self.parts, self.grippers)
        self.plan_success = self.failure is None
        return moving, frames

    def check_success(self):
        """双臂完成抓取、提升、带件回程和保持，且未发生干涉或夹持失稳。"""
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


class NoGraspTrajectory(RuntimeError):
    """当前摆放的候选轨迹均未通过闭合前检查。"""


def _wrist_candidates(platform, cables, assignment, cfg):
    """各自沿实际护套投影选取夹爪朝向，按偏转量从小到大组合。"""
    rolls = {}
    for side in ("left", "right"):
        cable = cables[assignment[side]]
        offset = cable.nodes[cable.sleeve_end] - cable.head.get_pose().p
        x, y = platform[:3, :2].T @ offset
        if np.hypot(x, y) < 1e-8:
            raise NoGraspTrajectory(f"{side} 护套投影过短，无法确定出线方向")
        # 工具 Z 轴朝下，平台系下的方位角取反。将护套轴线归一到 [-90°, 90°) 作为初始角。
        rolls[side] = (-np.degrees(np.arctan2(y, x)) + 90) % 180 - 90

    step = cfg["wrist_step_deg"]
    limit = cfg["wrist_max_offset_deg"]
    if not 0 < step <= 90 or not 0 <= limit <= 90:
        raise ValueError("请检查腕角搜索步长和最大偏转角")
    deltas = [0]
    for i in range(1, int(limit / step) + 1):
        deltas.extend((-i * step, i * step))
    shifts = sorted(product(deltas, repeat=2), key=lambda d: (max(map(abs, d)), sum(map(abs, d))))
    for height in dict.fromkeys([cfg["tcp_height_m"], *cfg["alternative_heights_m"]]):
        for dl, dr in shifts:
            yield height, {"left": rolls["left"] + dl, "right": rolls["right"] + dr}


def plan_grasp(robot, parts, grippers=None):
    if grippers is None:
        grippers = {}
    ws = json.loads((ROOT / "ws20.json").read_text())
    cfg = ws["grasp_preview"]
    assignment = {ws[name]["arm"]: name for name in ("plug", "socket")}
    if set(assignment) != {"left", "right"}:
        raise ValueError("两个接插件须分别指定给左右臂")
    candidates = list(_wrist_candidates(platform_frame(robot), parts.cables, assignment, cfg))
    deferred = set()

    def priority(item):
        # 同一高度优先换掉推挤线缆的腕角。换另一侧后仍允许复查柔性接触。
        height, angles = item
        return sum((height, side, angle) in deferred for side, angle in angles.items())

    while candidates:
        current_height = candidates[0][0]
        height, angles = min((item for item in candidates if item[0] == current_height), key=priority)
        candidates.remove((height, angles))
        trial = dict(cfg, tcp_height_m=height, tool_roll_deg=angles)
        print(f"候选抓取高度 {height*1000:.1f} mm，左右腕角 (°)", np.round(list(trial["tool_roll_deg"].values()), 2))
        try:
            grippers.clear()
            return _attempt(robot, parts, assignment, trial, ws, grippers)
        except ValueError as exc:
            if grippers:
                raise RuntimeError("执行阶段出错，本次终止") from exc
            if isinstance(exc, WristConflict):
                angle = angles[exc.side]
                if exc.rigid:
                    # 同臂自碰撞不受另一臂朝向影响，仅在当前高度排除。
                    candidates = [(h, a) for h, a in candidates if h != height or a[exc.side] != angle]
                else:
                    deferred.add((height, exc.side, angle))
            print(f"放弃候选轨迹：{exc}")
    raise NoGraspTrajectory("未找到通过检查的抓取轨迹，本场景不采集")


def _attempt(robot, parts, assignment, cfg, ws, grippers):
    speed_scale = cfg["arm_speed_scale"]
    if speed_scale <= 0:
        raise ValueError("arm_speed_scale 必须大于零")

    def arm_ramp(seconds):
        return _ramp(seconds / speed_scale)

    home = robot.qpos.copy()
    names = [j.name for j in robot.active_joints]
    fingers = [names.index(side + "_pgi_" + finger + "_joint")
               for side in assignment for finger in ("up", "down")]
    approach, low, lift_end_z = (cfg[k] for k in (
        "approach_m", "tcp_height_m", "lift_end_height_m"))
    if not (0 < low < min(approach, lift_end_z)):
        raise ValueError("请检查接近起点、抓取高度和提升终点")
    # 下降和提升共用同一条竖直逆解曲线。
    high = max(approach, lift_end_z)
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
        # 保留初始帧，确保按下一帧对齐动作后，静止时长仍为 INITIAL_HOLD_S。
        frames.extend([frames[-1]] * (INITIAL_HOLD_S * FPS))
        for t in arm_ramp(3.0):
            sample(1, home + t*(line(approach)-home))
        # 按行程缩放时间，沿用原下降和提升速度。
        for t in arm_ramp(3.2 * (approach - low) / 0.070):
            z = approach + t*(low-approach)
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
        for t in arm_ramp(2.0 * (lift_end_z - low) / 0.040):
            z = low + (lift_end_z - low)*t
            q = line(z)
            sample(4, q, z)
        for clip in clips:
            if max(p.angle for p in clip.posts) > 1e-5:
                raise ValueError("支撑座未完全释放")
        # 直接从慢速提升的最后一帧插值回默认臂姿，夹爪继续保持闭合。
        lifted_q = frames[-1][1]
        target = home.copy()
        for t in arm_ramp(3.0):
            sample(5, lifted_q + t*(target-lifted_q))
        np.testing.assert_allclose(frames[-1][1][arm_ids], home[arm_ids], atol=1e-6)
        # 回位后保持一秒，继续求解接触并检查滑落。
        for _ in range(FPS):
            sample(5, target)
        print("提升时左右座支柱法向力之和峰值 (N)", peak_normal.round(3), "最大相对位移 (mm)", (peak_slip*1000).round(3))
        print(f"线缆接触修正 {check.contact_frames} 帧，回程线尾触台 {check.table_frames} 帧")
        for name, cable in parts.cables.items():
            dz_mm = 1000 * cable.tip_offset[2]
            direction = "上翘" if dz_mm > 0 else "下垂"
            print(f"{name} 回程后线尾相对直线延长位置{direction} {abs(dz_mm):.3f} mm")
        print(f"六阶段抓取完成，双臂已带件回到默认位置并保持一秒，共 {len(frames)} 帧")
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
