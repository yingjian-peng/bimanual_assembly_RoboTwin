"""WS20 DP simulation only. No expert trajectory, recorded observations or hardware."""
import argparse
import csv
from datetime import datetime
from scipy.spatial.transform import Rotation
from collections import deque
import json
from pathlib import Path
import importlib
import sys

import cv2
import numpy as np
import sapien
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
SIZE, FPS = (320, 180), 15
from XPolicyLab.utils.process_data import encode_image_bit, decode_image_bit

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "RoboTwin"))
from assets.custom.b0 import sync_fingers
from envs.custom.ws20_grasp import (ws20_grasp, MeshCheck, Physics, STAGES,
                                   ROOT, FPS as SIM_FPS, CAMERA_STRIDE)
from scripts.ws20.showcase import style_preview, front_pose
from scripts.ws20.ws20_record import CAMERAS as STREAMS


# Display camera only. The three policy cameras remain fixed.
VIEWS = ("overview", "front", "close", "left", "right")


def set_view(viewer, view):

    if view == "front":
        pose, fov = front_pose(), .59
    else:
        if view == "overview":
            xyz, pitch, yaw, fov = (.27, -1.48, 1.55), .42, 1.79, .68
        elif view in ("left", "right"):
            # 从对应手臂外侧略向前偏，避免两臂在侧视投影中完全重叠。
            left = view == "left"
            xyz = (-1.12 if left else 1.12, -.55, 1.19)
            pitch, yaw, fov = .20, (.32 if left else np.pi-.32), .52
        else:
            xyz, pitch, yaw, fov = (0, -1.05, 1.12), .26, np.pi/2, .72
        quat = Rotation.from_euler("xyz", [0, pitch, yaw]).as_quat()
        pose = sapien.Pose(xyz, np.roll(quat, 1))
    # 将平台中心投影到主画面中央，给右侧约 20% 的相机栏留空。
    offset = {"overview": .18, "front": .16, "close": .085, "left": .11, "right": .11}[view]
    pose = pose * sapien.Pose([0, -offset, 0])
    viewer.window.set_camera_parameters(.01, 5., fov)
    viewer.set_camera_pose(pose)


def collision_report(check):
    """Query only the stopping pairs, before the next mesh update."""
    from mplib.collision_detection import fcl

    # A failed cable solve may have moved its segments since the last query.
    check.update()
    reports = []
    for a, b in check.failure_pairs:
        objects = (check.mesh[a][0], check.mesh[b][0])
        result = fcl.collide(*objects, fcl.CollisionRequest(256, True))
        contacts = [c for c in result.get_contacts() if np.isfinite(c.pos).all()]
        contacts.sort(key=lambda c: c.penetration_depth, reverse=True)
        points = []
        for c in contacts:
            if all(np.linalg.norm(c.pos-p) > .001 for p in points):
                points.append(c.pos.copy())
        if result.is_collision():
            depths = [c.penetration_depth for c in contacts if np.isfinite(c.penetration_depth)]
            metric = "gap 0 mm"
            if a not in check.cable_map and b not in check.cable_map and depths and max(depths) > 0:
                metric += f" | FCL local depth ~{max(depths)*1000:.3f} mm"
        else:
            gap = fcl.distance(*objects).min_distance
            metric = f"gap {gap*1000:.3f} mm" if 0 <= gap < 100 else "gap unavailable"
        print(f"{a} / {b}: {metric} | {len(points)} 个接触标记")
        if points:
            print("代表接触点，世界坐标 XYZ (mm)", np.round(points[0]*1000, 3))
        reports.append((a, b, metric, points))
    return reports


def highlight_collision(scene, check, reports):
    """Replace only the failed visuals, avoiding changes to shared mesh materials."""
    red = sapien.render.RenderMaterial(base_color=[1, .025, .015, 1], emission=[.3, 0, 0, 0])
    yellow = sapien.render.RenderMaterial(base_color=[1, .95, 0, 1], emission=[1, .8, 0, 0])
    for name in {k for a, b, _, _ in reports for k in (a, b)}:
        entity = check.entities[name]
        body = entity.find_component_by_type(sapien.render.RenderBodyComponent)
        shape, = body.render_shapes
        overlay = sapien.Entity()
        overlay.name = name + "_highlight"
        visual = sapien.render.RenderBodyComponent()
        scale = shape.half_size if isinstance(shape, sapien.render.RenderShapeBox) else shape.scale
        for part in shape.parts:
            mesh = sapien.render.RenderShapeTriangleMesh(
                part.vertices * scale, part.triangles, part.get_vertex_normal(), part.get_vertex_uv(), red)
            visual.attach(mesh)
        visual.visibility = .55
        overlay.add_component(visual)
        overlay.set_pose(entity.get_pose() * shape.local_pose)
        scene.add_entity(overlay)
        body.visibility = 0
    for _, _, _, points in reports:
        for i, point in enumerate(points):
            marker = scene.create_actor_builder()
            marker.add_sphere_visual(radius=.005 if i == 0 else .0015, material=yellow)
            marker.set_initial_pose(sapien.Pose(point))
            marker.build_static(name="contact_marker")


def make_viewer(scene, cameras, view):
    from scripts.ws20.ws20_frames import CameraViews
    from sapien.utils import Viewer
    from sapien.utils.viewer.control_window import ControlWindow

    class ObservationControls(ControlWindow):
        def get_ui_windows(self):
            return self.diagnostics

        def after_render(self):
            super().after_render()
            for key, preset in enumerate(VIEWS, 1):
                if self.window.key_press(str(key)):
                    set_view(self.viewer, preset)
            if self.window.key_press("p"):
                self.viewer.paused = not self.viewer.paused

    controls = ObservationControls()
    controls.diagnostics = []
    controls.move_speed = .01
    controls.scroll_speed = .04
    sidebar = CameraViews(cameras, external_capture=True)
    viewer = Viewer(resolutions=(1920, 1080), plugins=[controls, sidebar])
    viewer.set_scene(scene)
    controls.show_camera_linesets = False
    set_view(viewer, view)
    print("观察视角：1 斜俯视 / 2 正面 / 3 抓取近景 / 4 左侧 / 5 右侧 / P 暂停或继续")
    return viewer


def observe(task):
    sync_fingers(task.scene, task.robot)
    task.scene.update_render()
    images = []
    for name in STREAMS:
        cam = task.cameras[name]
        cam.take_picture()
        rgb = cam.get_picture("Color")[:, :, :3]
        if not np.isfinite(rgb).all() or np.ptp(rgb) < 1e-5:
            raise ValueError(f"无效图像 {name}")
        rgb = (rgb.clip(0, 1)*255).astype(np.uint8)
        decoded = decode_image_bit(encode_image_bit(rgb))
        images.append(cv2.resize(decoded, SIZE, interpolation=cv2.INTER_AREA))
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)[None].float().cuda()/255


def ensemble(history):
    # Align overlapping chunks to the next observation, newest prediction first.
    return np.mean([chunk[i] for i, chunk in enumerate(reversed(history))], axis=0)


class LiftMeshCheck(MeshCheck):
    """只在 DP 上提时，复查本臂刚性手指与对应接插件的轻微相交。"""

    def prepare_lift(self, diag, drivers, tolerance_mm):
        self.tolerance_mm = tolerance_mm
        # 观察最近 0.2 s 的上提趋势，避免单帧小幅回落导致判据反复切换。
        if not hasattr(self, "heights"):
            self.heights = {side: deque(maxlen=round(.2 * SIM_FPS) + 1) for side in drivers}
        self.lifting = set()
        for side, driver in drivers.items():
            heights = self.heights[side]
            if driver.q <= .002:
                heights.clear()
                continue
            z = diag.tcp(side)[2, 3]
            heights.append(z)
            if z - min(heights) >= .0005 and max(heights) - z <= .0005:
                self.lifting.add(side)
        self.brushes = []

    def hit(self, a, b):
        if not super().hit(a, b):
            return False
        if (a, b) not in self.grips or not self.tolerance_mm:
            return True
        side, _, finger, _ = a.split("_")
        if side not in self.lifting:
            return True
        other = "down" if finger == "up" else "up"
        pads = self.pads.entities
        outward = pads[a + "_pad"].pose.p - pads[f"{side}_pgi_{other}_Link_pad"].pose.p
        length = np.linalg.norm(outward)
        if not np.isfinite(length) or length < 1e-6:
            return True
        # 仅临时平移 FCL 查询对象，绝不移动 PhysX 指体或工件。
        from mplib import Pose
        obj, local = self.mesh[a]
        pose = self.entities[a].get_pose() * local
        try:
            obj.set_pose(Pose(pose.p + outward / length * (self.tolerance_mm / 1000), pose.q))
            if super().hit(a, b):
                return True
        finally:
            obj.set_pose(Pose(pose.p, pose.q))
        self.brushes.append((a, b))
        return False


class GraspDiagnostics:
    """只读观测每个物理帧。接插件轴线随工件运动，TCP 漂移在世界系测量。"""

    def __init__(self, task, assignment, cfg, root, args):
        self.parts = task.parts
        self.assignment = assignment
        self.table = json.loads((ROOT / "scene.json").read_text())["table_height_world_m"]
        self.height = cfg["tcp_height_m"]
        self.tools = {s: task.robot.find_link_by_name(s + "_pgi_tool_Link") for s in assignment}
        self.prev = {s: self.tcp(s) for s in assignment}
        self.refs = {}
        self.peak = {}
        self.contact = set()
        folder = root / "grasp_diagnostics"
        folder.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.path = folder / f"seed_{args.seed}_noise_{args.sampling_seed}_{stamp}.csv"
        print("抓取诊断文件", self.path, flush=True)

    def tcp(self, side):
        return self.tools[side].entity_pose.to_transformation_matrix().astype(float)

    @staticmethod
    def angle(a, b):
        return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))

    def record(self, step, sub, pose, fingers, physics, drivers, dz, brushes, error=""):
        tick = step * CAMERA_STRIDE + sub + 1
        rows, messages = [], []
        for i, (side, name) in enumerate(self.assignment.items()):
            tcp = self.tcp(side)
            obj = self.parts.clips[name].connector.pose.to_transformation_matrix().astype(float)
            axis = obj[:3, 2] / np.linalg.norm(obj[:3, 2])
            pads = self.parts.pads.entities
            center = np.mean([pads[f"{side}_pgi_{j}_Link_pad"].pose.p.astype(float)
                              for j in ("up", "down")], axis=0)
            delta = center - obj[:3, 3]
            radial = (delta - axis * (delta @ axis)) * 1000
            tilt = self.angle(tcp[:3, 2], axis)
            # 以护套投影为腕角参考，夹爪绕轴转 180 度等价。专家允许偏转避障。
            cable = self.parts.cables[name]
            wire = cable.nodes[cable.sleeve_end] - obj[:3, 3]
            wire = wire - axis * (axis @ wire)
            x = tcp[:3, 0]
            yaw = (np.degrees(np.arctan2(axis @ np.cross(wire, x), wire @ x)) + 90) % 180 - 90
            forces = physics.normal[2*i:2*i+2]
            rigid = physics.rigid_normal[2*i:2*i+2]
            pad = forces - rigid
            travel = pose[fingers[side]]
            opening = (physics.drivers[side].cfg["zero_gap_m"] - travel.sum()) * 1000
            events = [f"上提轻擦 {a}" for a, b in brushes if a.startswith(side + "_")]
            if max(rigid) > .01:
                events.append("刚性指体受力")
            if side not in self.contact and max(forces) > .01:
                self.contact.add(side)
                events.append("首次接触")
            if side in self.refs and (drivers[side].q <= .001 or dz[i] > .005):
                events.append("结束跟踪")
            if side not in self.refs and drivers[side].q > .002 and dz[i] <= .005:
                self.refs[side] = self.prev[side]
                self.peak[side] = 0.
                events.append("开始闭合")
            self.prev[side] = tcp
            drift = np.full(3, np.nan)
            rot = peak = np.nan
            if side in self.refs:
                ref = self.refs[side]
                drift = (tcp[:3, 3] - ref[:3, 3]) * 1000
                rot = np.degrees(Rotation.from_matrix(ref[:3, :3].T @ tcp[:3, :3]).magnitude())
                peak = self.peak[side] = max(self.peak[side], np.linalg.norm(drift[:2]))
                if "结束跟踪" in events:
                    del self.refs[side]
            height = (tcp[2, 3] - self.table) * 1000
            distance = np.linalg.norm(radial)
            rows.append(dict(step=step+1, substep=sub+1, time_s=tick/SIM_FPS, side=side, part=name,
                             event="|".join(events), stop_reason=error, center_axis_mm=distance,
                             radial_x_mm=radial[0], radial_y_mm=radial[1], radial_z_mm=radial[2],
                             tcp_height_mm=height, height_minus_nominal_mm=height-self.height*1000,
                             tilt_deg=tilt, yaw_vs_sleeve_deg=yaw if np.linalg.norm(wire)>1e-8 else np.nan,
                             drift_x_mm=drift[0], drift_y_mm=drift[1], drift_z_mm=drift[2],
                             drift_xy_mm=np.linalg.norm(drift[:2]), peak_xy_mm=peak, drift_deg=rot,
                             opening_mm=opening, up_N=forces[0], down_N=forces[1],
                             rigid_up_N=rigid[0], rigid_down_N=rigid[1], pad_up_N=pad[0], pad_down_N=pad[1],
                             lift_mm=dz[i]*1000))
            if events or error or (side in self.refs and tick % 6 == 0):
                drift_text = (f"漂移 XYZ {drift.round(2)} mm，横向峰值 {peak:.2f} mm，转动 {rot:.2f}°"
                              if np.isfinite(peak) else "尚无闭合漂移基准")
                messages.append(f"[{step+1}.{sub+1} {side} {name}] {' '.join(events)} "
                                f"偏心 {distance:.2f} mm，TCP高度 {height:.2f} mm，倾角 {tilt:.2f}°，"
                                f"{drift_text}，开度 {opening:.2f} mm，双指 {forces.round(2)} N，指体 {rigid.round(2)} N")
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerows(rows)
        for msg in messages:
            print(msg, flush=True)
        return rows


@torch.inference_mode()
def run(args):
    train = importlib.import_module("03_train_ws20")
    data = train.data
    root = args.checkpoint
    cfg = json.loads((root/"run.json").read_text())
    expected = dict(fields=data.FIELDS, cameras=data.CAMERAS, fps=FPS, image_size=list(SIZE),
                    horizon=data.HORIZON, obs_steps=data.OBS, action_steps=6, diffusion_steps=100)
    if (any(cfg[k] != v for k, v in expected.items()) or SIM_FPS != FPS*CAMERA_STRIDE
            or list(STREAMS.values()) != list(data.CAMERAS.values())):
        raise ValueError("训练配置与 WS20 环境不匹配")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    policy = train.build_policy()
    policy.load_state_dict(torch.load(root/"policy_best.pt", map_location="cpu", weights_only=True))
    policy.cuda().eval()
    torch.manual_seed(args.sampling_seed)
    observations = deque(maxlen=data.OBS)
    history = deque(maxlen=1 if args.first_only else cfg["action_steps"])

    def predict(images, state, **feedback):
        frame = {key: images[i] for i, key in enumerate(data.CAMERAS)}
        frame["agent_pos"] = torch.from_numpy(state.reshape(14)).cuda()
        observations.append(frame)
        while len(observations) < data.OBS:
            observations.appendleft(frame)
        obs = {key: torch.stack([o[key] for o in observations])[None] for key in frame}
        chunk = policy.predict_action(obs)["action"][0].cpu().numpy()
        if chunk.shape != (cfg["action_steps"], 14) or not np.isfinite(chunk).all():
            raise ValueError("DP 输出异常")
        history.append(chunk)
        return ensemble(history).reshape(2, 7)

    return run_simulation(args, predict, f"DP 融合窗口 {history.maxlen}")


@torch.inference_mode()
def run_simulation(args, predict, label):
    """仿真只负责观测、执行和碰撞检查。策略回调返回双臂动作或任务完成。"""
    root = args.checkpoint
    sapien.render.set_msaa(4)
    task = ws20_grasp()
    task.setup_demo(seed=args.seed)
    style_preview(task.scene)
    robot, parts = task.robot, task.parts
    names = [j.name for j in robot.active_joints]
    joints = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
    arms = np.array([[names.index(arm+"_robot"+j+"_joint") for j in joints]
                     for arm in ("ur3", "ur3e")])
    ws = json.loads((ROOT/"ws20.json").read_text())
    # 闭环仿真允许线缆推挤至 5 mm，专家采集仍使用原配置。
    ws["grasp_preview"]["light_deflection_m"] = 0.005
    grip = ws["grasp_preview"]["gripper"]
    assignment = {ws[k]["arm"]: k for k in ("plug", "socket")}
    sides = ("left", "right")
    fingers = {s: [names.index(s+"_pgi_"+j+"_joint") for j in ("up", "down")] for s in sides}
    ids = [j for s in assignment for j in fingers[s]]
    home = robot.qpos.copy()
    check = LiftMeshCheck(robot, parts, assignment, STAGES, SIM_FPS)
    print(f"上提指体外移复查容差 {args.lift_tolerance_mm:.2f} mm")
    drivers = {}
    parts.pads.sync(np.zeros(4))
    physics = Physics(parts, assignment, drivers, ws, SIM_FPS, rigid_fingers=True)
    for _ in range(6):
        physics.advance(False)
    initial = np.array([parts.clips[k].connector.pose.p[2] for k in assignment.values()])
    diag = GraspDiagnostics(task, assignment, ws["grasp_preview"], root, args)
    viewer = None if args.headless else make_viewer(task.scene, task.cameras, args.view)
    print(f"WS20 {label} seed={args.seed}, 采样种子 {args.sampling_seed}, 仿真频率 {FPS} Hz")
    for step in range(args.steps):
        if viewer and viewer.closed:
            return
        q = robot.qpos.copy()
        state = np.stack([np.r_[q[arms[i]], (.048-q[fingers[s]].sum())/.080]
                          for i, s in enumerate(sides)]).astype(np.float32)
        images = observe(task)[0]
        if viewer:
            viewer.render()
        action = predict(images, state, diag=diag, physics=physics, initial=initial,
                         home=home[arms], step=step, cameras=tuple(STREAMS.values()))
        if action is None:
            print("双臂已带件回位，阶段任务完成。")
            return 0
        if action.shape != (2, 7) or not np.isfinite(action).all():
            raise ValueError("双臂动作异常")
        for i, side in enumerate(sides):
            # The policy predicts feedback opening. Approximate it with a bounded position drive.
            cmd = dict(grip["command"])
            cmd["position"] = round(float(action[i, 6].clip(0, 1))*1000)
            drivers[side].grasp_gripper(**cmd)
        target = np.clip(action[:, :6], robot.qlimits[arms, 0], robot.qlimits[arms, 1])
        for sub in range(CAMERA_STRIDE):
            previous = {c: (c.nodes, c.velocity, c.tangents, c.bends) for c in parts.cables.values()}
            pose = q.copy()
            pose[arms] += (target-q[arms]) * ((sub+1)/CAMERA_STRIDE)
            pose[ids] = 0
            robot.set_qpos(pose)
            parts.pads.sync(np.zeros(4))
            pose[ids] = physics.advance(True)
            robot.set_qpos(pose)
            parts.pads.sync(np.zeros(4))
            parts.update_cables(1/SIM_FPS)
            dz = np.array([parts.clips[k].connector.pose.p[2] for k in assignment.values()])-initial
            # Contact rules follow observed motion only, never a recorded phase clock.
            closing = max(drivers[s].q for s in sides) > .002
            stage = 4 if dz.min() > .005 else (3 if closing else 1)
            if dz.min() > .045 and all(max(p.angle for p in c.posts) < 1e-5 for c in parts.clips.values()):
                stage = 5
            check.prepare_lift(diag, drivers, args.lift_tolerance_mm)
            try:
                check.verify(stage, ws["grasp_preview"], previous)
            except ValueError as error:
                print(f"第 {step+1} 步停止，碰撞检查未通过：{error}")
                frozen = diag.record(step, sub, pose, fingers, physics, drivers, dz, check.brushes, str(error))
                reports = collision_report(check)
                if viewer and not viewer.closed:
                    from sapien import internal_renderer as ui
                    panel = ui.UIWindow().Label("Collision").Pos(12, 12).Size(560, 240)
                    for a, b, metric, points in reports:
                        panel.append(ui.UIDisplayText().Text(f"{a} / {b}"),
                                     ui.UIDisplayText().Text(metric))
                        if points:
                            xyz = np.round(points[0]*1000, 2)
                            panel.append(ui.UIDisplayText().Text(f"Contact XYZ (world mm): {xyz}"))
                    for row in frozen:
                        panel.append(ui.UIDisplayText().Text(
                            f"{row['side']}  offset {row['center_axis_mm']:.2f} mm  "
                            f"tilt {row['tilt_deg']:.2f} deg  TCP Z {row['tcp_height_mm']:.2f} mm"))
                        if np.isfinite(row["drift_xy_mm"]):
                            panel.append(ui.UIDisplayText().Text(
                                f"  TCP drift XY {row['drift_xy_mm']:.2f} mm  "
                                f"Z {row['drift_z_mm']:+.2f} mm  rotation {row['drift_deg']:.2f} deg"))
                    viewer.plugins[0].diagnostics = [panel]
                    # 失败发生在物理子步，刷新主视图和三路相机，禁止继续执行动作。
                    sync_fingers(task.scene, robot)
                    task.scene.update_render()
                    for name in STREAMS:
                        task.cameras[name].take_picture()
                    highlight_collision(task.scene, check, reports)
                    task.scene.update_render()
                    print("已冻结碰撞现场，按 1～5 切换视角，按 P 或关闭窗口结束本次测试。")
                    viewer.notify_render_update()
                    viewer.paused = True
                    viewer.render()
                return 1
            diag.record(step, sub, pose, fingers, physics, drivers, dz, check.brushes)
        if (step+1) % FPS == 0 or step+1 == args.steps:
            print(f"{(step+1)/FPS:.2f}s 工件抬升 mm {(dz*1000).round(1)} "
                  f"四指接触力 N {physics.normal.round(2)} "
                  f"距初始臂姿最大角差 ° {np.degrees(abs(pose[arms]-home[arms])).max():.2f}")
    print("仿真步数已用完，未自动判定抓取成功。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--sampling-seed", type=int, default=0, help="扩散采样随机种子")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--view", choices=VIEWS, default="overview", help="初始观察视角")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--first-only", action="store_true", help="仅执行每次预测的第一帧")
    parser.add_argument("--lift-tolerance-mm", type=float, default=0.5,
                        help="上提时刚性指体沿张开方向的复查距离，单位 mm，0 恢复严格检查")
    args = parser.parse_args()
    if not 0 <= args.lift_tolerance_mm <= 1.7:
        parser.error("上提复查距离应在 0 至胶垫厚度 1.7 mm 之间")
    if args.steps < 1:
        parser.error("--steps must be positive")
    raise SystemExit(run(args))
