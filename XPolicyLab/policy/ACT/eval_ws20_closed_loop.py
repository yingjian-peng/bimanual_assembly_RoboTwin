"""WS20 ACT simulation only. No expert trajectory, recorded observations or hardware."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import pickle
import sys

import cv2
import numpy as np
import sapien
import torch

from train_ws20 import ACTPolicy, CAMERAS, FIELDS, SIZE, FPS, set_seed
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
    from scipy.spatial.transform import Rotation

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


@torch.inference_mode()
def run(args):
    root = args.checkpoint
    cfg = json.loads((root/"run.json").read_text())
    model = cfg["model"]
    if (cfg["task"] != "ws20_grasp" or cfg["fields"] != FIELDS or
            model["camera_names"] != list(STREAMS.values()) or cfg["fps"] != FPS
            or cfg["image_size"] != list(SIZE) or SIM_FPS != FPS*CAMERA_STRIDE):
        raise ValueError("训练配置与 WS20 环境不匹配")
    with (root/"dataset_stats.pkl").open("rb") as f:
        stats = pickle.load(f)
    os.environ["ACT_ACTION_DIM"] = "14"
    set_seed(cfg["seed"])
    policy = ACTPolicy(model, model_cfg=argparse.Namespace(**model))
    policy.load_state_dict(torch.load(root/"policy_best.ckpt", map_location="cpu", weights_only=True))
    policy.cuda().eval()
    history = deque(maxlen=model["chunk_size"] if not args.first_only else 1)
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
    # 仅 ACT 闭环仿真允许线缆推挤至 5 mm，专家采集仍使用原配置。
    ws["grasp_preview"]["light_deflection_m"] = 0.005
    grip = ws["grasp_preview"]["gripper"]
    assignment = {ws[k]["arm"]: k for k in ("plug", "socket")}
    sides = ("left", "right")
    fingers = {s: [names.index(s+"_pgi_"+j+"_joint") for j in ("up", "down")] for s in sides}
    ids = [j for s in assignment for j in fingers[s]]
    home = robot.qpos.copy()
    check = MeshCheck(robot, parts, assignment, STAGES, SIM_FPS)
    drivers = {}
    parts.pads.sync(np.zeros(4))
    physics = Physics(parts, assignment, drivers, ws, SIM_FPS)
    for _ in range(6):
        physics.advance(False)
    initial = np.array([parts.clips[k].connector.pose.p[2] for k in assignment.values()])
    viewer = None if args.headless else make_viewer(task.scene, task.cameras, args.view)
    print(f"WS20 ACT seed={args.seed}, 频率 {FPS} Hz, 融合窗口 {history.maxlen}")
    for step in range(args.steps):
        if viewer and viewer.closed:
            return
        q = robot.qpos.copy()
        state = np.stack([np.r_[q[arms[i]], (.048-q[fingers[s]].sum())/.080]
                          for i, s in enumerate(sides)]).astype(np.float32)
        x = (state.reshape(1, 14)-stats["qpos_mean"])/stats["qpos_std"]
        images = observe(task)
        if viewer:
            viewer.render()
        chunk = policy(torch.from_numpy(x).cuda(), images)[0].cpu().numpy()
        if chunk.shape != (model["chunk_size"], 14) or not np.isfinite(chunk).all():
            raise ValueError("ACT 输出异常")
        history.append(chunk*stats["action_std"]+stats["action_mean"])
        action = ensemble(history).reshape(2, 7)
        for i, side in enumerate(sides):
            # ACT predicts feedback opening. Approximate it with a bounded position drive.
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
            try:
                check.verify(stage, ws["grasp_preview"], previous)
            except ValueError as error:
                print(f"第 {step+1} 步停止，碰撞检查未通过：{error}")
                reports = collision_report(check)
                if viewer and not viewer.closed:
                    from sapien import internal_renderer as ui
                    panel = ui.UIWindow().Label("Collision").Pos(12, 12).Size(480, 148)
                    for a, b, metric, points in reports:
                        panel.append(ui.UIDisplayText().Text(f"{a} / {b}"),
                                     ui.UIDisplayText().Text(metric))
                        if points:
                            xyz = np.round(points[0]*1000, 2)
                            panel.append(ui.UIDisplayText().Text(f"Contact XYZ (world mm): {xyz}"))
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
        if (step+1) % FPS == 0 or step+1 == args.steps:
            print(f"{(step+1)/FPS:.2f}s 工件抬升 mm {(dz*1000).round(1)} "
                  f"四指接触力 N {physics.normal.round(2)} "
                  f"距初始臂姿最大角差 ° {np.degrees(abs(pose[arms]-home[arms])).max():.2f}")
    print("仿真步数已用完，未自动判定抓取成功。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--view", choices=VIEWS, default="overview", help="初始观察视角")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--first-only", action="store_true", help="仅执行每次预测的第一帧")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    raise SystemExit(run(args))
