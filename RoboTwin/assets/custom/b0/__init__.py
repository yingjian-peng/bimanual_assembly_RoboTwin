"""在空的 SAPIEN 场景中加载 B0 整机和 WS20 弹性支撑座。"""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from .collision import build_robot, sync_fingers, use_triangle_mesh


def _pose(xyz, rpy):
    quat = Rotation.from_euler("xyz", rpy).as_quat()
    return sapien.Pose(xyz, np.roll(quat, 1))


def _mount_rgb(scene, links, urdf, rgb, wrist_resolution):
    hfov, vfov = np.deg2rad(rgb["fov_deg"])
    # SAPIEN 前、左、上分别对应 D435 外壳 CAD 的 +Z、+X、+Y。
    optical = sapien.Pose(rgb["origin_in_cad_m"], [0.5, -0.5, -0.5, -0.5])
    cameras = {}
    for name, link in rgb["mounts"].items():
        width, height = wrist_resolution if name in ("left_camera", "right_camera") else rgb["resolution"]
        # 头部相机的外壳在 link 内还有平移和翻转。
        origin = urdf.find(f"./link[@name='{link}']/visual/origin")
        cad = _pose(*(np.fromstring(origin.attrib[k], sep=" ") for k in ("xyz", "rpy")))
        camera = scene.add_mounted_camera(
            name, links[link].entity, cad * optical, width, height, vfov, 0.01, 3.0
        )
        camera.set_fovx(hfov, compute_y=False)
        cameras[name] = camera
    return cameras


def _add_environment(scene, cfg, light_seed):
    wall = cfg["wall"]
    builder = scene.create_actor_builder()
    cloth = sapien.render.RenderMaterial(base_color=[*wall["color"], 1.0], roughness=1.0, specular=0.0)
    builder.add_box_visual(half_size=wall["half_size_m"], material=cloth)
    builder.set_initial_pose(sapien.Pose(wall["center_m"]))
    builder.build_static(name="wall")

    light = cfg["lighting"]
    ambient = np.array(light["ambient"])
    color = np.array(light["color"])
    direction = light["direction"]
    if light_seed is not None:
        # 每个场景只采样一次，三路相机共用光照，不影响任务随机数。
        rng = np.random.default_rng(light_seed)
        tint = rng.uniform(*light["tint_range"])
        balance = np.array([1 + tint, 1, 1 - tint])
        ambient *= balance * rng.uniform(*light["brightness_range"])
        color *= balance * rng.uniform(*light["brightness_range"])
        angle = rng.uniform(*light["azimuth_range_deg"])
        direction = Rotation.from_euler("z", angle, degrees=True).apply(direction)
    scene.set_ambient_light(ambient)
    # 将阴影贴图集中在工作台附近，保留夹指与接插件的小尺度阴影。
    scene.add_directional_light(direction, color, shadow=True, position=[0, -0.2, 1],
                                shadow_scale=1.5, shadow_map_size=4096)
    scene.add_directional_light(light["fill_direction"], light["fill_color"], shadow=False)
    scene.add_directional_light([-1, -0.6, -0.65], [1.10, 1.14, 1.19], shadow=False)


def load_b0(scene, *, light_seed=None, cable_seed=None):
    config_path = Path(__file__).with_name("scene.json")
    cfg = json.loads(config_path.read_text())
    _add_environment(scene, cfg, light_seed)
    root = (config_path.parent / cfg["model_dir"]).resolve()
    initial = json.loads((root / cfg["initial_pose"]).read_text())
    urdf = root / cfg["urdf"]
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    ws20 = json.loads(config_path.with_name("ws20.json").read_text())
    offset = ws20["contact_offset_m"]
    material = ws20["holder_material"]
    abs_material = sapien.physx.PhysxMaterial(
        material["static_friction"], material["dynamic_friction"], material["restitution"])
    # Support loading the standalone scene directly from the RoboTwin directory.
    if str(root.parent) not in sys.path:
        sys.path.append(str(root.parent))
    from dual_arm_model.materials.sapien_adapter import apply_robot_materials
    robot = build_robot(scene, loader, urdf, offset)
    apply_robot_materials(robot)
    # SAPIEN 按树层次交错排列左右关节。两侧手指均取 CAD 零位。
    joints = dict(initial["joints"])
    for side in ("left", "right"):
        for finger in ("up", "down"):
            joints[f"{side}_pgi_{finger}_joint"] = 0.0
    robot.set_qpos([joints[j.name] for j in robot.active_joints])
    sync_fingers(scene, robot)
    links = {link.name: link for link in robot.links}
    rgb = json.loads((root / cfg["rgb_config"]).read_text(encoding="utf-8"))
    cameras = _mount_rgb(scene, links, ElementTree.parse(urdf), rgb,
                         rgb.get("wrist_resolution", rgb["resolution"]))

    platform = platform_frame(robot)
    from .clips import Clip, WS20Parts
    from .cable import Cable
    parts = WS20Parts()
    from .collision import FingerPads
    pad_path = root / ws20["grasp_preview"]["pad"]["geometry"]
    parts.pads = FingerPads(scene, robot, json.loads(pad_path.read_text(encoding="utf-8")))
    rng = np.random.default_rng(cable_seed)
    parts.yaw_deg = {}
    for name, spec in cfg["ws20"].items():
        folder = root / spec["folder"]
        holder = _part_builder(loader, folder / "holder.urdf", abs_material)
        connector = _part_builder(loader, folder / "connector.urdf")
        # 座底位于台面。两份 STL 共享装配原点，从 URDF 网格变换恢复相对位置。
        x, y, _ = platform[:3, 3] + platform[:3, :2] @ spec["platform_xy_m"]
        base = sapien.Pose([x, y, cfg["table_height_world_m"]], sapien.Pose(platform.astype(np.float32)).q)
        cad = base * holder.visual_records[0].pose
        pose = cad * connector.visual_records[0].pose.inv()
        direction = np.asarray(spec["wire_direction"])
        yaw = rng.uniform(0, 2*np.pi)
        parts.yaw_deg[name] = float(np.degrees(yaw))
        turn = Rotation.from_euler("z", yaw)
        pose = sapien.Pose(pose.p, np.roll((turn * Rotation.from_quat(np.roll(pose.q, -1))).as_quat(), 1))
        direction = turn.as_matrix()[:2, :2] @ direction
        print(f"{name} 绕平台 Z 轴 {np.degrees(yaw):.2f}°")
        cable = Cable(scene, connector, pose, ws20["cable"], offset,
                      cfg["table_height_world_m"], platform[:3, :2] @ direction)
        parts.cables[name] = cable
        entity = cable.head
        clip = Clip(scene, holder, base, entity, ws20[name]["holder"]["clip"], offset)
        parts.clips[name] = clip
        parts[holder.name] = clip.base
        parts[connector.name] = entity
    return robot, cameras, parts


def _part_builder(loader, path, material=None):
    """加载独立单连杆 URDF，三角网格碰撞保留座孔和接插件内腔。"""
    _, (builder,), _ = loader.parse(str(path))
    use_triangle_mesh(builder, material)
    return builder


def platform_frame(robot):
    return robot.find_link_by_name("platform_frame").entity_pose.to_transformation_matrix()


def frame_groups(robot, parts):
    """三组坐标系，以世界系下的 4×4 齐次变换表示，平移单位为米。"""
    platform = {"platform": platform_frame(robot)}
    for side in ("left", "right"):
        tool = robot.find_link_by_name(f"{side}_pgi_tool_Link")
        platform[f"{side}_tcp"] = tool.entity_pose.to_transformation_matrix()

    holders, connectors = {}, {}
    for name in ("plug", "socket"):
        holders[name + "_holder"] = parts[f"ws20_{name}_holder"].get_pose().to_transformation_matrix()
        connectors[name] = parts[f"ws20_{name}_connector"].get_pose().to_transformation_matrix()
    return {"platform": platform, "holders": holders, "connectors": connectors}
