"""Inspect static modules or the mounted arms in MuJoCo."""
import argparse
import sys
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from dae_visual import visual_parts

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from dual_arm_model.wrist_finish import ATLAS, FINISH, obj_bytes

MODULES = ROOT / "modules"
D435 = MODULES / "d435" / "D435_Solid.stl"
CHAINS = {"ur3": "ur3_robotbase_link", "ur3e": "ur3e_robotbase_link",
          "pgi": "right_pgi_base_link", "platform": "base_desk_link"}
PARTS = {"camera_stand": ["post", "beam", "bracket"], "d435": ["d435"],
         "ws20_plug": ["connector", "holder"], "ws20_socket": ["connector", "holder"]}
VISION = {"wrist", "wrist_bracket", "wrist_d435", "wrist_pgi"}
WS20_PARTS = {f"{folder}_{part}": (folder, part)
              for folder in ("ws20_plug", "ws20_socket") for part in PARTS[folder]}
NAMES = [*CHAINS, *PARTS, *WS20_PARTS, *sorted(VISION), "head", "dual"]
COLORS = ["0.69 0.78 0.86 1", "0.16 0.49 0.72 1", "0.35 0.42 0.49 1"]


def numbers(values):
    return " ".join(map(str, values))


def include(module, child):
    if module in ("ur3", "ur3e"):
        return child.startswith(module + "_")
    if module in ("pgi", "wrist_pgi"):
        return child.startswith("right_pgi_")
    if module == "wrist":
        return child.startswith("right_")
    return child == {"head": "d435_link", "platform": "base_connector_link",
                     "wrist_bracket": "right_wrist_bracket", "wrist_d435": "right_d435_link"}[module]


def add_inertia(body, link):
    inertial = link.find("inertial")
    if inertial is None or float(inertial.find("mass").get("value")) == 0:
        return
    origin = inertial.find("origin")
    xyz = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
    rpy = origin.get("rpy", "0 0 0") if origin is not None else "0 0 0"
    # URDF inertia is in the COM frame. MJCF fullinertia uses body axes.
    quat, matrix = np.empty(4), np.empty(9)
    mujoco.mju_euler2Quat(quat, np.fromstring(rpy, sep=" "), "XYZ")
    mujoco.mju_quat2Mat(matrix, quat)
    rot = matrix.reshape(3, 3)
    tensor = inertial.find("inertia")
    xx, yy, zz, xy, xz, yz = [float(tensor.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
    inertia = rot @ [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]] @ rot.T
    ET.SubElement(body, "inertial", pos=xyz, mass=inertial.find("mass").get("value"),
                  fullinertia=numbers(inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))


def add_joint(body, constraints, joint):
    kind, key = joint.get("type"), joint.get("name")
    kind_mj = {"prismatic": "slide", "revolute": "hinge", "continuous": "hinge"}[kind]
    node = ET.SubElement(body, "joint", name=key, type=kind_mj, axis=joint.find("axis").get("xyz"))
    if kind != "continuous":
        limit = joint.find("limit")
        node.set("range", limit.get("lower") + " " + limit.get("upper"))
        node.set("limited", "true")
    mimic = joint.find("mimic")
    if mimic is not None:
        poly = [mimic.get("offset", "0"), mimic.get("multiplier", "1"), 0, 0, 0]
        ET.SubElement(constraints, "joint", joint1=key, joint2=mimic.get("joint"), polycoef=numbers(poly))


def update_preview(model, data, previous=None):
    """Apply URDF mimic positions in the kinematic viewer, which never calls mj_step."""
    for i in range(model.neq):
        if model.eq_type[i] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        follower, master = model.eq_obj1id[i], model.eq_obj2id[i]
        j, k = model.jnt_qposadr[[follower, master]]
        offset, ratio = model.eq_data[i, :2]
        # Both sliders are visible. Accept a drag on either member of the pair.
        if previous is not None and data.qpos[j] != previous[j] and data.qpos[k] == previous[k] and ratio:
            data.qpos[k] = (data.qpos[j] - offset) / ratio
        data.qpos[k] = np.clip(data.qpos[k], *model.jnt_range[master])
        data.qpos[j] = offset + ratio * data.qpos[k]
    mujoco.mj_forward(model, data)


def check_motion(model, data):
    """Exercise every arm joint and both finger sliders without moving the hardware."""
    hinge = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    slide = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)
    if (len(hinge), len(slide), model.nq, model.nv, model.neq) != (12, 4, 16, 16, 2):
        raise ValueError("Unexpected B0 joint layout")
    home = data.qpos.copy()
    for i in hinge:
        body = model.jnt_bodyid[i]
        before = data.xmat[body].copy()
        data.qpos[model.jnt_qposadr[i]] += .01
        update_preview(model, data)
        if np.allclose(before, data.xmat[body]):
            raise ValueError(model.joint(i).name)
        data.qpos[:] = home
        update_preview(model, data)
    for side in ("left", "right"):
        pair = [side + "_pgi_" + finger for finger in ("up", "down")]
        for key in pair:
            joint = model.joint(key + "_joint")
            for value in joint.range:
                before = data.xpos.copy()
                data.joint(joint.name).qpos[0] = value
                update_preview(model, data, home)
                shifts = [data.xpos[model.body(k+"_Link").id] - before[model.body(k+"_Link").id] for k in pair]
                np.testing.assert_allclose(shifts[0], -shifts[1], atol=1e-9)
                np.testing.assert_allclose(np.linalg.norm(shifts[0]), abs(value), atol=1e-9)
                data.qpos[:] = home
                update_preview(model, data)
    print("B0: 12 hinges, 4 slides, 2 coupled pairs; motion checks passed")


def launch_preview(model, data):
    """Use MuJoCo's site frame for the static platform, also toggleable in the UI."""
    import time
    import mujoco.viewer

    if not model.nsite:
        return mujoco.viewer.launch(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = model.ncam > 0
        previous = data.qpos.copy()
        while viewer.is_running():
            with viewer.lock():
                update_preview(model, data, previous)
                previous[:] = data.qpos
            viewer.sync()
            time.sleep(1 / 60)


def build(name, *, decorate=None, zero=False, bare=False):
    scene = ET.Element("mujoco", model=name)
    ET.SubElement(scene, "compiler", angle="radian", eulerseq="XYZ")
    lighting = ET.SubElement(scene, "visual")
    ET.SubElement(lighting, "headlight", ambient="0.48 0.48 0.48", diffuse="0.65 0.65 0.65")
    if name == "dual":
        ET.SubElement(scene, "statistic", center="0 -0.32 0.76", extent="1.76")
        ET.SubElement(lighting, "global", azimuth="68", elevation="-22")
    asset = ET.SubElement(scene, "asset")
    world = ET.SubElement(scene, "worldbody")
    files = {}

    def transform(node):
        origin = node.find("origin")
        if origin is None:
            return {}
        return dict(pos=origin.get("xyz", "0 0 0"), euler=origin.get("rpy", "0 0 0"))

    expected = {}

    stls = {}

    def add(parent, path, rgba=None, **pose):
        if path.suffix == ".dae":
            for i, (content, color, count) in enumerate(visual_parts(path)):
                filename = f"{path.parent.parent.name}_{path.stem}_{i}.obj"
                files[filename] = content
                expected[filename] = count
                mesh = ET.SubElement(asset, "mesh", name=filename, file=filename)
                # MuJoCo 3.2 lacks per-mesh inertia modes. These meshes are visual only.
                if hasattr(mujoco, "mjtMeshInertia"):
                    mesh.set("inertia", "shell")
                ET.SubElement(parent, "geom", type="mesh", mesh=filename, contype="0",
                              conaffinity="0", rgba=color, **pose)
            if not any(key.startswith(path.parent.parent.name + "_" + path.stem + "_") for key in expected):
                raise ValueError(f"No visual surfaces: {path}")
            return
        if path.stem in FINISH:
            key = path.stem
            if path not in stls:
                if "wrist_finish.png" not in files:
                    files["wrist_finish.png"] = ATLAS.read_bytes()
                    ET.SubElement(asset, "texture", type="2d", name="wrist", file="wrist_finish.png")
                stls[path] = key
                files[key+".obj"] = obj_bytes(key, path.read_bytes())
                ET.SubElement(asset, "mesh", name=key, file=key+".obj")
                _, _, spec, shine = FINISH[key]
                ET.SubElement(asset, "material", name=key, texture="wrist",
                              specular=str(spec), shininess=str(shine))
            ET.SubElement(parent, "geom", type="mesh", mesh=key, material=key,
                          contype="0", conaffinity="0", **pose)
            return
        if path not in stls:
            key = f"part_{len(files)}"
            stls[path] = key
            files[key + ".stl"] = path.read_bytes()
            ET.SubElement(asset, "mesh", name=key, file=key + ".stl")
        ET.SubElement(parent, "geom", type="mesh", mesh=stls[path], contype="0",
                      conaffinity="0", rgba=rgba or COLORS[(len(files)-1) % 3], **pose)

    folder = MODULES / name
    if name == "d435":
        add(world, D435, pos="0 0 0.012525")
    elif name in WS20_PARTS:
        module, part = WS20_PARTS[name]
        add(world, MODULES / module / (part + ".stl"))
    elif name in PARTS:
        for part in PARTS[name]:
            add(world, folder / (part + ".stl"))
    else:
        source = ET.parse(ROOT / "dual_pgi.urdf")
        links = {link.get("name"): link for link in source.findall("link")}
        initial = json.loads((ROOT / "pregrasp.json").read_text(encoding="utf-8"))["joints"]
        rgb = json.loads((ROOT / "d435_rgb.json").read_text(encoding="utf-8"))
        cameras = {link: key.replace("_camera", "_rgb") for key, link in rgb["mounts"].items()}
        if name == "dual":
            ET.SubElement(lighting, "scale", framelength="2.1", framewidth="0.06")
            scene.find("compiler").set("inertiafromgeom", "false")
            constraints = ET.SubElement(scene, "equality")

        def visit(parent, link, joint=None):
            pose = transform(joint) if joint is not None else {}
            body = parent if link == "world" else ET.SubElement(parent, "body", name=link, **pose)
            if name == "dual":
                add_inertia(body, links[link])
                if link == "platform_frame":
                    ET.SubElement(body, "site", name=link, size="0.0001")
                if joint is not None and joint.get("type") != "fixed":
                    add_joint(body, constraints, joint)
            for visual in links[link].findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is None:
                    raise ValueError(f"Unsupported visual: {link}")
                color = visual.find("material/color")
                add(body, ROOT / mesh.get("filename"), rgba=color.get("rgba") if color is not None else None,
                    **transform(visual))
                if name == "dual" and link in cameras:
                    cad = ET.SubElement(body, "body", **transform(visual))
                    width, height = 2 * np.tan(np.deg2rad(rgb["fov_deg"]) / 2)
                    ET.SubElement(cad, "camera", name=cameras[link], quat="0 0 1 0",
                                  pos=numbers(rgb["origin_in_cad_m"]), resolution=numbers(rgb["resolution"]),
                                  sensorsize=f"{width} {height}", focal="1 1")
            for child_joint in source.findall("joint"):
                if child_joint.find("parent").get("link") != link:
                    continue
                child = child_joint.find("child").get("link")
                if bare and link in ("ur3_robottool0", "ur3e_robottool0"):
                    continue
                if name != "dual" and not include(name, child):
                    continue
                if name != "dual" and not zero and child_joint.get("type") in ("revolute", "continuous"):
                    frame = ET.SubElement(body, "body", **transform(child_joint))
                    angle = initial[child_joint.get("name")]
                    rotated = ET.SubElement(frame, "body", axisangle=child_joint.find("axis").get("xyz")+f" {angle}")
                    visit(rotated, child)
                else:
                    visit(body, child, child_joint)

        start = "world" if name == "dual" else "base_camera_link" if name == "head" else (
            "ur3e_robottool0" if name in VISION else CHAINS[name])
        visit(world, start)
    if decorate is not None:
        decorate(scene, files)
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=files)
    for key, count in expected.items():
        if model.mesh_facenum[model.mesh(key).id] != count:
            raise ValueError(f"Lost faces in {key}")
    if not model.ngeom:
        raise ValueError(f"Empty module: {name}")
    data = mujoco.MjData(model)
    if name == "dual" and not zero:
        for i in range(model.njnt):
            joint = model.joint(i)
            if joint.type[0] == mujoco.mjtJoint.mjJNT_HINGE:
                data.joint(joint.name).qpos[0] = initial[joint.name]
    mujoco.mj_forward(model, data)
    return model, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", nargs="?", choices=NAMES, default="pgi")
    parser.add_argument("--check", action="store_true", help="load all modules without opening a window")
    parser.add_argument("--zero", action="store_true")
    args = parser.parse_args()
    if args.check:
        for name in NAMES:
            model, data = build(name)
            if name == "dual":
                check_motion(model, data)
            print(name, model.ngeom, "meshes", model.mesh_facenum.sum(), "triangles")
    else:
        model, data = build(args.module, zero=args.zero)
        launch_preview(model, data)
