"""Inspect static modules or the mounted arms in MuJoCo."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
from dae_visual import visual_parts

ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "modules"
# Official CAD front is Z=0, rear is Z=-25.05 mm. Poses are in the
# original stand and wrist assembly frames, not optical camera frames.
D435 = MODULES / "d435" / "D435_Solid.stl"
HEAD_POSE = dict(pos="0 -0.3225 0.36995", quat="0 1 0 0")
WRIST_POSE = dict(pos="0.01855 0 -0.094", quat="0.5 -0.5 0.5 -0.5")
CHAINS = {"ur3": "ur3_robotbase_link", "ur3e": "ur3e_robotbase_link",
          "pgi": "right_pgi_base_link", "platform": "base_desk_link"}
PARTS = {"camera_stand": ["post", "beam", "bracket"], "d435": ["d435"],
         "ws20_plug": ["connector", "holder"], "ws20_socket": ["connector", "holder"]}
WRIST = ["pgi_base", "finger_1", "finger_2"]
VISION = {
    "wrist": WRIST + ["wrist_bracket", "d435_wrist"],
    "wrist_bracket": ["wrist_bracket"],
    "wrist_d435": ["d435_wrist"],
    "wrist_pgi": WRIST,
}
WS20_PARTS = {f"{folder}_{part}": (folder, part)
              for folder in ("ws20_plug", "ws20_socket") for part in PARTS[folder]}
NAMES = [*CHAINS, *PARTS, *WS20_PARTS, *VISION, "head", "dual"]
COLORS = ["0.69 0.78 0.86 1", "0.16 0.49 0.72 1", "0.35 0.42 0.49 1"]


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
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 60)


def build(name, *, decorate=None, zero=False):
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

    def add(parent, path, **pose):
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
        key = f"part_{len(files)}"
        files[path.name] = path.read_bytes()
        ET.SubElement(asset, "mesh", name=key, file=path.name)
        ET.SubElement(parent, "geom", type="mesh", mesh=key, contype="0",
                      conaffinity="0", rgba=COLORS[(len(files)-1) % 3], **pose)

    folder = MODULES / name
    if name in VISION:
        for part in VISION[name]:
            if part == "d435_wrist":
                add(world, D435, **WRIST_POSE)
            else:
                add(world, MODULES / "wrist_camera" / "pgi_v2" / (part + ".stl"))
    elif name == "head":
        for part in PARTS["camera_stand"]:
            add(world, MODULES / "camera_stand" / (part + ".stl"))
        add(world, D435, **HEAD_POSE)
    elif name == "d435":
        add(world, D435, pos="0 0 0.012525")
    elif name in WS20_PARTS:
        module, part = WS20_PARTS[name]
        add(world, MODULES / module / (part + ".stl"))
    elif name in PARTS:
        for part in PARTS[name]:
            add(world, folder / (part + ".stl"))
    else:
        # Read only local placement data. Stop at the next module boundary.
        source = ET.parse(ROOT / "dual_pgi.urdf")
        links = {link.get("name"): link for link in source.findall("link")}
        prefix = {"ur3": "ur3_", "ur3e": "ur3e_", "pgi": "right_pgi_"}.get(name)

        if name in ("dual", "ur3", "ur3e"):
            config = json.loads((ROOT / "pregrasp.json").read_text(encoding="utf-8"))
            initial = config["joints"]
            if name == "dual":
                ET.SubElement(lighting, "scale", framelength="2.1", framewidth="0.06")

        def visit(parent, link, **pose):
            body = parent if link == "world" else ET.SubElement(parent, "body", name=link, **pose)
            for visual in links[link].findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is not None:
                    directory = folder / "visual" if name in ("ur3", "ur3e") else folder
                    if name == "dual":
                        directory = MODULES / "platform"
                        for arm in ("ur3", "ur3e"):
                            if link.startswith(arm + "_"):
                                directory = MODULES / arm / "visual"
                    add(body, directory / Path(mesh.get("filename")).name, **transform(visual))
            for joint in source.findall("joint"):
                if joint.find("parent").get("link") != link:
                    continue
                child = joint.find("child").get("link")
                if name == "dual":
                    if child == "platform_frame":
                        ET.SubElement(body, "site", name=child, size="0.0001",
                                      rgba="1 1 1 1", **transform(joint))
                        continue
                    if child not in ("base_desk_link", "base_connector_link") and not child.startswith(("ur3_", "ur3e_")):
                        continue
                elif not (child.startswith(prefix) if prefix else child == "base_connector_link"):
                    continue
                angle = 0
                if not zero and joint.get("type") in ("revolute", "continuous"):
                    angle = initial[joint.get("name")]
                if angle:
                    frame = ET.SubElement(body, "body", **transform(joint))
                    visit(frame, child, axisangle=joint.find("axis").get("xyz") + f" {angle}")
                else:
                    visit(body, child, **transform(joint))

        visit(world, "world" if name == "dual" else CHAINS[name])
    if decorate is not None:
        decorate(scene, files)
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=files)
    for key, count in expected.items():
        if model.mesh_facenum[model.mesh(key).id] != count:
            raise ValueError(f"Lost faces in {key}")
    if not model.ngeom:
        raise ValueError(f"Empty module: {name}")
    data = mujoco.MjData(model)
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
            print(name, model.ngeom, "meshes", model.mesh_facenum.sum(), "triangles")
    else:
        model, data = build(args.module, zero=args.zero)
        launch_preview(model, data)
