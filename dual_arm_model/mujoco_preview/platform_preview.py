"""Static full-platform inspection using the original CAD assembly frames."""
import argparse
from math import radians, tan
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
from preview import MODULES, build, launch_preview, D435, HEAD_POSE, WRIST_POSE


# RealSense _d435.urdf.xacro nominal extrinsics, expressed in D435_Solid.stl.
# CAD +X is ROS camera-link +Y, +Y is up, +Z points out of the lens.
D435_DEPTH_CAD = (0.0175, 0.0, -(0.0042 + 0.0001))
D435_RGB_CAD = (D435_DEPTH_CAD[0] + 0.015, 0.0, D435_DEPTH_CAD[2])


def add_environment(scene):
    """Visual scenery only. The desk feet rest at world z=0."""
    visual = scene.find("visual")
    visual.find("headlight").attrib.update(
        ambient="0.30 0.32 0.36", diffuse="0.33 0.33 0.33", specular="0.12 0.12 0.12")
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(visual, "map", haze="0.08", shadowclip="3.5")
    ET.SubElement(visual, "rgba", haze="0.63 0.81 0.94 1")

    asset = scene.find("asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient",
                  rgb1="0.04 0.41 0.73", rgb2="0.96 1 1", width="512", height="3072")
    ET.SubElement(asset, "texture", name="tiles", type="2d", builtin="checker",
                  rgb1="0.38 0.43 0.48", rgb2="0.41 0.46 0.51", width="512", height="512")
    ET.SubElement(asset, "material", name="floor", texture="tiles", texuniform="true",
                  texrepeat="1 1", specular="0.05", shininess="0.2")

    world = scene.find("worldbody")
    ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 0.1",
                  material="floor", contype="0", conaffinity="0")
    ET.SubElement(world, "light", name="key", directional="true", pos="2.15 -1.73 4.1",
                  dir="-0.64 0.42 -1", diffuse="0.65 0.60 0.52", specular="0.30 0.30 0.28")
    ET.SubElement(world, "light", name="fill", directional="true", pos="2 1 3",
                  dir="0.9 0.3 -0.7", diffuse="0.36 0.37 0.40", specular="0.10 0.12 0.16",
                  castshadow="false")


def assemble(scene, files):
    add_environment(scene)
    # MuJoCo scales the displayed frustum by the model mean size, not sensor range.
    scene.find("visual/scale").set("frustum", "5.8")
    scene.find("visual/rgba").set("frustum", "0.12 0.92 1 0.05")
    scene.set("model", "UR3 + UR3e | Dual PGI | 3 D435")
    scene.find("statistic").attrib.update(center="0 -0.32 0.66", extent="1.54")
    scene.find("visual/global").attrib.update(azimuth="70", elevation="-10", offwidth="1440", offheight="1080")
    asset = scene.find("asset")
    world = scene.find("worldbody")

    def part(body, path, color, **pose):
        key = path.replace("/", "_")
        if key + ".stl" not in files:
            files[key + ".stl"] = (MODULES / (path + ".stl")).read_bytes()
            ET.SubElement(asset, "mesh", name=key, file=key + ".stl")
        ET.SubElement(body, "geom", type="mesh", mesh=key, rgba=color + " 1",
                      contype="0", conaffinity="0", **pose)

    dark = "0.17 0.21 0.25"
    silver = "0.68 0.74 0.79"
    blue = "0.18 0.45 0.65"
    desk = world.find(".//body[@name='base_desk_link']")
    head = ET.SubElement(desk, "body", name="head")
    for piece in ("post", "beam", "bracket"):
        part(head, "camera_stand/" + piece, blue if piece == "bracket" else silver)
    files[D435.name] = D435.read_bytes()
    ET.SubElement(asset, "mesh", name="official_d435", file=D435.name)

    def camera(parent, label, pose):
        body = ET.SubElement(parent, "body", name=label+"_d435", **pose)
        ET.SubElement(body, "geom", type="mesh", mesh="official_d435", rgba=dark+" 1",
                      contype="0", conaffinity="0")

        # MuJoCo right, up, back correspond to CAD -X, +Y, -Z.
        # Nominal RGB and depth axes are parallel until per-device calibration.
        width, height = (2 * tan(radians(angle / 2)) for angle in (69, 42))
        ET.SubElement(body, "camera", name=label + "_rgb",
                      pos=" ".join(map(str, D435_RGB_CAD)), quat="0 0 1 0",
                      resolution="1280 720", sensorsize=f"{width} {height}", focal="1 1")

    camera(head, "head", HEAD_POSE)
    for side, arm in (("left", "ur3"), ("right", "ur3e")):
        tool = world.find(f".//body[@name='{arm}_robottool0']")
        # CAD +X points along tool +Z. Rear face of mounting plate is X=-11.5 mm.
        wrist = ET.SubElement(tool, "body", name=side+"_wrist", pos="0 0 0.0115",
                              euler="0 -1.5707963267948966 0")
        for piece, color in (("pgi_base", silver), ("finger_1", dark), ("finger_2", dark),
                             ("wrist_bracket", blue)):
            part(wrist, "wrist_camera/pgi_v2/" + piece, color)
        camera(wrist, side, WRIST_POSE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, help="write a PNG instead of launching GUI")
    parser.add_argument("--zero", action="store_true")
    args = parser.parse_args()
    model, data = build("dual", decorate=assemble, zero=args.zero)
    print(model.ngeom, "geoms")
    if args.render:
        import struct, zlib
        def chunk(tag, value):
            return struct.pack(">I", len(value))+tag+value+struct.pack(">I", zlib.crc32(tag+value))
        with mujoco.Renderer(model, 900, 1200) as renderer:
            options = mujoco.MjvOption()
            options.frame = mujoco.mjtFrame.mjFRAME_SITE
            options.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = True
            renderer.update_scene(data, scene_option=options)
            rgb = renderer.render()
            rows = b"".join(b"\0"+row.tobytes() for row in rgb)
            args.render.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", struct.pack(">2I5B",1200,900,8,2,0,0,0))
                                   +chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b""))
    else:
        launch_preview(model, data)
