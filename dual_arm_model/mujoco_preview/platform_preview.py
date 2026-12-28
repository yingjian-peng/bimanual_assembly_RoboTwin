"""Static full-platform inspection from the shared robot URDF."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
from preview import ROOT, build, launch_preview, numbers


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


def assemble_with_pads(scene, files):
    """Uncompressed pads, with preview slider travel ending at first contact."""
    assemble(scene, files)
    pad = json.loads((ROOT / "pgi_pad.json").read_text(encoding="utf-8"))
    t = pad["thickness_m"]
    x, y, z = pad["finger_surface_center_m"]
    half = numbers([t / 2, pad["length_m"] / 2, pad["width_m"] / 2])
    for side in ("left", "right"):
        for finger, sign in (("up", 1), ("down", -1)):
            link = f"{side}_pgi_{finger}_Link"
            body = scene.find(f".//body[@name='{link}']")
            ET.SubElement(body, "geom", name=link+"_pad", type="box", size=half,
                          pos=numbers([x-t/2, sign*y, sign*z]), rgba="0.115 0.115 0.125 1",
                          contype="0", conaffinity="0", mass="0")
            slide = body.find("joint")
            lo, hi = map(float, slide.get("range").split())
            slide.set("range", numbers([lo, hi-t]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, help="write a PNG instead of launching GUI")
    parser.add_argument("--zero", action="store_true")
    parser.add_argument("--pads", action="store_true", help="preview uncompressed PGI rubber pads")
    args = parser.parse_args()
    model, data = build("dual", decorate=assemble_with_pads if args.pads else assemble, zero=args.zero)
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
