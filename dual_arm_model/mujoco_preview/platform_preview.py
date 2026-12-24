"""Static full-platform inspection using the original CAD assembly frames."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
from preview import MODULES, build, D435, HEAD_POSE, WRIST_POSE


def assemble(scene, files):
    scene.set("model", "UR3 + UR3e | Dual PGI | 3 D435")
    scene.find("statistic").set("center", "0 -0.32 0.75")
    scene.find("visual/global").attrib.update(azimuth="65", elevation="-26", offwidth="1440", offheight="1080")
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
            renderer.update_scene(data)
            rgb = renderer.render()
            rows = b"".join(b"\0"+row.tobytes() for row in rgb)
            args.render.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", struct.pack(">2I5B",1200,900,8,2,0,0,0))
                                   +chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b""))
    else:
        import mujoco.viewer
        mujoco.viewer.launch(model, data)
