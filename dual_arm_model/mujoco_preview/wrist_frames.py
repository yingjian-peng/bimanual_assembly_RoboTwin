"""Inspect the open PGI wrist. Keys 1-4 toggle frames, T toggles transparency."""
import argparse
import json
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from preview import ROOT, build, numbers


def configure(scene, files):
    scene.set("model", "PGI + D435  |  1 Flange   2 Tip   3 Grip   4 RGB   T Transparency")
    world = scene.find("worldbody")
    # Stand the camera above the fingers for viewing. All frames rotate together.
    world.find("body").set("euler", f"0 {-np.pi/2} 0")
    ET.SubElement(scene.find("asset"), "texture", type="skybox", builtin="gradient",
                  rgb1=".04 .08 .15", rgb2=".15 .21 .29", width="256", height="1536")
    scene.find("visual/headlight").attrib.update(ambient=".32 .34 .36", diffuse=".49 .49 .49")
    ET.SubElement(world, "light", directional="true", pos="-.3 -.2 .4", dir=".3 .2 -.5",
                  diffuse=".33 .32 .31", specular=".45 .45 .45")
    ET.SubElement(world, "light", directional="true", pos=".1 .3 .2", dir="-.1 -.3 -.2",
                  diffuse=".22 .25 .29", specular=".38 .43 .52", castshadow="false")
    source = ET.parse(ROOT / "dual_pgi.urdf")
    pad = json.loads((ROOT / "pgi_pad.json").read_text())
    t = pad["thickness_m"]
    x, y, z = pad["finger_surface_center_m"]
    for body in world.iter("body"):
        name = body.get("name")
        geom = body.find("geom")
        if geom is None:
            continue
        if name == "right_pgi_tool_Link":
            body.remove(geom)  # Replace the TCP marker mesh with axes.
        elif name in ("right_pgi_up_Link", "right_pgi_down_Link"):
            sign = 1 if "up" in name else -1
            joint = name.replace("_Link", "_joint")
            limit = source.find(f"./joint[@name='{joint}']/limit")
            pos = np.fromstring(body.get("pos"), sep=" ")
            pos[1] += sign * float(limit.get("lower"))
            body.set("pos", numbers(pos))

            ET.SubElement(body, "geom", type="box", name=name+"_pad",
                          size=numbers([t/2, pad["length_m"]/2, pad["width_m"]/2]),
                          pos=numbers([x-t/2, sign*y, sign*z]), rgba=".105 .115 .125 1")
    rgb = json.loads((ROOT / "d435_rgb.json").read_text())
    camera = world.find(".//body[@name='right_d435_link']")
    cad = camera.find("geom")
    mount = ET.SubElement(camera, "body", pos=cad.get("pos"), euler=cad.get("euler"))
    # RGB optical axes in CAD are -X, -Y, +Z (image right, down, forward).
    ET.SubElement(mount, "body", name="RGB", pos=numbers(rgb["origin_in_cad_m"]), quat="0 0 0 1")


def frames(data):
    flange = data.body("ur3e_robottool0")
    tip = data.body("right_pgi_tool_Link")
    rgb = data.body("RGB")
    pads = [data.geom(f"right_pgi_{s}_Link_pad").xpos for s in ("up", "down")]
    grip = data.body("right_pgi_grip_center")
    np.testing.assert_allclose(grip.xpos, np.mean(pads, axis=0), atol=1e-7)
    rotation = flange.xmat.reshape(3, 3)
    result = [("Flange", flange.xpos, rotation), ("Tip", tip.xpos, tip.xmat.reshape(3, 3)),
              ("Grip", grip.xpos, grip.xmat.reshape(3, 3)), ("RGB", rgb.xpos, rgb.xmat.reshape(3, 3))]
    for name, pos, axes in result:
        print(name, "mm", np.round(rotation.T @ (pos-flange.xpos)*1000, 3),
              "Z", np.round(rotation.T @ axes[:, 2], 4))
    np.testing.assert_allclose(rotation.T @ (tip.xpos-flange.xpos), [0, 0, .1675], atol=1e-7)
    np.testing.assert_allclose(rotation.T @ (grip.xpos-flange.xpos), [0, 0, .1528], atol=1e-7)
    return result


def draw(scene, poses, visible):
    scene.ngeom = 0
    colors = [(1, .12, .08, 1), (.12, 1, .23, 1), (.1, .45, 1, 1)]
    for i, (name, origin, axes) in enumerate(poses):
        if not visible[i]:
            continue
        for j, axis in enumerate(axes.T):
            geom = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            length = (.036, .025, .012, .044)[i]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), origin,
                            np.eye(3).ravel(), np.array(colors[j], dtype=np.float32))
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, length*.045, origin, origin+length*axis)
        label = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        offset = ([.016, 0, -.017], [-.017, 0, -.016], [0, 0, .023], [0, 0, .024])[i]
        mj.mjv_initGeom(label, mj.mjtGeom.mjGEOM_LABEL, np.zeros(3), origin+offset,
                        np.eye(3).ravel(), np.ones(4, dtype=np.float32))
        label.label = name


def show(model, data, poses):
    import mujoco.viewer
    flags = [False]*5

    def toggle(key):
        if key in map(ord, "1234T"):
            i = "1234T".index(chr(key))
            flags[i] = not flags[i]

    with mujoco.viewer.launch_passive(model, data, key_callback=toggle) as viewer:
        viewer.cam.lookat[:] = [-.083, 0, .036]
        viewer.cam.distance = .30
        viewer.cam.azimuth = 43
        viewer.cam.elevation = -21
        previous = None
        while viewer.is_running():
            if previous != flags:
                previous = flags.copy()
                with viewer.lock():
                    model.mat_rgba[:, 3] = model.geom_rgba[:, 3] = .38 if flags[4] else 1
                    draw(viewer.user_scn, poses, flags)
            viewer.sync()
            time.sleep(1/40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    model, data = build("wrist", decorate=configure)
    poses = frames(data)
    if args.check:
        draw(mj.MjvScene(model, maxgeom=32), poses, [True]*4)
    else:
        show(model, data, poses)

