"""Independent front-view rendering for the B0 demonstration."""
import os
from pathlib import Path
import subprocess
from tempfile import mkstemp

import numpy as np
import sapien
from scipy.ndimage import zoom
from scipy.spatial.transform import Rotation

from assets.custom.b0 import sync_fingers
from dual_arm_model.wrist_finish import ATLAS, FINISH, texture_uv

SIZE = (1920, 1080)
FOV = 0.52


def front_pose():
    rotation = Rotation.from_euler("xyz", [0, 0.075, np.pi/2])
    return sapien.Pose([0, -1.63, 1.15], np.roll(rotation.as_quat(), 1))


def _cloth():
    # Fixed, multiscale nap with broad folds. No geometry or collision changes.
    rng = np.random.default_rng(20)
    size = (1024, 2048)
    y, x = np.ogrid[:size[0], :size[1]]
    noise = rng.normal(0, .052, size)
    for scale, strength in [(4, .045), (16, .035), (64, .055), (128, .085)]:
        noise += zoom(rng.normal(0, strength, (size[0]//scale, size[1]//scale)), scale)
    folds = .17*np.cos(x*.045 + 1.8*np.sin(y*.011 + x*.018))
    shade = np.clip(181*(1+1.45*noise+folds), 70, 255).astype(np.uint8)
    return sapien.render.RenderTexture2D((shade[..., None]*np.array([.022, .078, .36, 0]) + [0,0,0,255]).astype(np.uint8),
                                        "R8G8B8A8Unorm", mipmap_levels=5)


def style_preview(scene):
    # Base colour in linear RGB, metallic fraction, perceptual roughness.
    atlas = sapien.render.RenderTexture2D(str(ATLAS), mipmap_levels=5)
    alloy = ([.67, .66, .63], .42, .37)
    rubber = ([.033, .036, .043], 0, .64)
    plastic = ([.82, .81, .77], 0, .58)
    for e in scene.entities:
        body = e.find_component_by_type(sapien.render.RenderBodyComponent)
        if not body:
            continue
        name = e.name
        for shape in body.render_shapes:
            for part in shape.parts:
                m = part.material
                key = Path(getattr(shape, "filename", "") or "").stem
                if key in FINISH:
                    # STL import normally keeps three vertices per triangle. Never
                    # reorder the render mesh or modify the collision mesh.
                    faces = part.triangles
                    uv = texture_uv(key, part.vertices[faces])
                    coords = np.empty((len(part.vertices), 2), dtype=np.float32)
                    coords[faces] = uv
                    part.set_vertex_uv(coords)
                    m.base_color_texture = atlas
                    metal, rough, _, _ = FINISH[key]
                    finish = ([1, 1, 1], metal, rough)
                elif name.startswith("ur3"):
                    r, g, b = m.base_color[:3]
                    if b > r + .05:
                        finish = ([.33, .65, .91], .05, .30)
                    elif r < .08:
                        finish = rubber
                    elif r > .31:
                        finish = alloy
                    else:
                        finish = ([.52, .50, .47], .16, .42)
                elif name == "wall":
                    finish = ([1, 1, 1], 0, 1)
                    m.base_color_texture = _cloth()
                    m.specular = 0
                elif name.startswith("base_"):
                    finish = alloy
                elif "_holder" in name or "bracket" in name:
                    finish = plastic
                elif "_cable_" in name or name.endswith("_pad"):
                    finish = rubber
                elif name.endswith("_connector"):
                    finish = ([.89, .87, .81], .60, .26)
                elif "_pgi_base" in name:
                    finish = ([.46, .51, .54], .40, .32)
                elif "_pgi_" in name or "d435" in name:
                    finish = ([.046, .054, .065], .14, .39)
                else:
                    continue
                color, m.metallic, m.roughness = finish
                m.base_color = [*color, 1.0]


def front_camera(scene):
    camera = scene.add_camera("showcase", *SIZE, FOV, .02, 5.)
    camera.set_pose(front_pose())
    return camera


def render_frame(scene, robot, moving, frame, camera):
    _, q, poses = frame
    robot.set_qpos(q)
    if len(moving) != len(poses):
        raise ValueError("回放实体数和位姿数不一致")
    for entity, pose in zip(moving, poses):
        entity.set_pose(pose)
    sync_fingers(scene, robot)
    scene.update_render()
    camera.take_picture()
    rgb = camera.get_picture("Color")[:, :, :3]
    return (rgb.clip(0, 1)*255+.5).astype(np.uint8)


def export_video(scene, robot, moving, frames, output, fps):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    camera = front_camera(scene)
    # Windows renames retain ACLs. Inherit from the output folder directly.
    fd, path = mkstemp(dir=output.parent, suffix=".mp4")
    os.close(fd)
    try:
        command = [os.getenv("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE, "-r", str(fps), "-i", "-",
                   "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "15",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as ff:
            for i, frame in enumerate(frames):
                rgb = render_frame(scene, robot, moving, frame, camera)
                ff.stdin.write(rgb.tobytes())
                if i % fps == 0:
                    print(f"Front view {i+1}/{len(frames)}", flush=True)
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("FFmpeg failed")
        os.rename(path, output)
    finally:
        if os.path.exists(path):
            os.unlink(path)
    print(output)


def inspect_wrist(scene, robot, parts, check=False):
    """Dedicated visual inspection on the actual B0 articulation."""
    for entity in scene.entities:
        body = entity.find_component_by_type(sapien.render.RenderBodyComponent)
        if body and (entity.name == "right_pgi_tool_Link" or not entity.name.startswith(
                ("right_pgi_", "right_d435", "right_wrist_bracket"))):
            body.disable()
    q = robot.get_qpos()
    for i, joint in enumerate(robot.active_joints):
        if joint.name.startswith("right_pgi_"):
            q[i] = joint.get_limits()[0, 0]
    robot.set_qpos(q)
    sync_fingers(scene, robot)
    parts.pads.sync(np.zeros(4))
    tool = robot.find_link_by_name("ur3e_robottool0").entity_pose
    forward = np.array([-.36, .64, -.68])
    forward /= np.linalg.norm(forward)
    left = np.cross([1, 0, 0], forward)
    left /= np.linalg.norm(left)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((forward, left, np.cross(forward, left)))
    matrix[:3, 3] = [.036, 0, .083] - .312*forward
    pose = tool * sapien.Pose(matrix.astype(np.float32))
    backdrop = scene.create_actor_builder()
    backdrop.add_box_visual(half_size=[.002, 2, 2], material=sapien.render.RenderMaterial(
        base_color=[.011, .027, .057, 1], specular=0, roughness=1))
    backdrop.set_initial_pose(pose * sapien.Pose([.85, 0, 0]))
    backdrop.build_static(name="inspection_background")
    scene.update_render()
    if check:
        camera = scene.add_camera("wrist_check", 960, 720, .75, .01, 5.)
        camera.set_pose(pose)
        scene.update_render()
        camera.take_picture()
        image = camera.get_picture("Color")
        assert np.isfinite(image).all() and np.ptp(image[..., :3]) > .01
        return
    from sapien.utils import Viewer
    from sapien.utils.viewer.control_window import ControlWindow
    control = ControlWindow()
    control.move_speed = .003
    control.scroll_speed = .012
    viewer = Viewer(resolutions=(1180, 820), plugins=[control])
    viewer.set_scene(scene)
    control.show_camera_linesets = False
    viewer.window.set_camera_parameters(.01, 5, .75)
    viewer.set_camera_pose(pose)
    while not viewer.closed:
        scene.update_render()
        viewer.render()
