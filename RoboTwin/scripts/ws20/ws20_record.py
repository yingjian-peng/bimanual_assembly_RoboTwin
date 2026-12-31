"""把通过网格检查的 B0 轨迹回放为同步三视角和下一帧关节目标。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
import numpy as np

from assets.custom.b0 import sync_fingers
from envs.custom.ws20_grasp import CAMERA_FPS, CAMERA_STRIDE
from XPolicyLab.utils.process_data import encode_image_bit

CAMERAS = {"head_camera": "cam_head", "left_camera": "cam_left_wrist", "right_camera": "cam_right_wrist"}


def _states(robot, frames):
    names = [j.name for j in robot.active_joints]
    q = np.stack([f[1] for f in frames]).astype(np.float32)
    joints = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
    for side, arm in (("left", "ur3"), ("right", "ur3e")):
        yield side + "_arm_joint_states", q[:, [names.index(f"{arm}_robot{j}_joint") for j in joints]]
        # PGI 行程 0–80 mm，0 为闭合，1 为全开。
        fingers = [names.index(f"{side}_pgi_{f}_joint") for f in ("up", "down")]
        yield side + "_ee_joint_states", (.048 - q[:, fingers].sum(axis=1, keepdims=True)) / .080


def record(scene, robot, cameras, moving, frames, folder, args):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    number = 0
    while (folder / f"episode_{number:07d}").exists():
        number += 1
    dest = folder / f"episode_{number:07d}"
    # 先对轨迹降采样，再对齐下一次相机曝光时的关节目标。
    frames = frames[::CAMERA_STRIDE]
    n = len(frames)-1
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)
        video = None
        if not args.no_preview:
            video = cv2.VideoWriter(str(path / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), CAMERA_FPS, (1440, 270))
            if not video.isOpened():
                raise RuntimeError("无法打开 MP4 编码器")
        try:
            with h5py.File(path / f"{dest.name}.hdf5", "w") as f:
                f.attrs.update(task="ws20_grasp", sim=True, fps=CAMERA_FPS, action_alignment="next_state",
                               cable_seed=str(args.cable_seed), light_seed=str(args.light_seed))
                f["timestamp"] = np.arange(n)/CAMERA_FPS
                f["stage"] = [frame[0] for frame in frames[:-1]]
                for key, values in _states(robot, frames):
                    f["state/"+key] = values[:-1]
                    f["action/"+key] = values[1:]
                streams = {k: f.create_dataset(f"vision/{v}/colors", (n,), dtype=h5py.vlen_dtype(np.uint8))
                           for k, v in CAMERAS.items()}
                for i, (_, q, poses) in enumerate(frames[:-1]):
                    robot.set_qpos(q)
                    for entity, pose in zip(moving, poses):
                        entity.set_pose(pose)
                    sync_fingers(scene, robot)
                    scene.update_render()
                    views = []
                    for name, stream in streams.items():
                        cam = cameras[name]
                        cam.take_picture()
                        rgb = cam.get_picture("Color")[:, :, :3]
                        if not np.isfinite(rgb).all() or np.ptp(rgb) < 1e-5:
                            raise ValueError(f"{name} 第 {i} 帧无效")
                        rgb = (np.clip(rgb, 0, 1)*255).astype(np.uint8)
                        stream[i] = np.frombuffer(encode_image_bit(rgb), dtype=np.uint8)
                        if video is not None:
                            views.append(cv2.resize(rgb, (480, 270)))
                    if video is not None:
                        video.write(cv2.cvtColor(np.hstack(views), cv2.COLOR_RGB2BGR))
        finally:
            if video is not None:
                video.release()
        path.rename(dest)
    print(f"已保存 {n} 组三路图像、状态和动作至 {dest}")
