"""预览 B0 平台，可独立检查 WS20 弹性卡扣。"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import sapien

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (2, 3)]
from assets.custom.b0 import frame_groups, sync_fingers
from envs.custom.ws20_grasp import FPS, STAGES, NoGraspTrajectory, ws20_grasp
from scripts.ws20.showcase import style_preview, export_video


def pull_test(parts, render=None):
    """固定双臂，沿平台 +Z 提起 25 mm，停留后原路放回。"""
    dt = 1 / 30
    clips = list(parts.clips.values())
    initial = [clip.connector.get_pose() for clip in clips]

    def angles():
        return np.array([[post.angle for post in clip.posts] for clip in clips])

    loaded = angles()
    if np.any(loaded <= 0):
        raise RuntimeError("存在未预紧的支柱")
    print("装入后张角 (°)，上排公座、下排母座", np.degrees(loaded).round(3))
    for step in range(181):
        start = time.monotonic()
        # 前后各停留 0.5 s，中间完全退出后停留 1 s。
        fraction = np.clip(min(step - 15, 165 - step) / 60, 0, 1)
        lift = 0.025 * fraction
        for clip, pose in zip(clips, initial):
            clip.connector.set_pose(sapien.Pose(pose.p + [0, 0, lift], pose.q))
        parts.update_clips(dt)
        parts.update_cables(dt)
        if step == 105:
            print("提起 25 mm 后张角 (°)", np.degrees(angles()).round(3))
            np.testing.assert_allclose(angles(), 0, atol=1e-6)
        if render is not None:
            if not render():
                return
            time.sleep(max(0, dt - (time.monotonic() - start)))
    np.testing.assert_allclose(angles(), loaded, atol=1e-5)
    print("六根支柱卸载回弹、重新装入检查通过")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="检查装载与三路成像后退出")
    parser.add_argument("--light-seed", type=int, help="随机光照种子，省略时使用固定光照")
    parser.add_argument("--cable-seed", type=int, help="随机线缆摆向种子，省略则每次随机")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wrist", action="store_true", help="Inspect the open right wrist alone")
    mode.add_argument("--grasp", action="store_true", help="双臂六阶段抓取与带件回程预览")
    mode.add_argument("--pull-test", action="store_true", help="执行 WS20 独立提起与放回试验")
    parser.add_argument("--no-preview", action="store_true", help="录制 HDF5 时跳过拼接视频")
    parser.add_argument("--record", type=Path, help="保存通过检查的示范和三视角预览视频的目录")
    parser.add_argument("--showcase", type=Path, help="独立正面机位的 MP4 路径，1080p、30 FPS")
    args = parser.parse_args()
    if args.showcase and not args.grasp:
        parser.error("--showcase 需要与 --grasp 一起使用")
    if args.record and not args.grasp:
        parser.error("--record 需要与 --grasp 一起使用")
    if args.cable_seed is None:
        args.cable_seed = int(np.random.SeedSequence().generate_state(1)[0])
    print(f"摆放种子 {args.cable_seed}")
    sapien.render.set_msaa(4)
    task = ws20_grasp()
    task.setup_demo(seed=args.cable_seed, light_seed=args.light_seed)
    scene, robot, cameras, parts = task.scene, task.robot, task.cameras, task.parts
    style_preview(scene)
    scene.update_render()
    print(f"整机自由度 {robot.dof}，WS20 分件 {len(parts)}")
    if args.check:
        from assets.custom.b0.collision import check_meshes
        intersections = check_meshes(scene, robot, parts)
        print("不同零件间的表面相交对", intersections)
        groups = frame_groups(robot, parts)
        platform = groups["platform"]["platform"]
        print("平台原点在世界系 (m)", platform[:3, 3].round(5))
        for side, arm in (("left", "ur3"), ("right", "ur3e")):
            tool0 = robot.find_link_by_name(f"{arm}_robottool0").entity_pose
            relative = np.linalg.inv(tool0.to_transformation_matrix()) @ groups["platform"][f"{side}_tcp"]
            expected = np.eye(4)
            if relative[2, 3] <= 0:
                raise ValueError(f"{side} 夹爪 TCP 应沿 tool0 局部 +Z 偏移")
            expected[2, 3] = relative[2, 3]  # 工具长度以 URDF 为准
            grip = robot.find_link_by_name(f"{side}_pgi_grip_center").entity_pose
            center = np.linalg.inv(tool0.to_transformation_matrix()) @ grip.to_transformation_matrix()
            np.testing.assert_allclose(center[:3, 3], [0, 0, .1528], atol=1e-6)
            np.testing.assert_allclose(center[:3, :3], np.eye(3), atol=1e-6)
            np.testing.assert_allclose(relative, expected, atol=1e-6, err_msg=f"{side} 夹爪 TCP 与 B0 tool0 定义不符")
            print(f"{side} tool0 → TCP 同向，局部偏移 (mm)", (relative[:3, 3] * 1000).round(3))
        to_platform = np.linalg.inv(platform)
        for frames in groups.values():
            for name, frame in frames.items():
                print(name, "平台系下的 X、Y、Z 轴和位置 (m)")
                print((to_platform @ frame)[:3].round(5))
    for name, camera in cameras.items():
        camera.take_picture()
        image = camera.get_picture("Color")[:, :, :3]
        if not np.isfinite(image).all() or np.ptp(image) < 1e-5:
            raise RuntimeError(f"{name} 图像异常")
        print(f"{name} {camera.width}×{camera.height} 光心位置 (m) {camera.global_pose.p.round(5)}")
    if args.grasp:
        print("正在计算双臂轨迹并逐帧检查干涉…")
        try:
            moving, frames = task.play_once()
        except NoGraspTrajectory as exc:
            print(f"本次失败，不重抓、不采集：{exc}")
            raise SystemExit(1) from None
        if not task.check_success() and (args.check or args.showcase):
            raise SystemExit(1)
        if args.showcase:
            export_video(scene, robot, moving, frames, args.showcase, FPS)
        if args.record and task.check_success():
            from scripts.ws20.ws20_record import record
            record(scene, robot, cameras, moving, frames, args.record, args)
    if args.wrist:
        from scripts.ws20.showcase import inspect_wrist
        inspect_wrist(scene, robot, parts, args.check)
        return
    if args.check:
        if args.pull_test:
            pull_test(parts)
        return
    from sapien.utils import Viewer
    from sapien.utils.viewer.control_window import ControlWindow
    from scripts.ws20.ws20_frames import CameraViews, WS20Frames
    control = ControlWindow()
    control.move_speed = 0.01
    control.scroll_speed = 0.04
    panel = WS20Frames(parts, robot, grasp=args.grasp)
    camera_views = CameraViews(cameras)
    viewer = Viewer(resolutions=(1920, 1080), plugins=[control, panel, camera_views])
    viewer.set_scene(scene)
    control.show_camera_linesets = False

    def render():
        if viewer.closed:
            return False
        sync_fingers(scene, robot)
        scene.update_render()
        viewer.render()
        return not viewer.closed

    if args.pull_test:
        pull_test(parts, render)
    if args.grasp:
        index = 0
        previous = None
        while not viewer.closed:
            start = time.monotonic()
            if panel.replay:
                index, panel.replay = 0, False
            camera_views.frame_index = index
            stage, q, poses = frames[index]
            if stage != previous:
                print(f"{stage+1}/{len(STAGES)}  {STAGES[stage]}")
                previous = stage
            panel.stage = stage
            panel.result = ("PASS" if task.check_success() else "FAIL") if index == len(frames)-1 else ""
            robot.set_qpos(q)
            for entity, pose in zip(moving, poses):
                entity.set_pose(pose)
            if not render():
                break
            index = min(index + 1, len(frames) - 1)
            time.sleep(max(0, 1/FPS - (time.monotonic() - start)))
    else:
        while not viewer.closed:
            render()


if __name__ == "__main__":
    main()
