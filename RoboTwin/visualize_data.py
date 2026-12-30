"""同步回放 RoboTwin 的三路 RGB 图像、双臂关节角度和夹爪状态。"""
import argparse
import time
from pathlib import Path

import cv2
import h5py
import numpy as np

from data.decode_image_bit import decode_image_bit


DATA_ROOT = Path(__file__).resolve().parent / "data"
DATA_DIR = (DATA_ROOT / "demo_test"
            / "pick_dual_bottles/aloha_agilex/data")
CAMERAS = [
    ("cam_left_wrist", "Left wrist"),
    ("cam_head", "Head"),
    ("cam_right_wrist", "Right wrist"),
]
WINDOW = "RoboTwin | Three cameras"


def recording_fps(file):
    if "fps" in file.attrs:
        fps = float(file.attrs["fps"])
    elif "additional_info/frequency" in file:
        fps = float(file["additional_info/frequency"][()])
    else:
        raise ValueError("缺少 fps 属性或 additional_info/frequency")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"无效的录制帧率 {fps}")
    return fps


def draw_frame(file, index, total, fps):
    """按同一帧索引读取图像和机器人状态。"""
    images = []
    for camera, label in CAMERAS:
        bits = file[f"vision/{camera}/colors"][index]
        rgb = decode_image_bit(bits)
        # 解码结果已经是 RGB，仅在交给 OpenCV 显示时转换为 BGR。
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        # 三路画面只在显示时等高缩放，保留各自的宽高比。
        h, w = image.shape[:2]
        height = 270
        if h != height:
            interpolation = cv2.INTER_AREA if h > height else cv2.INTER_LINEAR
            image = cv2.resize(image, (round(w * height / h), height), interpolation=interpolation)
        cv2.rectangle(image, (0, 0), (125, 27), (35, 35, 35), -1)
        cv2.putText(image, label, (9, 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        images.append(image)

    view = np.hstack(images)
    panel = np.full((272, view.shape[1], 3), (35, 29, 25), dtype=np.uint8)

    def label(text, x, y, color=(225, 225, 225)):
        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, color, 1, cv2.LINE_AA)

    label("Joint angles (deg)", 14, 23)
    columns = np.linspace(240, view.shape[1] - 94, 7).astype(int)
    for x, title in zip(columns, ("J1", "J2", "J3", "J4", "J5", "J6", "Gripper")):
        label(title, x, 23)

    # 当前采样和下一次采样的驱动目标。夹爪保留原始归一化值。
    for row, side in enumerate(("left", "right")):
        y = 52 + row * 97
        cv2.line(panel, (12, y - 20), (view.shape[1] - 12, y - 20), (80, 74, 65))
        label(side.upper(), 14, y)
        values = []
        for group in ("state", "action"):
            joints = file[f"{group}/{side}_arm_joint_states"][index]
            gripper = file[f"{group}/{side}_ee_joint_states"][index, 0]
            values.append(np.r_[np.degrees(joints), gripper])

        state, action = values
        for offset, (title, vector, color) in enumerate((
            ("state [t]", state, (235, 235, 235)),
            ("action [t]", action, (175, 235, 150)),
            ("action - state", action - state, (110, 200, 255)),
        )):
            line = y + offset * 28
            label(title, 81, line, color)
            for j, (x, value) in enumerate(zip(columns, vector)):
                label(f"{value:.3f}" if j == 6 else f"{value:.2f}", x, line, color)

    timestamp = file["timestamp"][index] if "timestamp" in file and file["timestamp"].ndim == 1 else index / fps
    status = f"Frame {index + 1}/{total}   {timestamp:.2f} s   {fps:g} Hz"
    if file.attrs.get("task") == "ws20_grasp" and "stage" in file:
        stages = ("Home", "Approach", "Descend", "Close grippers", "Lift", "Return")
        stage = int(file["stage"][index])
        if 0 <= stage < len(stages):
            status += f"   {stage + 1}/6 {stages[stage]}"
    status += "     Space: play/pause     A/D: step     R: replay     Q: quit"
    label(status, 14, 256)
    return np.vstack((view, panel))


def play(file):
    total = len(file["vision/cam_head/colors"])
    fps = recording_fps(file)
    if not total or any(len(file[f"vision/{cam}/colors"]) != total for cam, _ in CAMERAS):
        raise ValueError("三路相机帧数不一致或为空")
    index, paused = 0, False
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    displayed = None
    try:
        while True:
            start = time.monotonic()
            if displayed != index:
                cv2.imshow(WINDOW, draw_frame(file, index, total, fps))
                displayed = index
            delay = max(1, round(1000 * (1 / fps - (time.monotonic() - start))))
            # 播放结束时停在末帧，方便检查抓取结果。
            paused = paused or index == total - 1
            key = cv2.waitKey(40 if paused else delay) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r") or (key == 32 and index == total - 1):
                index, paused = 0, False
            elif key == 32:
                paused = not paused
            elif key in (ord("a"), ord("d")):
                step = 1 if key == ord("d") else -1
                index = max(0, min(total - 1, index + step))
                paused = True
            elif not paused:
                index += 1
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=int, nargs="?", help="官方抓瓶轨迹编号，省略时优先回放最新 WS20 示范")
    parser.add_argument("--file", type=Path, help="直接指定 HDF5 文件路径")
    args = parser.parse_args()
    path = args.file
    if path is None and args.episode is None:
        recordings = (DATA_ROOT / "ws20_15hz").glob("**/episode_*/episode_*.hdf5")
        path = max(recordings, key=lambda p: p.stat().st_mtime_ns, default=None)
        if path is None and not (DATA_DIR / "episode_0000000.hdf5").is_file():
            parser.error("未找到示范，请先录制到 data/ws20_15hz/ 或用 --file 指定 HDF5 文件")
    if path is None:
        path = DATA_DIR / f"episode_{args.episode or 0:07d}.hdf5"
    if not path.is_file():
        parser.error(f"找不到轨迹文件 {path}")
    print(f"正在回放 {path}")
    with h5py.File(path, "r") as dataset:
        play(dataset)
