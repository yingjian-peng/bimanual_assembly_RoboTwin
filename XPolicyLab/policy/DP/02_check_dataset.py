"""只读检查 WS20 HDF5，构造与本地 DP 策略对应的时间窗口。"""
import argparse
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from XPolicyLab.utils.process_data import decode_image_bit

DEFAULT_DATA = ROOT / "RoboTwin/data/ws20_15hz/20261230_175133_grasp_50"
CAMERAS = {"head_cam": "cam_head", "left_cam": "cam_left_wrist", "right_cam": "cam_right_wrist"}
FIELDS = [f"{side}_{part}_joint_states" for side in ("left", "right") for part in ("arm", "ee")]
OBS, HORIZON, FPS = 3, 8, 15


def read_vectors(f, group, n):
    parts = [f[f"{group}/{key}"][:] for key in FIELDS]
    if any(x.shape != (n, d) for x, d in zip(parts, (6, 1, 6, 1))):
        raise ValueError(f"{group} 应按左右臂排列为 6+1+6+1 维")
    values = np.concatenate(parts, axis=1).astype(np.float32)
    grips = values[:, [6, 13]]
    if not np.isfinite(values).all() or np.any((grips < 0) | (grips > 1)):
        raise ValueError(f"{group} 存在非有限值或夹爪超出 [0,1]")
    return values


def read_rgb(stream, index):
    try:
        rgb = decode_image_bit(stream[index])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("需要 uint8 RGB")
        return cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
    except Exception as exc:
        raise ValueError(f"{stream.name} 第 {index} 帧解码失败") from exc


def window(streams, q, a, t, *, uint8=False):
    # 当前观测为第 t 帧，动作从窗口下标 2 开始执行。边界只复制本条轨迹的端点。
    indices = np.clip(np.arange(HORIZON) + t - (OBS - 1), 0, len(q) - 1)
    obs = {"agent_pos": q[indices[:OBS]]}
    for key, stream in streams.items():
        images = np.stack([read_rgb(stream, i) for i in indices[:OBS]])
        images = images.transpose(0, 3, 1, 2)
        obs[key] = images if uint8 else images.astype(np.float32) / 255
    return {"obs": obs, "action": a[indices]}


def check_episode(path, full):
    with h5py.File(path, "r") as f:
        meta = f.attrs
        if not meta["sim"] or meta["task"] != "ws20_grasp" or meta["action_alignment"] != "next_state":
            raise ValueError("需要 WS20 仿真抓取轨迹和 next_state 动作")
        ts = f["timestamp"][:]
        n = len(ts)
        if n < HORIZON or meta["fps"] != FPS or ts.shape != (n,) or not np.allclose(ts, np.arange(n) / FPS):
            raise ValueError("轨迹过短或时间戳与 15 Hz 不符")
        stages = f["stage"][:]
        if (stages.shape != (n,) or not np.array_equal(np.unique(stages), np.arange(6))
                or np.any(stages[1:] < stages[:-1])):
            raise ValueError("抓取阶段缺失或顺序异常")
        q, a = (read_vectors(f, group, n) for group in ("state", "action"))
        np.testing.assert_allclose(a[:-1], q[1:], atol=1e-6, rtol=0)
        streams = {key: f[f"vision/{cam}/colors"] for key, cam in CAMERAS.items()}
        for stream in streams.values():
            if len(stream) != n:
                raise ValueError(f"{stream.name} 帧数异常")
            if full:
                for i in range(n):
                    read_rgb(stream, i)
        for t in (0, n // 2, n - 1):
            sample = window(streams, q, a, t)
            np.testing.assert_array_equal(sample["obs"]["agent_pos"][-1], q[t])
            np.testing.assert_array_equal(sample["action"][OBS - 1], a[t])
        return int(meta["cable_seed"]), n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--full", action="store_true", help="逐帧解码全部三路图像")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    episodes = []
    for path in sorted(args.data.rglob("episode_*/episode_*.hdf5")):
        try:
            seed, n = check_episode(path, args.full)
        except Exception as exc:
            raise SystemExit(f"检查失败 {path}\n{exc}") from exc
        episodes.append((seed, n))
        print(f"[通过] seed={seed} 帧数={n}", flush=True)
    seeds = sorted({s for s, _ in episodes})
    if len(seeds) < 2:
        parser.error(f"{args.data} 至少需要两个不同的 seed")
    val = seeds[-max(1, len(seeds) // 5):]
    for name, split in (("训练", seeds[:-len(val)]), ("验证", val)):
        lengths = [n for s, n in episodes if s in split]
        print(f"{name}集 {len(lengths)} 条，{sum(lengths)} 帧，seed={split}")
    print("三路 RGB 全量解码通过" if args.full else "三路 RGB 首、中、尾窗口抽检通过")
    print(f"每路 RGB ({OBS},3,180,320)，状态 ({OBS},14)，动作 ({HORIZON},14)，执行 action[2:8]")


if __name__ == "__main__":
    main()
