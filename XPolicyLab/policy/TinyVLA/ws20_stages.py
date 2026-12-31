"""WS20 的动作标签、训练窗口和仿真任务状态机。"""
from pathlib import Path
import os
import sys

import cv2
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from XPolicyLab.utils.process_data import decode_image_bit

DATA = ROOT / "RoboTwin/data/ws20_15hz/20261230_175133_grasp_50"
CAMERAS = ("cam_left_wrist", "cam_right_wrist", "cam_head")
FIELDS = tuple(f"{s}_{p}_joint_states" for s in ("left", "right") for p in ("arm", "ee"))
INSTRUCTIONS = (
    "Stay home.",                   # 保持默认位姿
    "Move above the connectors.",   # 移动到接插件上方
    "Move down.",                   # 向下移动
    "Close the grippers.",          # 闭合夹爪
    "Lift the connectors.",         # 提起接插件
    "Return home.",                 # 返回默认位姿
)


def pretrained_dir():
    folder = Path(__file__).resolve().parent / "checkpoints"
    explicit = os.getenv("WS20_PRETRAINED")
    candidates = ([Path(explicit).expanduser()] if explicit else
                  [folder / "pretrained_vlm", *sorted(folder.glob("ws20-*/pretrained_vlm"))])
    for path in candidates:
        if all((path / name).is_file() for name in ("model.safetensors", "config.json", "tokenizer.json")):
            return path.resolve()
    raise FileNotFoundError("未找到本地视觉语言模型，请设置 WS20_PRETRAINED 为模型目录")


def configure_ws20(config, prediction="x0", conditioning="stage"):
    if prediction not in ("x0", "epsilon") or conditioning not in ("stage", "mean"):
        raise ValueError("WS20_PREDICTION 需为 x0 或 epsilon，WS20_CONDITIONING 需为 stage 或 mean")
    config.diffusion_prediction_type = "sample" if prediction == "x0" else "epsilon"
    config.ws20_stage_conditioning = conditioning == "stage"
    config.state_dim = 14 + (len(INSTRUCTIONS) if config.ws20_stage_conditioning else 0)


def condition_state(q, instruction, enabled):
    # The command alone determines the code. No frame number or target pose is supplied.
    if not enabled:
        return q
    code = np.zeros(len(INSTRUCTIONS), dtype=np.float32)
    code[INSTRUCTIONS.index(instruction)] = np.sqrt(len(INSTRUCTIONS))
    return np.concatenate((q, code))


def read_episode(path):
    with h5py.File(path, "r") as f:
        meta = f.attrs
        if (meta["task"] != "ws20_grasp" or not meta["sim"] or meta["fps"] != 15
                or meta["action_alignment"] != "next_state"):
            raise ValueError(f"WS20 数据格式不匹配 {path}")
        stages = f["stage"][:]
        n = len(stages)
        if (stages.shape != (n,) or not np.array_equal(np.unique(stages), np.arange(6))
                or np.any(stages[1:] < stages[:-1])):
            raise ValueError(f"抓取阶段缺失或乱序 {path}")
        for camera in CAMERAS:
            if len(f[f"vision/{camera}/colors"]) != n:
                raise ValueError(f"{path} {camera} 帧数异常")
        vectors = []
        for group in ("state", "action"):
            parts = [f[f"{group}/{k}"][:] for k in FIELDS]
            if any(v.shape != (n, d) for v, d in zip(parts, (6, 1, 6, 1))):
                raise ValueError(f"{path} {group} 维度异常")
            x = np.concatenate(parts, axis=1).astype(np.float32)
            if not np.isfinite(x).all() or np.any((x[:, [6, 13]] < 0) | (x[:, [6, 13]] > 1)):
                raise ValueError(f"{path} {group} 数值异常")
            vectors.append(x)
        q, a = vectors
        np.testing.assert_allclose(a[:-1], q[1:], rtol=0, atol=1e-6)
        # 最后一条动作仍属回位。只移动标签，绝不再次平移动作。
        labels = np.r_[stages[1:], stages[-1]]
        bounds = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, n].tolist()
        if len(bounds) != 7:
            raise ValueError(f"存在没有有效动作的阶段 {path}")
        return int(meta["cable_seed"]), path, q, a, bounds


def split_episodes(folder=DATA):
    episodes = [read_episode(p) for p in sorted(Path(folder).rglob("episode_*/episode_*.hdf5"))]
    seeds = sorted({e[0] for e in episodes})
    if len(seeds) < 2:
        raise ValueError(f"{folder} 至少需要两个场景种子")
    val = set(seeds[-max(1, len(seeds)//5):])
    return [e for e in episodes if e[0] not in val], [e for e in episodes if e[0] in val]


def training_stats(episodes):
    q, a = (np.concatenate([e[k] for e in episodes]) for k in (2, 3))
    return dict(qpos_mean=q.mean(0), qpos_std=q.std(0).clip(min=.01),
                action_mean=a.mean(0), action_std=a.std(0).clip(min=.01),
                action_min=a.min(0)-1e-4, action_max=a.max(0)+1e-4,
                instructions=INSTRUCTIONS, cameras=CAMERAS)


class StageDataset(torch.utils.data.Dataset):
    def __init__(self, episodes, stats, chunk_size, processor=None):
        self.episodes, self.stats = episodes, stats
        self.chunk_size, self.processor = chunk_size, processor
        self.windows = [(i, t, stage, end) for i, ep in enumerate(episodes)
                        for stage, (start, end) in enumerate(zip(ep[4], ep[4][1:]))
                        for t in range(start, end)]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        i, t, stage, end = self.windows[index]
        _, path, q, a, _ = self.episodes[i]
        stats = self.stats
        times = t + np.arange(self.chunk_size)
        pad = times >= end
        action = a[np.minimum(times, end-1)]
        action = 2 * (action-stats["action_min"]) / (stats["action_max"]-stats["action_min"]) - 1
        state = (q[t]-stats["qpos_mean"]) / stats["qpos_std"]
        state = condition_state(state, INSTRUCTIONS[stage], stats.get("ws20_stage_conditioning", False))
        with h5py.File(path, "r") as f:
            rgb = np.stack([cv2.resize(decode_image_bit(f[f"vision/{k}/colors"][t]),
                                       (320, 180), interpolation=cv2.INTER_AREA) for k in CAMERAS])
        sample = dict(image=torch.from_numpy(rgb).permute(0, 3, 1, 2).float()/255,
                      state=torch.from_numpy(state), action=torch.from_numpy(action),
                      is_pad=torch.from_numpy(pad), raw_lang=INSTRUCTIONS[stage])
        return self.processor.forward_process(sample) if self.processor else sample


def load_ws20(dataset_dir_l, name_filter, camera_names, batch_size_train, batch_size_val,
              chunk_size, *, llava_pythia_process, policy_class, **kwargs):
    """仅替换 WS20 训练入口的数据源，保留原有分词器和扩散动作头。"""
    if tuple(camera_names) != CAMERAS or policy_class != "droid_diffusion":
        raise ValueError("WS20 相机顺序或动作头不匹配")
    source = Path(dataset_dir_l[0])
    if source.is_file():
        # 仅用于单轨迹拟合诊断，评估集刻意与训练集相同。
        train = val = [read_episode(source)]
        stats = training_stats(train)
        stats["overfit_episode"] = str(source.resolve())
        print(f"单轨迹拟合 seed={train[0][0]}，{len(train[0][2])} 帧，训练和评估共用 {source}", flush=True)
    else:
        train, val = split_episodes(source)
        stats = training_stats(train)
    config = kwargs.get("config") or {}
    settings = config.get("action_args")
    stats["ws20_stage_conditioning"] = getattr(settings, "ws20_stage_conditioning", False)
    params = {}
    for name, eps, batch in (("train", train, batch_size_train), ("eval", val, batch_size_val)):
        params[name] = dict(batch_size=batch, episode_len_l=[[len(e[2]) for e in eps]], sample_weights=None)
    return (StageDataset(train, stats, chunk_size, llava_pythia_process),
            StageDataset(val, stats, chunk_size, llava_pythia_process), stats, params)


class StageMachine:
    """每次策略查询前用双臂反馈更新，只输出语言指令。位置单位为 mm。"""
    def __init__(self, cfg, timeout=150):
        self.approach = 1000 * cfg["approach_m"]
        self.heights = 1000 * np.array([cfg["tcp_height_m"], *cfg["alternative_heights_m"]])
        self.lift = 1000 * cfg["lift_end_height_m"]
        self.timeout = timeout
        self.stage = self.age = self.stable = self.lost = 0

    def update(self, *, home_deg, offset, height, tilt, opening, forces, raised):
        if self.stage == len(INSTRUCTIONS):
            return None
        if not all(np.isfinite(x).all() for x in (home_deg, offset, height, tilt, opening, forces, raised)):
            raise ValueError("状态机反馈出现非有限值")
        aligned = max(offset) <= 4 and max(tilt) <= 5 and min(opening) >= 43
        held = min(forces) > .01 and max(opening) < 35
        if self.stage >= 4:
            self.lost = 0 if held else self.lost + 1
            if self.lost >= 3:
                raise RuntimeError("连续 3 帧未保持双臂夹持，停止任务")
        ready = (
            home_deg <= 2 and min(opening) >= 43,
            aligned and max(abs(height-self.approach)) <= 5,
            aligned and min(np.max(abs(height-h)) for h in self.heights) <= 2,
            held,
            held and min(raised) >= 45 and min(height) >= self.lift-5,
            held and min(raised) >= 45 and home_deg <= 2,
        )[self.stage]
        self.stable = self.stable + 1 if ready else 0
        if self.stable >= (31, 3, 3, 3, 3, 3)[self.stage]:
            self.stage += 1
            self.age = self.stable = 0
            if self.stage == len(INSTRUCTIONS):
                return None
        if self.age >= self.timeout:
            raise RuntimeError(f"阶段 {self.stage} 超时，未达到切换条件")
        self.age += 1
        return INSTRUCTIONS[self.stage]
