"""Train ACT directly from successful WS20 recordings, then test offline inference."""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from imitate_episodes import ACTPolicy, set_seed, train_bc

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT))
from XPolicyLab.utils.process_data import decode_image_bit

CAMERAS = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
FIELDS = [f"{side}_{part}_joint_states" for side in ("left", "right") for part in ("arm", "ee")]
SIZE = (320, 180)
FPS = 15
CHUNK = FPS  # Predict one second of actions.


def read_episode(path):
    with h5py.File(path) as f:
        if not f.attrs["sim"] or f.attrs["action_alignment"] != "next_state":
            raise ValueError(f"{path}: expected simulated next-state actions")
        seed = int(f.attrs["cable_seed"])
        n = len(f["timestamp"])
        if n < CHUNK or f.attrs["fps"] != FPS or not np.allclose(f["timestamp"][:], np.arange(n)/FPS):
            raise ValueError(f"{path}: expected {FPS} Hz WS20 data")
        if f.attrs.get("task") != "ws20_grasp":
            raise ValueError(f"{path}: expected ws20_grasp recording")
        stages = f["stage"][:]
        if len(stages) != n or np.any(np.diff(stages.astype(int)) < 0) or not np.array_equal(np.unique(stages), np.arange(6)):
            raise ValueError(f"{path}: incomplete grasp")
        for camera in CAMERAS:
            if len(f[f"vision/{camera}/colors"]) != n:
                raise ValueError(f"{path}: missing frames in {camera}")
        arrays = []
        for group in ("state", "action"):
            parts = [f[f"{group}/{key}"][:] for key in FIELDS]
            if any(x.shape != (n, d) for x, d in zip(parts, (6, 1, 6, 1))):
                raise ValueError(f"{path}: invalid {group} shape")
            values = np.concatenate(parts, axis=1).astype(np.float32)
            if not np.isfinite(values).all() or np.any((values[:, [6, 13]] < 0) | (values[:, [6, 13]] > 1)):
                raise ValueError(f"{path}: invalid {group} values")
            arrays.append(values)
        q, a = arrays
        np.testing.assert_allclose(a[:-1], q[1:], atol=1e-6, err_msg=str(path))
        return seed, q, a


class Windows(Dataset):
    """Keep only sampled RGB frames in RAM and use complete, overlapping chunks."""
    def __init__(self, episodes, stats, stride):
        self.samples = []
        for path, (_, q, a) in episodes:
            q = (q - stats["qpos_mean"]) / stats["qpos_std"]
            a = (a - stats["action_mean"]) / stats["action_std"]
            with h5py.File(path) as f:
                streams = [f[f"vision/{cam}/colors"] for cam in CAMERAS]
                for t in range(0, len(q) - CHUNK + 1, stride):
                    views = [cv2.resize(decode_image_bit(s[t]), SIZE, interpolation=cv2.INTER_AREA)
                             for s in streams]
                    image = torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2)
                    self.samples.append((image, q[t], a[t:t + CHUNK]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, q, a = self.samples[index]
        return image.float() / 255, q, a, torch.zeros(CHUNK, dtype=torch.bool)


@torch.inference_mode()
def evaluate(policy, loader, stats):
    """Predict with no expert actions. Compare with holding the current pose."""
    policy.eval()
    errors, holds = [], []
    for image, q, actions, _ in loader:
        pred = policy(q.cuda(), image.cuda()).cpu().numpy()
        if pred.shape != actions.shape or not np.isfinite(pred).all():
            raise ValueError("Invalid ACT output")
        errors.append(np.abs(pred - actions.numpy()) * stats["action_std"])
        pose = q.numpy() * stats["qpos_std"] + stats["qpos_mean"]
        targets = actions.numpy() * stats["action_std"] + stats["action_mean"]
        holds.append(np.abs(pose[:, None] - targets))
    result = {}
    for name, batches in (("act", errors), ("hold", holds)):
        err = np.concatenate(batches)
        result[name] = dict(arm_mae_rad=float(np.delete(err, [6, 13], axis=2).mean()),
                            gripper_mae_mm=float(err[:, :, [6, 13]].mean() * 80))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.stride, args.batch) < 1:
        parser.error("epochs, stride and batch must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory")
    episodes = [(p, read_episode(p)) for p in sorted(args.data.rglob("episode_*/episode_*.hdf5"))]
    seeds = sorted({e[0] for _, e in episodes})
    if len(seeds) < 2:
        parser.error("Need successful recordings from at least two cable seeds")
    val_seeds = seeds[-max(1, len(seeds)//5):]
    train = [(p, e) for p, e in episodes if e[0] not in val_seeds]
    val = [(p, e) for p, e in episodes if e[0] in val_seeds]
    stats = {}
    for i, field in enumerate(("qpos", "action"), 1):
        x = np.concatenate([e[i] for _, e in train])
        stats[field + "_mean"] = x.mean(0)
        stats[field + "_std"] = x.std(0).clip(min=.01)
    train_loader = DataLoader(Windows(train, stats, args.stride), args.batch, shuffle=True)
    val_loader = DataLoader(Windows(val, stats, args.stride), args.batch)
    os.environ["ACT_ACTION_DIM"] = "14"
    set_seed(0)
    model = dict(camera_names=CAMERAS, backbone="resnet18", lr_backbone=1e-5, lr=1e-4,
                 weight_decay=1e-4, dilation=False, masks=False, position_embedding="sine",
                 dropout=.1, pre_norm=False, hidden_dim=256, dim_feedforward=1024,
                 enc_layers=4, dec_layers=4, nheads=8, chunk_size=CHUNK, kl_weight=10)
    policy = ACTPolicy(model, model_cfg=argparse.Namespace(**model))
    out = args.output
    out.mkdir(parents=True)
    manifest = dict(task="ws20_grasp", model=model, fields=FIELDS, image_size=SIZE, fps=FPS, seed=0,
                    epochs=args.epochs, batch=args.batch, stride=args.stride, val_seeds=val_seeds,
                    episodes=[dict(path=str(p.resolve()), seed=s, frames=len(q)) for p, (s, q, _) in episodes],
                    train_windows=len(train_loader.dataset), val_windows=len(val_loader.dataset))
    print(manifest)
    (out / "run.json").write_text(json.dumps(manifest, indent=2))
    with (out / "dataset_stats.pkl").open("wb") as f:
        pickle.dump(stats, f)
    train_bc(train_loader, val_loader, dict(num_epochs=args.epochs, ckpt_dir=out, seed=0,
             policy_class="ACT", policy_config=model, save_freq=args.epochs+1), policy=policy)
    policy.load_state_dict(torch.load(out / "policy_best.ckpt", weights_only=True))
    metrics = evaluate(policy, val_loader, stats)
    (out / "offline.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(metrics)


if __name__ == "__main__":
    main()
