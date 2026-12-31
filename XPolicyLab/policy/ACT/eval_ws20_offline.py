"""Compare WS20 ACT predictions from recorded observations, without policy feedback."""
import argparse
import csv
import json
import os
import pickle
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_ws20 import (ACTPolicy, CAMERAS, CHUNK, FIELDS, FPS, SIZE,
                        decode_image_bit, read_episode, set_seed)

STAGES = ["Hold", "Approach", "Lower", "Close", "Lift", "Return"]
GRIP = [6, 13]
ARM = [i for i in range(14) if i not in GRIP]
SCALE = np.full(14, 180 / np.pi)
SCALE[GRIP] = 80
LABELS = [f"{side}_{name}" for side in ("left", "right")
          for name in [*(f"J{i}_deg" for i in range(1, 7)), "gripper_mm"]]


@torch.inference_mode()
def predict(policy, stats, path, q, batch):
    inputs = (q - stats["qpos_mean"]) / stats["qpos_std"]
    chunks = []
    with h5py.File(path) as f:
        stage = f["stage"][:].astype(int)
        streams = [f["vision/" + cam + "/colors"] for cam in CAMERAS]
        for start in range(0, len(q), batch):
            x = inputs[start:start+batch]
            images = [[cv2.resize(decode_image_bit(s[t]), SIZE, interpolation=cv2.INTER_AREA)
                       for s in streams] for t in range(start, start+len(x))]
            rgb = torch.from_numpy(np.asarray(images)).permute(0, 1, 4, 2, 3).float() / 255
            chunks.append(policy(torch.from_numpy(x).cuda(), rgb.cuda()).cpu().numpy())
    pred = np.concatenate(chunks) * stats["action_std"] + stats["action_mean"]
    if pred.shape != (len(q), CHUNK, 14) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid model outputs: {path}")
    return pred, stage


def compare(target, pred, hold):
    out = {}
    for name, values in (("act", pred), ("hold", hold)):
        err = np.abs(values-target) * SCALE
        out[name] = dict(arm_deg=float(err[..., ARM].mean()),
                         gripper_mm=float(err[..., GRIP].mean()))
    return out


def midpoint(series, threshold):
    hits = np.flatnonzero(series <= threshold)
    return int(hits[0]) if len(hits) else None


def plot(out, seed, stage, target, pred, timing):
    t = (np.arange(len(stage))+1)/FPS
    fig, axes = plt.subplots(7, 2, figsize=(13, 14), sharex=True, layout="constrained")
    for side in range(2):
        for j in range(7):
            ax = axes[j, side]
            k = side*7+j
            for i, name in enumerate(STAGES):
                ix = np.flatnonzero(stage == i)
                lo, hi = t[ix[0]]-1/FPS, t[ix[-1]]
                if i % 2:
                    ax.axvspan(lo, hi, color="#eef2f6")
                if j == 0:
                    ax.text((lo+hi)/2, 1.04, name, transform=ax.get_xaxis_transform(),
                            ha="center", fontsize=8)
            ax.plot(t, target[:, k], color="#18466b", lw=2, label="Expert")
            ax.plot(t, pred[:, k], color="#dd5815", lw=1.3, ls="--", label="ACT +1 frame")
            ax.set_ylabel(f"J{j+1} (deg)" if j < 6 else "Opening (mm)")
            ax.grid(alpha=.18)
            ax.set_xlim(0, t[-1])
            ax.ticklabel_format(axis="y", useOffset=False)
            if j == 0:
                ax.set_title(["Left UR3", "Right UR3e"][side], pad=22)
            if j == 6:
                ax.set_xlabel("Target time (s)")
                ax.axhline(timing[side]["threshold_mm"], color="gray", lw=.7, ls=":")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"WS20  /  seed {seed}   |   Recorded observations, one-step predictions")
    fig.savefig(out/f"seed_{seed}.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    root = args.checkpoint
    cfg = json.loads((root/"run.json").read_text())
    if (cfg["fields"] != FIELDS or cfg["fps"] != FPS or tuple(cfg["image_size"]) != SIZE
            or cfg["model"]["chunk_size"] != CHUNK or cfg["model"]["camera_names"] != CAMERAS):
        raise ValueError("Unexpected training schema")
    out = root/"offline_comparison"
    out.mkdir(exist_ok=True)
    os.environ["ACT_ACTION_DIM"] = "14"
    set_seed(cfg["seed"])
    with (root/"dataset_stats.pkl").open("rb") as f:
        stats = pickle.load(f)
    policy = ACTPolicy(cfg["model"], model_cfg=argparse.Namespace(**cfg["model"]))
    policy.load_state_dict(torch.load(root/"policy_best.ckpt", map_location="cpu", weights_only=True))
    policy.cuda().eval()
    samples, windows, timing = [], [], []
    for ep in cfg["episodes"]:
        if ep["seed"] not in cfg["val_seeds"]:
            continue
        path = Path(ep["path"])
        seed, q, a = read_episode(path)
        if seed != ep["seed"] or len(q) != ep["frames"]:
            raise ValueError(str(path))
        pred, stage = predict(policy, stats, path, q, cfg["batch"])
        samples.append((a, pred[:, 0], q, stage))
        idx = np.arange(0, len(q)-CHUNK+1, cfg["stride"])
        windows.append((a[idx[:, None]+np.arange(CHUNK)], pred[idx], q[idx, None]))
        y, p = a*SCALE, pred[:, 0]*SCALE
        for side, k in zip(("left", "right"), GRIP):
            threshold = (np.median(y[stage == 0, k])+np.median(y[stage == 4, k]))/2
            e, v = midpoint(y[:, k], threshold), midpoint(p[:, k], threshold)
            timing.append(dict(seed=seed, side=side, threshold_mm=threshold,
                               expert_s=None if e is None else (e+1)/FPS,
                               act_s=None if v is None else (v+1)/FPS,
                               delta_frames=None if e is None or v is None else v-e))
        plot(out, seed, stage, y, p, timing[-2:])
        with (out/f"seed_{seed}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["target_s", "observation_stage"]+[g+k for g in ("expert_", "act_") for k in LABELS])
            w.writerows([(i+1)/FPS, stage[i], *y[i], *p[i]] for i in range(len(y)))
        print(seed, compare(a, pred[:, 0], q), flush=True)
    a, p, q, stage = map(np.concatenate, zip(*samples))
    wa, wp, wq = map(np.concatenate, zip(*windows))
    if len(wa) != cfg["val_windows"]:
        raise ValueError("Validation window count changed")
    report = dict(frames=len(a), windows=len(wa), next_frame=compare(a,p,q),
                  training_protocol=compare(wa,wp,wq), closing_midpoint=timing,
                  by_stage={s: compare(a[stage==i],p[stage==i],q[stage==i])
                            for i,s in enumerate(STAGES)})
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
