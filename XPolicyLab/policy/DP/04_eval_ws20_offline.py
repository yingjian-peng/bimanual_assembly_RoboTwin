"""Compare WS20 DP predictions from recorded observations, without policy feedback."""
import argparse
import csv
import json
import importlib
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

train = importlib.import_module("03_train_ws20")
data = train.data
FPS = data.FPS
CHUNK = data.HORIZON - data.OBS + 1

STAGES = ["Hold", "Approach", "Lower", "Close", "Lift", "Return"]
GRIP = [6, 13]
ARM = [i for i in range(14) if i not in GRIP]
SCALE = np.full(14, 180 / np.pi)
SCALE[GRIP] = 80
LABELS = [f"{side}_{name}" for side in ("left", "right")
          for name in [*(f"J{i}_deg" for i in range(1, 7)), "gripper_mm"]]


@torch.inference_mode()
def predict(policy, path, q, batch):
    chunks = []
    with h5py.File(path) as f:
        stage = f["stage"][:].astype(int)
        # Decode each frame once. Clamp history to this episode's first frame.
        views = {}
        for key, camera in data.CAMERAS.items():
            stream = f[f"vision/{camera}/colors"]
            rgb = np.stack([data.read_rgb(stream, i) for i in range(len(q))])
            views[key] = torch.from_numpy(rgb).permute(0, 3, 1, 2)
    for start in range(0, len(q), batch):
        t = torch.arange(start, min(start + batch, len(q)))
        idx = (t[:, None] + torch.arange(1 - data.OBS, 1)).clamp_min(0)
        obs = {k: x[idx].cuda().float() / 255 for k, x in views.items()}
        obs["agent_pos"] = torch.from_numpy(q)[idx].cuda()
        chunks.append(policy.predict_action(obs)["action"].cpu().numpy())
    pred = np.concatenate(chunks)
    if pred.shape != (len(q), CHUNK, 14) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid model outputs: {path}")
    return pred, stage


def compare(target, pred, hold):
    out = {}
    for name, values in (("dp", pred), ("hold", hold)):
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
            ax.plot(t, pred[:, k], color="#dd5815", lw=1.3, ls="--", label="DP +1 frame")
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
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0, help="扩散采样随机种子")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch 必须为正整数")
    root = args.checkpoint
    cfg = json.loads((root/"run.json").read_text())
    expected = dict(fields=data.FIELDS, fps=FPS, cameras=data.CAMERAS, image_size=[320, 180],
                    horizon=data.HORIZON, obs_steps=data.OBS, action_steps=CHUNK, diffusion_steps=100)
    if any(cfg[key] != value for key, value in expected.items()):
        raise ValueError("训练配置与当前 DP 模型不匹配")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    out = root/"offline_comparison"
    out.mkdir(exist_ok=True)
    policy = train.build_policy()
    policy.load_state_dict(torch.load(root/"policy_best.pt", map_location="cpu", weights_only=True))
    policy.cuda().eval()
    torch.manual_seed(args.seed)
    samples, windows, timing = [], [], []
    for ep in cfg["episodes"]:
        if ep["seed"] not in cfg["val_seeds"]:
            continue
        path = Path(ep["path"])
        seed, n = data.check_episode(path, False)
        with h5py.File(path) as f:
            q, a = (data.read_vectors(f, group, n) for group in ("state", "action"))
        if seed != ep["seed"] or len(q) != ep["frames"]:
            raise ValueError(str(path))
        pred, stage = predict(policy, path, q, args.batch)
        samples.append((a, pred[:, 0], q, stage))
        idx = np.arange(0, len(q)-CHUNK+1, cfg["stride"])
        windows.append((a[idx[:, None]+np.arange(CHUNK)], pred[idx], q[idx, None]))
        y, p = a*SCALE, pred[:, 0]*SCALE
        for side, k in zip(("left", "right"), GRIP):
            threshold = (np.median(y[stage == 0, k])+np.median(y[stage == 4, k]))/2
            e, v = midpoint(y[:, k], threshold), midpoint(p[:, k], threshold)
            timing.append(dict(seed=seed, side=side, threshold_mm=threshold,
                               expert_s=None if e is None else (e+1)/FPS,
                               dp_s=None if v is None else (v+1)/FPS,
                               delta_frames=None if e is None or v is None else v-e))
        plot(out, seed, stage, y, p, timing[-2:])
        with (out/f"seed_{seed}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["target_s", "observation_stage"]+[g+k for g in ("expert_", "dp_") for k in LABELS])
            w.writerows([(i+1)/FPS, stage[i], *y[i], *p[i]] for i in range(len(y)))
        print(seed, compare(a, pred[:, 0], q), flush=True)
    a, p, q, stage = map(np.concatenate, zip(*samples))
    wa, wp, wq = map(np.concatenate, zip(*windows))
    if len(a) != sum(e["frames"] for e in cfg["episodes"] if e["seed"] in cfg["val_seeds"]):
        raise ValueError("验证帧数异常")
    report = dict(sampling_seed=args.seed, batch=args.batch, frames=len(a), windows=len(wa),
                  next_frame=compare(a,p,q), six_steps=compare(wa,wp,wq), closing_midpoint=timing,
                  by_stage={s: compare(a[stage==i],p[stage==i],q[stage==i])
                            for i,s in enumerate(STAGES)})
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("单步 MAE", report["next_frame"])
    print("完整六步窗口 MAE", report["six_steps"])
    print("结果目录", out)


if __name__ == "__main__":
    main()
