"""只读诊断 WS20 DP 权重，在检查点目录写入 diagnosis.json。"""
import argparse
import importlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from diffusers import DDIMScheduler

offline = importlib.import_module("04_eval_ws20_offline")
data = offline.data


def metric(delta):
    err = delta.abs().cpu().numpy() * offline.SCALE
    return dict(arm_deg=float(err[..., offline.ARM].mean()),
                gripper_mm=float(err[..., offline.GRIP].mean()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    root = parser.parse_args().checkpoint
    cfg = json.loads((root / "run.json").read_text())
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = offline.train.build_policy()
    model.load_state_dict(torch.load(root / "policy_best.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    assert (cfg["obs_steps"], cfg["horizon"], cfg["action_steps"], cfg["diffusion_steps"]) == (3, 8, 6, 100)
    assert cfg["fields"] == data.FIELDS and cfg["cameras"] == data.CAMERAS
    rows, samples, train_q, train_a = [], [], [], []
    for ep in cfg["episodes"]:
        path = Path(ep["path"])
        seed, n = data.check_episode(path, False)
        assert seed == ep["seed"] and n == ep["frames"]
        with h5py.File(path) as f:
            q, a = (data.read_vectors(f, k, n) for k in ("state", "action"))
            if seed not in cfg["val_seeds"]:
                train_q.append(q)
                train_a.append(a)
            streams = {k: f[f"vision/{v}/colors"] for k, v in data.CAMERAS.items()}
            stages = f["stage"][:]
            for stage in range(6):
                frames = np.flatnonzero(stages == stage)
                candidates = frames[frames % cfg["stride"] == 0]
                t = int(candidates[len(candidates) // 2])
                sample = data.window(streams, q, a, t, uint8=True)
                np.testing.assert_array_equal(sample["action"][2], a[t])
                samples.append(sample)
                rows.append([seed, stage, t])
    report = {"seed_stage_frame": rows}
    val = torch.tensor([s in cfg["val_seeds"] for s, _, _ in rows], device="cuda")
    for key, values in (("agent_pos", train_q), ("action", train_a)):
        x = torch.from_numpy(np.concatenate(values)).cuda()
        norm = model.normalizer[key]
        z = norm.normalize(x)
        bounds = torch.stack([z.amin(0), z.amax(0)])
        report[key] = dict(roundtrip_max=float((norm.unnormalize(z) - x).abs().max()),
                           limits_error=float((bounds - z.new_tensor([[-1], [1]])).abs().max()))
    print("归一化", report["agent_pos"], report["action"], flush=True)
    features = []
    for batch in torch.utils.data.DataLoader(samples, batch_size=16):
        obs = {k: v.cuda().float() / 255 if k in data.CAMERAS else v.cuda()
               for k, v in batch["obs"].items()}
        normalized = model.normalizer.normalize(obs)
        x = model.obs_encoder({k: v.flatten(0, 1) for k, v in normalized.items()})
        features.append(x.reshape(len(x) // data.OBS, data.OBS, -1))
        if len(features) == 1:
            first = obs
    cond = torch.cat(features)
    assert model.obs_encoder.low_dim_keys == ["agent_pos"]
    target = torch.tensor(np.stack([s["action"] for s in samples]), device="cuda")
    action = model.normalizer["action"]
    scheduler = model.noise_scheduler

    def predict(c, seed=123):
        torch.manual_seed(seed)
        empty = target.new_zeros((len(c), data.HORIZON, 14))
        z = model.conditional_sample(empty, torch.zeros_like(empty, dtype=torch.bool),
                                     global_cond=c.flatten(1))
        return action.unnormalize(z)[:, 2]

    # Verify cached features reproduce the public policy API with identical noise.
    torch.manual_seed(123)
    reference = model.predict_action(first)["action"][:, 0]
    replay = predict(cond[:len(reference)])
    torch.testing.assert_close(reference, replay, atol=1e-5, rtol=1e-5)
    assert scheduler.timesteps.tolist() == list(range(99, -1, -1))
    report["api_replay_max"] = float((reference - replay).abs().max())
    y = target[:, 2]
    pred = predict(cond)
    report["train"] = metric((pred-y)[~val])
    report["validation"] = metric((pred-y)[val])
    print("训练与验证", report["train"], report["validation"], flush=True)
    # Rotate by three stages inside each episode and replay the same DDPM noise.
    swap = cond.reshape(-1, 6, *cond.shape[1:]).roll(3, 1).reshape_as(cond)
    for name, cols in (("images", slice(None, -14)), ("state", slice(-14, None)),
                       ("all", slice(None))):
        changed = cond.clone()
        changed[..., cols] = swap[..., cols]
        p = predict(changed)
        report[name] = dict(change=metric(p-pred), mae=metric(p-y))
        print(name, report[name], flush=True)
    report["new_noise_change"] = metric(predict(cond, 124)-pred)
    i = next(i for i, (s, stage, _) in enumerate(rows) if s == cfg["val_seeds"][0] and stage == 0)
    repeated = predict(cond[i:i+1].expand(32, -1, -1))
    report["static_32"] = dict(seed=rows[i][0], frame=rows[i][2], mae=metric(repeated-y[i]),
                               mean_bias_abs=metric(repeated.mean(0)-y[i]),
                               mean_std=metric(repeated.std(0)))
    # DDIM eta=0 removes additional per-step noise, retaining the same initial noise.
    model.noise_scheduler = DDIMScheduler.from_config(scheduler.config)
    for name, full, static in (("ddpm", pred, repeated),
                               ("ddim", predict(cond), predict(cond[i:i+1].expand(32, -1, -1)))):
        report[name] = dict(mae=metric(full-y), val_mae=metric((full-y)[val]),
                            static_std=metric(static.std(0)))
        print(name, report[name], flush=True)
    model.noise_scheduler = scheduler
    # Known-noise control: isolate the scheduler's x0 conversion from network error.
    clean = action.normalize(target)
    report["denoising"] = {}
    torch.manual_seed(321)
    noise = torch.randn_like(clean)
    for step in (5, 50, 90, 99):
        t = torch.full((len(clean),), step, device="cuda", dtype=torch.long)
        noisy = scheduler.add_noise(clean, noise, t)
        eps = model.model(noisy, t, global_cond=cond.flatten(1))
        def reconstruct(e):
            z = scheduler.step(e, step, noisy).pred_original_sample
            return metric(action.unnormalize(z)[:, 2] - y)
        report["denoising"][step] = dict(known_noise=reconstruct(noise), model=reconstruct(eps),
                                        noise_mse=float((eps-noise).square().mean()))
    (root / "diagnosis.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("采样变化", report["new_noise_change"], "静止帧", report["static_32"])
    print(report["denoising"])


if __name__ == "__main__":
    main()
