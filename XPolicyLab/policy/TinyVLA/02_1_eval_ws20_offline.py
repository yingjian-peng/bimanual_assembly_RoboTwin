"""用闭环策略抽测 WS20 验证集首步预测，分别改变文本和扩散采样种子。"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from ws20_stages import INSTRUCTIONS, StageDataset, read_episode, split_episodes, training_stats


def arm_deg(delta):
    return float(np.degrees(np.abs(delta.reshape(2, 7)[:, :6])).mean())


def summarize(rows):
    return {key: float(np.mean([row[key] for row in rows]))
            for key in ("joint_mae_deg", "opening_mae_mm", "hold_joint_mae_deg")}


@torch.inference_mode()
def evaluate(path, x0_head=None):
    torch.set_num_threads(2)
    policy = importlib.import_module("03_eval_ws20_closed_loop").TinyPolicy(
        path, path.parent / "pretrained_vlm", x0_head)
    episode_path = policy.stats.get("overfit_episode")
    if episode_path:
        train = val = [read_episode(Path(episode_path))]
        print(f"单轨迹拟合评估，使用训练轨迹全部 {len(train[0][2])} 帧，不能衡量泛化")
    else:
        train, val = split_episodes()
    stats = training_stats(train)
    for key in ("qpos_mean", "qpos_std", "action_min", "action_max"):
        np.testing.assert_allclose(policy.stats[key], stats[key], rtol=1e-6, atol=1e-7)
    saved = torch.load(x0_head or path / "non_lora_trainables.bin", map_location="cpu",
                       weights_only=True, mmap=True)
    head = policy.model.embed_out.state_dict()
    for name, tensor in head.items():
        ref = saved[name if x0_head else "base_model.model.embed_out." + name]
        if not torch.equal(tensor.cpu(), ref.to(tensor.dtype)):
            raise ValueError(f"动作头加载异常 {name}")
    del saved
    print(f"动作头 {len(head)} 项与归一化统计量已核对")
    scheduler = policy.model.noise_scheduler
    scheduler.set_timesteps(policy.model.num_inference_timesteps)
    x0 = scheduler.config.prediction_type == "sample"
    if scheduler.config.prediction_type not in ("epsilon", "sample"):
        raise ValueError("不支持的扩散目标")
    # 用已知噪声模拟理想预测，验证该时间表能从加噪动作还原原动作。
    clean = torch.linspace(-0.9, 0.9, 16*14).reshape(1, 16, 14)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(0))
    noisy = scheduler.add_noise(clean, noise, scheduler.timesteps[:1])
    for step in scheduler.timesteps:
        noisy = scheduler.step(clean if x0 else noise, step, noisy, use_clipped_model_output=x0).prev_sample
    torch.testing.assert_close(noisy, clean, atol=1e-5, rtol=0)
    print("DDIM 已知噪声还原测试通过", scheduler.timesteps.tolist())

    def predict(image, state, text):
        action = policy(image, state, text).reshape(14)
        if not np.isfinite(action).all():
            raise ValueError("动作含非有限值")
        return action

    torch.manual_seed(0)
    rows = []
    for episode in val:
        seed, _, q, a, bounds = episode
        dataset = StageDataset([episode], stats, 16)
        for stage, (start, end) in enumerate(zip(bounds, bounds[1:])):
            frames = range(start, end) if episode_path else np.linspace(start, end-1, 3, dtype=int)
            for t in frames:
                sample = dataset[t]
                pred = predict(sample["image"], q[t], sample["raw_lang"])
                error = pred - a[t]
                rows.append(dict(seed=seed, stage=stage, frame=int(t),
                                 joint_mae_deg=arm_deg(error),
                                 opening_mae_mm=float(np.abs(error[[6, 13]]).mean()*80),
                                 hold_joint_mae_deg=arm_deg(q[t]-a[t])))
    controls = []
    image = StageDataset(val, stats, 16)[0]["image"]
    seed, _, q, a, _ = val[0]
    for n in range(5):
        outputs = []
        for text in INSTRUCTIONS:
            torch.manual_seed(n)
            outputs.append(predict(image, q[0], text))
        if n == 0:
            baseline = outputs[0]
        controls.append(dict(sampling_seed=n, joint_mae_deg=arm_deg(outputs[0]-a[0]),
                             language_delta_deg=float(np.mean([arm_deg(y-outputs[0]) for y in outputs[1:]])),
                             noise_delta_deg=arm_deg(outputs[0]-baseline)))
    result = dict(prediction_type=scheduler.config.prediction_type, stage_conditioning=policy.stage_conditioning,
                  checkpoint=path.name, dtype=str(policy.model.dtype), summary=summarize(rows),
                  stages=[summarize([r for r in rows if r["stage"] == i]) for i in range(6)],
                  control_scene=seed, controls=controls, samples=rows,
                  overfit_episode=episode_path)
    dest = x0_head.with_suffix(".offline.json") if x0_head else path / "ws20_offline.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["summary"], controls, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--x0-head", type=Path, help="配套的独立 x0 实验头")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.x0_head)
