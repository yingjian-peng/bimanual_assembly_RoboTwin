"""使用 WS20 三视角 HDF5 训练 Diffusion Policy。"""
import argparse
import copy
import csv
import shutil
import importlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.vision.model_getter import get_resnet
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy

data = importlib.import_module("02_check_dataset")


def build_policy():
    obs = {key: dict(shape=[3, 180, 320], type="rgb") for key in data.CAMERAS}
    obs["agent_pos"] = dict(shape=[14], type="low_dim")
    meta = dict(obs=obs, action=dict(shape=[14]))
    encoder = MultiImageObsEncoder(meta, get_resnet("resnet18"), use_group_norm=True,
                                   imagenet_norm=True)
    scheduler = DDPMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2",
                              prediction_type="epsilon")
    return DiffusionUnetImagePolicy(meta, scheduler, encoder, horizon=data.HORIZON,
                                    n_action_steps=6, n_obs_steps=data.OBS,
                                    diffusion_step_embed_dim=128)


def load_windows(episodes, stride):
    # 缓存采样窗口的 uint8 图像，组批后才在 GPU 转浮点。
    samples, states, actions = [], [], []
    for path, seed, n in episodes:
        with h5py.File(path, "r") as f:
            q, a = (data.read_vectors(f, group, n) for group in ("state", "action"))
            states.append(q)
            actions.append(a)
            streams = {k: f[f"vision/{cam}/colors"] for k, cam in data.CAMERAS.items()}
            for t in range(0, n, stride):
                sample = data.window(streams, q, a, t, uint8=True)
                samples.append(sample)
        print(f"已加载 seed={seed}，累计 {len(samples)} 个窗口", flush=True)
    return samples, dict(agent_pos=np.concatenate(states), action=np.concatenate(actions))


def run_epoch(model, loader, optimizer=None, ema=None):
    model.train(optimizer is not None)
    total = 0.
    for batch in loader:
        obs = batch["obs"]
        for key, x in obs.items():
            obs[key] = x.cuda().float() / 255 if key in data.CAMERAS else x.cuda()
        batch["action"] = batch["action"].cuda()
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("去噪损失出现 NaN 或 Inf")
        if optimizer is not None:
            loss.backward()
            optimizer.step()
            ema.step(model)
        total += loss.item() * len(batch["action"])
    return total / len(loader.dataset)


def save_atomic(obj, path):
    temp = path.with_suffix(".tmp")
    try:
        torch.save(obj, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_resume(source, config):
    old = json.loads((source / "run.json").read_text())
    for key, value in config.items():
        if key != "epochs" and old[key] != value:
            raise ValueError(f"续训配置不匹配: {key}")
    with (source / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    path = source / "resume.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        epoch = state["epoch"]
    else:
        epoch = old["epochs"]
        state = None
        if not (source / "policy_last.pt").is_file() or len(rows) != epoch:
            raise ValueError("没有完整断点或已结束训练的 policy_last.pt")
    if not 0 < epoch < config["epochs"]:
        raise ValueError(f"--epochs 是目标总代数，必须大于已完成的 {epoch} 代")
    if [int(row["epoch"]) for row in rows[:epoch]] != list(range(1, epoch + 1)):
        raise ValueError("训练日志与已保存的代数不一致")
    return epoch, rows[:epoch], state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--resume", type=Path, help="来源实验目录，优先恢复完整断点，否则从末代 EMA 权重继续")
    parser.add_argument("--save-every", type=int, default=10, help="完整断点保存周期（代）")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出目录已存在。请指定新目录，使用 --resume 旧目录 继续训练")
    if min(args.epochs, args.batch, args.stride, args.save_every) < 1:
        parser.error("epochs、batch、stride、save-every 必须为正整数")
    if args.resume and not (args.resume / "run.json").is_file():
        parser.error("续训来源缺少 run.json")
    if not torch.cuda.is_available():
        parser.error("需要 CUDA")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    episodes = [(p, *data.check_episode(p, False))
                for p in sorted(args.data.rglob("episode_*/episode_*.hdf5"))]
    seeds = sorted({s for _, s, _ in episodes})
    if len(seeds) < 2:
        parser.error("需要至少两个不同的 seed")
    val_seeds = seeds[-max(1, len(seeds) // 5):]
    train, stats = load_windows([e for e in episodes if e[1] not in val_seeds], args.stride)
    val, _ = load_windows([e for e in episodes if e[1] in val_seeds], args.stride)
    train_loader = DataLoader(train, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val, batch_size=args.batch)
    model = build_policy()
    model.normalizer.fit(stats, mode="limits")
    for key in data.CAMERAS:
        model.normalizer[key] = SingleFieldLinearNormalizer.create_identity()
    out = args.output
    config = dict(data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch,
                  stride=args.stride, seed=0, val_seeds=val_seeds, cameras=data.CAMERAS,
                  fields=data.FIELDS, fps=data.FPS, horizon=data.HORIZON, obs_steps=data.OBS,
                  action_steps=6, image_size=[320, 180], diffusion_steps=100, lr=1e-4,
                  train_windows=len(train), val_windows=len(val),
                  episodes=[dict(path=str(p.resolve()), seed=s, frames=n) for p, s, n in episodes])
    start, history, state = 0, [], None
    if args.resume:
        start, history, state = read_resume(args.resume, config)
        mode = "full" if state is not None else "ema_restart"
        config.update(resume_from=str(args.resume.resolve()), resume_mode=mode, start_epoch=start)
        weights = state["model"] if state is not None else torch.load(
            args.resume / "policy_last.pt", map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(weights)
        print(f"从第 {start} 代继续，模式 {mode}，目标 {args.epochs} 代", flush=True)
    model.cuda()
    ema = EMAModel(copy.deepcopy(model), power=0.75)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.95, 0.999), weight_decay=1e-6)
    if state is not None:
        ema.averaged_model.load_state_dict(state["ema"])
        ema.averaged_model.cuda()  # 加载时归一化模块会重新创建 CPU 参数
        ema.optimization_step = state["ema_step"]
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    out.mkdir(parents=True)
    if state is not None:
        save_atomic(state["best"], out / "policy_best.pt")
        del state
    elif args.resume:
        shutil.copyfile(args.resume / "policy_best.pt", out / "policy_best.pt")
    config["save_every"] = args.save_every
    (out / "run.json").write_text(json.dumps(config, indent=2))
    best = min((float(row["val_loss"]) for row in history), default=float("inf"))
    with (out / "metrics.csv").open("w") as log:
        print("epoch,train_loss,val_loss", file=log)
        for row in history:
            print(row["epoch"], row["train_loss"], row["val_loss"], sep=",", file=log)
        for epoch in range(start + 1, args.epochs + 1):
            train_loss = run_epoch(model, train_loader, optimizer, ema)
            # 固定验证噪声，避免不同轮次的随机采样影响权重选择。
            with torch.no_grad(), torch.random.fork_rng():
                torch.manual_seed(42)
                val_loss = run_epoch(ema.averaged_model, val_loader)
            print(f"{epoch},{train_loss},{val_loss}", file=log, flush=True)
            print(f"Epoch {epoch}/{args.epochs} train={train_loss:.6f} val={val_loss:.6f}", flush=True)
            if val_loss < best:
                best = val_loss
                save_atomic(ema.averaged_model.state_dict(), out / "policy_best.pt")
            if epoch % args.save_every == 0 or epoch == args.epochs:
                save_atomic(ema.averaged_model.state_dict(), out / "policy_last.pt")
                save_atomic(dict(epoch=epoch, model=model.state_dict(), ema=ema.averaged_model.state_dict(),
                                 ema_step=ema.optimization_step, optimizer=optimizer.state_dict(),
                                 cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                                 best=torch.load(out / "policy_best.pt", map_location="cpu",
                                                 weights_only=True, mmap=True)), out / "resume.pt")
                print(f"已保存第 {epoch} 代完整断点", flush=True)
    print(f"训练完成，最佳验证损失 {best:.6f}，权重目录 {out}")


if __name__ == "__main__":
    main()
