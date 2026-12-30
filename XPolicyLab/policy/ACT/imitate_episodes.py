import csv
import os

# Set rendering backend for MuJoCo
os.environ["MUJOCO_GL"] = "egl"

import torch
import numpy as np
import pickle
import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tqdm import tqdm
from einops import rearrange

from utils import load_data  # data functions
from utils import set_seed
from detr.act_policy import ACTPolicy, CNNMLPPolicy

import IPython

e = IPython.embed

def main(args):
    set_seed(1)
    # command line parameters
    ckpt_dir = args["ckpt_dir"]
    policy_class = args["policy_class"]
    onscreen_render = args["onscreen_render"]
    ckpt_setting = args["ckpt_setting"]
    batch_size_train = args["batch_size"]
    batch_size_val = args["batch_size"]
    num_epochs = args["num_epochs"]

    # get task parameters
    from constants import TASK_CONFIGS

    task_config = TASK_CONFIGS[ckpt_setting]
    dataset_dir = task_config["dataset_dir"]
    num_episodes = task_config["num_episodes"]
    episode_len = task_config["episode_len"]
    camera_names = task_config["camera_names"]

    # fixed parameters
    state_dim = int(os.environ.get("ACT_ACTION_DIM"))
    lr_backbone = 1e-5
    backbone = "resnet18"
    if policy_class == "ACT":
        enc_layers = 4
        dec_layers = 7
        nheads = 8
        policy_config = {
            "lr": args["lr"],
            "num_queries": args["chunk_size"],
            "kl_weight": args["kl_weight"],
            "hidden_dim": args["hidden_dim"],
            "dim_feedforward": args["dim_feedforward"],
            "lr_backbone": lr_backbone,
            "backbone": backbone,
            "enc_layers": enc_layers,
            "dec_layers": dec_layers,
            "nheads": nheads,
            "camera_names": camera_names,
        }
    elif policy_class == "CNNMLP":
        policy_config = {
            "lr": args["lr"],
            "lr_backbone": lr_backbone,
            "backbone": backbone,
            "num_queries": 1,
            "camera_names": camera_names,
        }
    else:
        raise NotImplementedError

    config = {
        "num_epochs": num_epochs,
        "ckpt_dir": ckpt_dir,
        "episode_len": episode_len,
        "state_dim": state_dim,
        "lr": args["lr"],
        "policy_class": policy_class,
        "onscreen_render": onscreen_render,
        "policy_config": policy_config,
        "ckpt_setting": ckpt_setting,
        "seed": args["seed"],
        "temporal_agg": args["temporal_agg"],
        "camera_names": camera_names,
        "save_freq": args['save_freq']
    }

    train_dataloader, val_dataloader, stats, _ = load_data(dataset_dir, num_episodes, camera_names, batch_size_train,
                                                           batch_size_val)

    # save dataset stats
    if not os.path.isdir(ckpt_dir):
        os.makedirs(ckpt_dir)
    stats_path = os.path.join(ckpt_dir, f"dataset_stats.pkl")
    with open(stats_path, "wb") as f:
        pickle.dump(stats, f)
    train_bc(train_dataloader, val_dataloader, config)


def make_policy(policy_class, policy_config):
    if policy_class == "ACT":
        policy = ACTPolicy(policy_config)
    elif policy_class == "CNNMLP":
        policy = CNNMLPPolicy(policy_config)
    else:
        raise NotImplementedError
    return policy


def make_optimizer(policy_class, policy):
    if policy_class == "ACT":
        optimizer = policy.configure_optimizers()
    elif policy_class == "CNNMLP":
        optimizer = policy.configure_optimizers()
    else:
        raise NotImplementedError
    return optimizer


def get_image(ts, camera_names):
    curr_images = []
    for cam_name in camera_names:
        curr_image = rearrange(ts.observation["images"][cam_name], "h w c -> c h w")
        curr_images.append(curr_image)
    curr_image = np.stack(curr_images, axis=0)
    curr_image = torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)
    return curr_image

def forward_pass(data, policy):
    image_data, qpos_data, action_data, is_pad = data
    image_data, qpos_data, action_data, is_pad = (
        image_data.cuda(),
        qpos_data.cuda(),
        action_data.cuda(),
        is_pad.cuda(),
    )
    return policy(qpos_data, image_data, action_data, is_pad)


def train_bc(train_dataloader, val_dataloader, config, *, policy=None):
    num_epochs = config["num_epochs"]
    ckpt_dir = config["ckpt_dir"]
    seed = config["seed"]
    policy_class = config["policy_class"]
    policy_config = config["policy_config"]

    set_seed(seed)

    if policy is None:
        policy = make_policy(policy_class, policy_config)
    policy.cuda()
    optimizer = make_optimizer(policy_class, policy)

    torch.cuda.reset_peak_memory_stats()
    best_loss, best_epoch = float("inf"), None
    history = []
    with open(os.path.join(ckpt_dir, "metrics.csv"), "w", newline="") as log:
        for epoch in tqdm(range(1, num_epochs + 1)):
            train = run_epoch(train_dataloader, policy, optimizer)
            # Validate the exact weights that will be saved for this epoch.
            with torch.inference_mode():
                val = run_epoch(val_dataloader, policy)

            row = {"epoch": epoch}
            for split, metrics in (("train", train), ("val", val)):
                row.update({f"{split}_{key}": value for key, value in metrics.items()})
            row["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            row["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
            if epoch == 1:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            history.append(row)
            summary = " | ".join(
                f"{key}: train={train[key]:.6f} val={val[key]:.6f}" for key in train
            )
            tqdm.write(f"Epoch {epoch}/{num_epochs} | {summary} | "
                       f"peak reserved {row['peak_reserved_mib']:.0f} MiB")

            if val["loss"] < best_loss:
                best_loss, best_epoch = val["loss"], epoch
                path = os.path.join(ckpt_dir, "policy_best.ckpt")
                torch.save(policy.state_dict(), path + ".tmp")
                os.replace(path + ".tmp", path)

            if epoch % config["save_freq"] == 0:
                name = f"policy_epoch_{epoch}_seed_{seed}.ckpt"
                torch.save(policy.state_dict(), os.path.join(ckpt_dir, name))
            if epoch == 1 or epoch % 10 == 0 or epoch == num_epochs:
                plot_metrics(history, list(train), ckpt_dir)

    torch.save(policy.state_dict(), os.path.join(ckpt_dir, "policy_last.ckpt"))
    print(f"Best validation loss {best_loss:.6f} at epoch {best_epoch}")


def run_epoch(loader, policy, optimizer=None):
    """Average by sample count so a short final batch has the correct weight."""
    policy.train(optimizer is not None)
    totals = {}
    count = 0
    for data in loader:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        metrics = forward_pass(data, policy)
        if optimizer is not None:
            metrics["loss"].backward()
            optimizer.step()
        batch_size = data[0].shape[0]
        count += batch_size
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0) + value.detach() * batch_size
    return {key: value.item() / count for key, value in totals.items()}


def plot_metrics(history, keys, ckpt_dir):
    keys = ["loss"] + [key for key in keys if key != "loss"]
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4), squeeze=False)
    epochs = [row["epoch"] for row in history]
    for ax, key in zip(axes[0], keys):
        for split in ("train", "val"):
            values = [row[f"{split}_{key}"] for row in history]
            ax.plot(epochs, values, label=split, marker="." if len(history) < 20 else None)
        ax.set(title=key.upper(), xlabel="Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ckpt_dir, "loss_curves.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench_name", type=str)
    parser.add_argument("--task_name", type=str)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--onscreen_render", action="store_true")
    parser.add_argument("--ckpt_dir", action="store", type=str, help="ckpt_dir", required=True)
    parser.add_argument(
        "--policy_class",
        action="store",
        type=str,
        help="policy_class, capitalize",
        required=True,
    )
    parser.add_argument("--ckpt_setting", action="store", type=str, help="ckpt_setting", required=True)
    parser.add_argument("--batch_size", action="store", type=int, help="batch_size", required=True)
    parser.add_argument("--seed", action="store", type=int, help="seed", required=True)
    parser.add_argument("--num_epochs", action="store", type=int, help="num_epochs", required=True)
    parser.add_argument("--lr", action="store", type=float, help="lr", required=True)

    # for ACT
    parser.add_argument("--kl_weight", action="store", type=int, help="KL Weight", required=False)
    parser.add_argument("--chunk_size", action="store", type=int, help="chunk_size", required=False)
    parser.add_argument("--hidden_dim", action="store", type=int, help="hidden_dim", required=False)
    parser.add_argument("--save_freq", action="store", type=int, help="save ckpt frequency", required=False, default=6000)
    parser.add_argument(
        "--dim_feedforward",
        action="store",
        type=int,
        help="dim_feedforward",
        required=False,
    )
    parser.add_argument("--temporal_agg", action="store_true")

    main(vars(parser.parse_args()))
