"""WS20 TinyVLA 闭环。模型每次只执行当前指令的首步动作，状态机不写关节目标。"""
import argparse
import importlib.util
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ws20_stages import INSTRUCTIONS, CAMERAS, StageMachine, condition_state

HERE = Path(__file__).resolve().parent


def simulation():
    # 复用同一套 SAPIEN 碰撞、接触、相机和诊断，不加载 DP 模型。
    spec = importlib.util.spec_from_file_location("ws20_sim", HERE.parent/"DP/05_eval_ws20_closed_loop.py")
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    return sim


class TinyPolicy:
    def __init__(self, path, base, x0_head=None):
        stats = path/"dataset_stats.pkl"
        if not stats.exists():
            stats = path.parent/"dataset_stats.pkl"
        with stats.open("rb") as f:
            self.stats = pickle.load(f)
        if tuple(self.stats.get("instructions", ())) != INSTRUCTIONS or tuple(self.stats["cameras"]) != CAMERAS:
            raise ValueError("需要 WS20 六阶段训练的权重和统计量")
        sys.path[:0] = [str(HERE/"tinyvla"), str(HERE/"tinyvla/llava-pythia")]
        from llava_pythia.model.builder import load_pretrained_model
        from data_utils.datasets import LlavaPythiaProcess
        # WS20 的视觉投影层在 FP16 下可能溢出，按训练精度加载并合并 LoRA。
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        tokenizer, self.model, processor, _ = load_pretrained_model(
            str(path), str(base), path.name, torch_dtype=dtype)
        self.stage_conditioning = getattr(self.model.config, "ws20_stage_conditioning", False)
        if self.stage_conditioning != self.stats.get("ws20_stage_conditioning", False):
            raise ValueError("检查点与统计文件的阶段编码设置不一致")
        if x0_head is not None:
            if self.stage_conditioning or self.model.noise_scheduler.config.prediction_type != "epsilon":
                raise ValueError("--x0-head 仅用于原始 epsilon 模型的独立实验动作头")
            self.model.embed_out.load_state_dict(torch.load(x0_head, map_location="cpu", weights_only=True))
            self.model.noise_scheduler.register_to_config(prediction_type="sample")
        self.model.eval()
        print("扩散目标", self.model.noise_scheduler.config.prediction_type, "阶段编码", self.stage_conditioning)
        tokenizer.pad_token_id = 1
        opts = SimpleNamespace(image_processor=processor, image_aspect_ratio="pad",
                               is_multimodal=True, mm_use_im_start_end=False)
        self.processor = LlavaPythiaProcess(opts, tokenizer)

    def __call__(self, images, state, instruction):
        stats = self.stats
        q = (state.reshape(14) - stats["qpos_mean"]) / stats["qpos_std"]
        q = condition_state(q, instruction, self.stage_conditioning)
        # 与训练共用图像处理、提示词模板和分词。占位动作不会传入模型。
        sample = self.processor.forward_process(dict(image=images.cpu(), raw_lang=instruction,
                    state=torch.from_numpy(q), action=None, is_pad=None))
        ids = sample["input_ids"][None].to(self.model.device)
        views = {k: sample[v].to(self.model.device, dtype=self.model.dtype)
                 for k, v in zip(("images", "images_r", "images_top"), ("image", "image_r", "image_top"))}
        prediction = self.model(input_ids=ids, attention_mask=ids.ne(1), **views, eval=True,
                                states=sample["state"][None].to(self.model.device, dtype=self.model.dtype))
        first = prediction[0, 0].float().cpu().numpy()
        if first.shape != (14,):
            raise ValueError("TinyVLA 动作维度不匹配")
        return (stats["action_min"] + (first+1)*.5*(stats["action_max"]-stats["action_min"])).reshape(2, 7)


class Controller:
    def __init__(self, policy, cfg, timeout):
        self.machine = StageMachine(cfg, timeout)
        self.policy = policy

    def __call__(self, images, state, *, diag, physics, initial, home, step, cameras):
        offset, height, tilt, raised = [], [], [], []
        for i, (side, name) in enumerate(diag.assignment.items()):
            tcp = diag.tcp(side)
            obj = diag.parts.clips[name].connector.pose.to_transformation_matrix()
            offset.append(1000*np.linalg.norm(tcp[:2, 3] - obj[:2, 3]))
            height.append(1000*(tcp[2, 3]-diag.table))
            tilt.append(diag.angle(tcp[:3, 2], obj[:3, 2]))
            raised.append(1000*(obj[2, 3]-initial[i]))
        instruction = self.machine.update(home_deg=np.degrees(abs(state[:, :6]-home)).max(),
                         offset=offset, height=np.array(height), tilt=tilt, opening=state[:, 6]*80,
                         forces=physics.normal, raised=raised)
        if instruction is None:
            return None
        if self.machine.age == 1:
            print(f"第 {step+1} 步，阶段 {self.machine.stage}  {instruction}", flush=True)
        return self.policy(images[[cameras.index(k) for k in CAMERAS]], state, instruction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--x0-head", type=Path, help="旧实验单独训练的 x0 动作头文件")
    parser.add_argument("--base", type=Path, help="预训练 VLM 目录")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--timeout", type=int, default=150)
    parser.add_argument("--view", default="overview", choices=["overview","front","close","left","right"])
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--lift-tolerance-mm", type=float, default=.5)
    args = parser.parse_args()
    if args.steps < 1 or args.timeout < 30 or not 0 <= args.lift_tolerance_mm <= 1.7:
        parser.error("检查步数、阶段超时和上提容差")
    if not args.checkpoint.is_dir():
        parser.error("需要已训练的 TinyVLA WS20 检查点")
    experiment = args.checkpoint if (args.checkpoint/"dataset_stats.pkl").exists() else args.checkpoint.parent
    base = args.base or experiment/"pretrained_vlm"
    sim = simulation()
    cfg = json.loads((sim.ROOT/"ws20.json").read_text())["grasp_preview"]
    policy = TinyPolicy(args.checkpoint, base, args.x0_head)
    torch.manual_seed(args.sampling_seed)
    return sim.run_simulation(args, Controller(policy, cfg, args.timeout), "TinyVLA")


if __name__ == "__main__":
    raise SystemExit(main())
