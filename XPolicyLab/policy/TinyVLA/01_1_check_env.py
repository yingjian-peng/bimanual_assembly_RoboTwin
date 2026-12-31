"""检查 WS20 TinyVLA 训练入口。只导入模块，不下载权重、不启动训练。"""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here/"tinyvla"), str(here/"tinyvla/llava-pythia")]
print("Python", sys.version.split()[0], sys.executable)
failed = []
for name in ("torch", "torchvision", "numpy", "diffusers", "huggingface_hub", "transformers",
             "tokenizers", "peft", "accelerate", "safetensors", "tensorboard", "deepspeed"):
    try:
        module = importlib.import_module(name)
        print("[通过]", name, module.__version__)
    except Exception as exc:
        failed.append(name)
        print("[失败]", name, type(exc).__name__, exc)
if failed:
    raise SystemExit("请检查依赖 " + ", ".join(failed))

import torch
from train import patch_tinyvla
from ws20_stages import load_ws20
from llava_pythia.model.builder import load_pretrained_model

entry = patch_tinyvla(SimpleNamespace(xpl_bench_name="ws20", xpl_env_cfg_type="b0",
                                     xpl_action_type="joint", xpl_ckpt_name="grasp_stages"))
assert entry.load_data is load_ws20
print("[通过] TinyVLA 模型加载入口、训练入口和 WS20 分阶段数据加载器")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("当前训练配置需要 CUDA 和 BF16")
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
print("[通过] BF16 计算", torch.cuda.get_device_name(0))
