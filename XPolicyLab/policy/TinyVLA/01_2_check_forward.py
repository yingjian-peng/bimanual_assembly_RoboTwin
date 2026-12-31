"""离线检查 WS20 三视图、阶段文本和扩散动作头，不更新参数或执行动作。"""
from types import SimpleNamespace

import torch
import os
import train  # 设置本地 TinyVLA 的模块路径
from ws20_stages import CAMERAS, DATA, INSTRUCTIONS, load_ws20, configure_ws20, pretrained_dir
from data_utils.datasets import LlavaPythiaProcess
from data_utils.processor import DataCollatorForSupervisedDataset
from llava_pythia.model.language_model.pythia.llava_pythia import (
    LlavaPythiaConfig, LlavaPythiaForCausalLM,
)
from transformers import AutoTokenizer, CLIPImageProcessor, logging

BASE = pretrained_dir()
CHUNK = 16


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要支持 BF16 的 CUDA 环境")
    cfg = LlavaPythiaConfig.from_pretrained(BASE, local_files_only=True)
    cfg.action_head_type = "droid_diffusion"
    cfg.concat = "token_cat"
    cfg.action_dim = cfg.state_dim = 14
    configure_ws20(cfg, os.getenv("WS20_PREDICTION", "x0"), os.getenv("WS20_CONDITIONING", "stage"))
    print("目标", cfg.diffusion_prediction_type, "条件维度", cfg.state_dim)
    cfg.chunk_size = CHUNK
    cfg.use_cache = False
    logging.set_verbosity_error()
    model, info = LlavaPythiaForCausalLM.from_pretrained(
        BASE, config=cfg, local_files_only=True, use_safetensors=True,
        output_loading_info=True, _fast_init=False, torch_dtype=torch.bfloat16,
    )
    missing = [k for k in info["missing_keys"] if not k.startswith("embed_out.")]
    extra = [k for k in info["unexpected_keys"] if k != "embed_out.weight"]
    if missing or extra or info["mismatched_keys"] or info["error_msgs"]:
        raise RuntimeError(f"权重不匹配 {missing[:5]} {extra[:5]} {info['mismatched_keys'][:5]} {info['error_msgs']}")
    model.cuda().eval()
    print("视觉语言权重已加载，扩散动作头尚未训练")
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True,
                                               model_max_length=2048, padding_side="right")
    tokenizer.pad_token_id = 1
    opts = SimpleNamespace(image_processor=CLIPImageProcessor.from_pretrained(BASE, local_files_only=True),
                           image_aspect_ratio="pad", is_multimodal=True, mm_use_im_start_end=False)
    processor = LlavaPythiaProcess(opts, tokenizer)
    collate = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    _, val, _, _ = load_ws20([DATA], None, CAMERAS, 2, 2, CHUNK,
                             llava_pythia_process=processor, policy_class=cfg.action_head_type,
                             config={"action_args": cfg})
    seed, _, _, _, bounds = val.episodes[0]
    prompts = set()
    for stage, index in enumerate(bounds[:-1]):
        batch = collate([val[index]])
        if cfg.ws20_stage_conditioning:
            code = batch["states"][0, 14:]
            assert len(code) == 6 and code.count_nonzero() == 1 and code.argmax().item() == stage
        prompts.add(tuple(batch["input_ids"][0].tolist()))
        batch = {k: v.to("cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                 for k, v in batch.items()}
        loss = model(**batch).loss
        inputs = {k: batch[k] for k in ("input_ids", "attention_mask", "states",
                                       "images", "images_r", "images_top")}
        pred = model(**inputs, eval=True)
        if pred.shape != (1, CHUNK, 14) or not torch.isfinite(pred).all() or not torch.isfinite(loss):
            raise RuntimeError(f"阶段 {stage} 输出异常 {pred.shape} loss={loss.item()}")
        print(f"seed={seed} 阶段 {stage} {INSTRUCTIONS[stage]} 输出 {tuple(pred.shape)} loss={loss.item():.4f}")
    if len(prompts) != len(INSTRUCTIONS):
        raise RuntimeError("六阶段指令分词未能区分")
    print(f"六阶段前向检查通过，峰值显存 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
