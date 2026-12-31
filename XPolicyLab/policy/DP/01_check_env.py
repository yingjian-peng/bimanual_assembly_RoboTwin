"""检查 WS20 Diffusion Policy 的运行环境，不安装依赖或启动仿真。"""
import importlib
import importlib.metadata
from pathlib import Path
import site
import sys


def check_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch 未检测到 CUDA 设备")
    x = torch.ones((16, 16), device="cuda")
    if not torch.all(x @ x == 16).item():
        raise RuntimeError("CUDA 矩阵计算结果异常")
    print(f"[通过] {torch.cuda.get_device_name()}，PyTorch CUDA {torch.version.cuda}")


def main():
    print("Python", sys.version.split()[0], sys.executable)
    if Path(sys.prefix).name != "RoboTwin_DP":
        print("[提示] 当前解释器不在 RoboTwin_DP 环境中")
    if site.ENABLE_USER_SITE:
        print("[提示] 用户目录中的包可能覆盖环境依赖，建议使用 python -s 运行")

    failures = []
    groups = {
        "基础与数据读取": "numpy scipy torch torchvision einops cv2 h5py matplotlib",
        "仿真库": "sapien mplib trimesh",
        "DP 模型和数据": "diffusers huggingface_hub zarr numcodecs numba",
        "原仓库训练入口": "hydra omegaconf dill wandb",
    }
    packages = {"hydra": "hydra-core", "cv2": "opencv-python"}
    for title, modules in groups.items():
        print(f"\n{title}")
        for name in modules.split():
            package = packages.get(name, name)
            try:
                module = importlib.import_module(name)
                version = getattr(module, "__version__", None)
                if version is None:
                    version = importlib.metadata.version(package)
                print(f"[通过] {package} {version}")
            except Exception as exc:
                print(f"[失败] {package}：{exc}")
                failures.append(package)

    print("\nGPU 与本地源码")
    try:
        check_cuda()
    except Exception as exc:
        print(f"[失败] CUDA：{exc}")
        failures.append("CUDA")
    for name in ("policy.diffusion_unet_image_policy", "dataset.robot_image_dataset"):
        try:
            importlib.import_module("diffusion_policy." + name)
            print(f"[通过] {name}")
        except Exception as exc:
            print(f"[失败] {name}：{exc}")
            failures.append(name)
    if failures:
        print("\n未通过检查的项目：", ", ".join(failures))
        return 1
    print("\n依赖导入和 CUDA 计算检查通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
