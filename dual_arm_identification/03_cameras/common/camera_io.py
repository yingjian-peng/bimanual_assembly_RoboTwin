"""三机共用配置和离线文件格式。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("left_camera", "right_camera", "head_camera")


def config_path(root, role):
    folder = root / role
    if role == "head_camera":
        folder = folder / "config"
    return folder / "config.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def rgb_parameters(info):
    import numpy as np

    c = info["color"]
    K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]])
    coeffs = np.array(c["coeffs"], dtype=float)
    if np.any(coeffs) and c["model"].split(".")[-1] != "brown_conrady":
        raise ValueError("请先将非标准畸变模型校正到 OpenCV 针孔模型")
    return K, coeffs


def check_profile(role, info, root=ROOT):
    config = read(config_path(root, role))
    if info.get("role", role) != role or not config["serial"] or info["serial"] != config["serial"]:
        raise ValueError(f"{role} 序列号未绑定或不一致")
    for stream in ("depth", "color"):
        if any(info[stream][k] != config[k] for k in ("width", "height", "fps")):
            raise ValueError(f"{role} 流配置不一致")
    return config


def board_parameters(root=ROOT):
    board = read(root / "board.json")
    inner = (board["board_squares_x"] - 1, board["board_squares_y"] - 1)
    if min(inner) < 3 or board["square_size_m"] <= 0:
        raise ValueError("棋盘格配置无效")
    return dict(inner=inner, pitch_m=board["square_size_m"])


def factory(role):
    info = read(ROOT / role / "data/intrinsics/factory.json")
    check_profile(role, info)
    return info


def load_samples(role, split):
    folder = ROOT / role / "data"
    info = read(folder / "intrinsics/factory.json")
    cfg = check_profile(role, info)
    rows = [read(p) for p in sorted((folder / split).glob("*/sample.json"))]
    if not rows:
        raise ValueError(f"{role} 缺少 {split} 样本")
    board = read(ROOT / "board.json")
    keys = ["serial"]
    if role != "head_camera":
        keys.extend(["robot_ip", "tcp_offset"])
    for row in rows:
        if (row["board"] != board or row["role"] != role or row["split"] != split
                or any(row[k] != cfg[k] for k in keys)):
            raise ValueError(f"样本与位置、数据集或配置不匹配 {row['id']}")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("样本编号重复")
    return rows
