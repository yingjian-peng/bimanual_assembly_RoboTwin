"""固定头部 · 采集原始图、验证 RGB 和深度。"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.camera_io import factory
from common.calibration import validate_depth, validate_intrinsics
from common.devices import capture

ROLE = "head_camera"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # 每次运行选择一项任务。只有 capture 访问相机，rgb 和 depth 离线读取图片。
    tasks = parser.add_subparsers(dest="task", required=True)
    raw = tasks.add_parser("capture", help="采集一组原始 RGB-D，不连接机械臂")
    raw.add_argument("--live", action="store_true", required=True)
    tasks.add_parser("rgb", help="棋盘格重投影误差").add_argument("images", nargs="+")
    depth = tasks.add_parser("depth", help="平面靶深度偏差")
    depth.add_argument("images", nargs="+")
    depth.add_argument("--distance-m", type=float, required=True)
    args = parser.parse_args()
    if args.task == "capture":
        # 预热后保存一组 color.png、depth.png 和 sample.json 到 data/raw/<时间戳>/。
        # 此处保留原始深度图，不做像素对齐或角点检测，因此 mean_px 为 None。
        capture(ROLE, "raw")
    elif args.task == "rgb":
        # 输入棋盘格彩色图，棋盘规格见上一级 board.json。
        # 用第 02 步的内参投影棋盘角点，统计投影点与检测点间误差的均方根和第 95 百分位（像素）。
        validate_intrinsics(factory(ROLE), args.images)
    else:
        # 输入同一距离的 16 位原始深度图。平面靶应正对相机，覆盖图像中央宽、高各 20% 的区域。
        # --distance-m 使用独立实测的轴向距离（米）。bias_mm 为各帧有效深度中位数的均值
        # 减去参考距离后换算成的毫米数，正值表示相机测得偏远。
        validate_depth(factory(ROLE), args.images, args.distance_m)


if __name__ == "__main__":
    main()
