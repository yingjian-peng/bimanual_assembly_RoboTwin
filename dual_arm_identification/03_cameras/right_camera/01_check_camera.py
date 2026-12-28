"""右腕 UR3e · 检查 D435 连接与配置，--live 时默认保存本机报告。"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.devices import add_check_options, check

ROLE = "right_camera"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_check_options(parser)
    args = parser.parse_args()
    if args.live and args.output is None:
        args.output = HERE / "camera.json"
    try:
        check(args, (ROLE,))
    except (ImportError, RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
