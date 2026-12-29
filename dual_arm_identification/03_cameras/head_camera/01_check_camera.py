"""================================================================================
 * 固定头部 · 检查 D435 连接与配置，--live 时默认保存本机报告。
================================================================================"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.devices import add_check_options, check

ROLE = "head_camera"



"""================================================================================
 * 检查D435相机的连接和配置
 ================================================================================"""
def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description=__doc__)
    
    # 根据参数添加检查选项
    add_check_options(parser)               # 解析命令行参数
    args = parser.parse_args()              # 解析参数

    # 保存检测报告
    if args.live and args.output is None:   # 启动实时模式 且 未指定路径
        args.output = HERE / "config/camera.json"   # 保存路径为当前目录下的 config/camera.json
    
    # 运行检查
    try:
        check(args, (ROLE,))                # 运行检查函数(参数,检查对象)
    except (ImportError, RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))



"""================================================================================
 * 主函数入口
 ================================================================================"""
if __name__ == "__main__":
    main()
