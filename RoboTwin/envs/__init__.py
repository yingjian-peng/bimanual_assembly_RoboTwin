from pathlib import Path as _Path

from .utils import *
from ._GLOBAL_CONFIGS import *

# 保持 envs.<任务名> 导入方式，兼容采集、评估和已有推理脚本。
_root = _Path(__file__).resolve().parent
__path__.extend(str(_root / group) for group in ("official", "custom"))
