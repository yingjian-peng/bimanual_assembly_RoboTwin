#!/usr/bin/env bash
set -euo pipefail

python -m pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless || true
python -m pip install --force-reinstall --no-cache-dir \
  numpy==1.26.4 \
  opencv-python-headless==4.11.0.86 \
  'PyQt5>=5.15'

python - <<'PY'
import cv2
import numpy

print("numpy:", numpy.__version__)
print("cv2:", getattr(cv2, "__version__", "unknown"))
print("cv2 file:", getattr(cv2, "__file__", None))
if int(numpy.__version__.split(".", 1)[0]) >= 2:
    raise SystemExit("NumPy 仍然是 2.x，请检查当前 python 与 pip 是否来自 yolov8_env")
if not getattr(cv2, "__file__", None):
    raise SystemExit("cv2 没有加载二进制扩展，请重新运行本脚本")
PY
