"""Train the dish detector in the active conda environment."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
YOLO_CONFIG_DIR = ROOT / ".ultralytics"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))
MPLCONFIGDIR = ROOT / ".matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

try:
    from ultralytics import YOLO
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Ultralytics/PyTorch is not available in the active environment. "
        "Install PyTorch first, then run: "
        "python -m pip install -r requirements-ubuntu22.04.txt"
    ) from exc


DATA = ROOT / "dataset" / "dish" / "data.yaml"
MODEL = ROOT / "models" / "yolov8n.pt"


def main() -> None:
    model = YOLO(str(MODEL) if MODEL.exists() else "yolov8n.pt")
    model.train(
        data=str(DATA),
        epochs=100,
        imgsz=640,
        batch=8,
        project=str(ROOT / "runs"),
        name="dish_detect",
        patience=30,
        workers=0,
    )


if __name__ == "__main__":
    main()
