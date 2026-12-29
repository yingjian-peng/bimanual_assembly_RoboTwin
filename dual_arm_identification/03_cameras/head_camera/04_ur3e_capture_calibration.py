from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from head_camera.head_capture import collect


if __name__ == "__main__":
    collect("ur3e", "calibration")
