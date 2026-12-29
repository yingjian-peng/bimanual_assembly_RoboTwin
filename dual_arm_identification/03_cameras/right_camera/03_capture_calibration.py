from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from right_camera.right_capture import collect


if __name__ == "__main__":
    collect("calibration")
