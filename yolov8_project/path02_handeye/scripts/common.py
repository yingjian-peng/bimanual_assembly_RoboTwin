"""Shared helpers for eye-in-hand chessboard calibration."""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml


PACKAGE_NAME = "path02_handeye"


def load_yaml_config(config_path: Optional[str] = None) -> dict:
    """Load a YAML config file if it exists."""
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def get_section_config(config: dict, section: str) -> dict:
    """Return a named section from the YAML config."""
    if not isinstance(config, dict):
        return {}
    section_value = config.get(section, {})
    return section_value if isinstance(section_value, dict) else {}


def resolve_data_root(data_root_param: str = "") -> Path:
    """Resolve the folder used to store calibration data."""
    if data_root_param:
        return Path(os.path.expanduser(data_root_param)).resolve()

    env_root = os.environ.get("HANDEYE_DATA_ROOT", "").strip()
    if env_root:
        return Path(os.path.expanduser(env_root)).resolve()

    return (Path(__file__).resolve().parents[1] / "data").resolve()


def ensure_data_dirs(data_root: Path) -> None:
    """Create the directory tree used by capture, solve and validation."""
    for subdir in [
        "images/raw",
        "images/annotated_capture",
        "images/annotated_solve",
        "poses",
        "intrinsics",
        "results",
        "validation/images/raw",
        "validation/images/annotated_capture",
        "validation/images/annotated_eval",
        "validation/poses",
        "validation/results",
    ]:
        (data_root / subdir).mkdir(parents=True, exist_ok=True)


def ensure_validation_dirs(data_root: Path) -> None:
    """Create only validation-related directories."""
    for subdir in [
        "validation/images/raw",
        "validation/images/annotated_capture",
        "validation/images/annotated_eval",
        "validation/poses",
        "validation/results",
    ]:
        (data_root / subdir).mkdir(parents=True, exist_ok=True)


def board_inner_corners(board_squares_x: int, board_squares_y: int) -> Tuple[int, int]:
    """Convert square count to OpenCV inner-corner count."""
    inner_x = int(board_squares_x) - 1
    inner_y = int(board_squares_y) - 1
    if inner_x <= 2 or inner_y <= 2:
        raise ValueError(f"Invalid chessboard size: {board_squares_x}x{board_squares_y}")
    return inner_x, inner_y


def create_chessboard_object_points(pattern_size: Tuple[int, int], square_size_m: float) -> np.ndarray:
    """Create chessboard object points on the Z=0 plane."""
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * float(square_size_m)
    return objp


def find_chessboard_corners(
    image_bgr: np.ndarray,
    pattern_size: Tuple[int, int],
    use_sb: bool = True,
) -> Tuple[bool, Optional[np.ndarray], np.ndarray]:
    """Detect and refine chessboard inner corners."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr.copy()

    if use_sb and hasattr(cv2, "findChessboardCornersSB"):
        flags_sb = 0
        if hasattr(cv2, "CALIB_CB_EXHAUSTIVE"):
            flags_sb |= cv2.CALIB_CB_EXHAUSTIVE
        if hasattr(cv2, "CALIB_CB_ACCURACY"):
            flags_sb |= cv2.CALIB_CB_ACCURACY
        try:
            found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags_sb)
            if found and corners is not None:
                return True, corners.reshape(-1, 1, 2).astype(np.float32), gray
        except Exception:
            pass

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if found and corners is not None:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        return True, corners, gray
    return False, None, gray


def draw_chessboard_detection(
    image_bgr: np.ndarray,
    pattern_size: Tuple[int, int],
    corners: Optional[np.ndarray],
    found: bool,
    text_lines: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Draw chessboard corners and a small text overlay."""
    out = image_bgr.copy()
    if corners is not None:
        cv2.drawChessboardCorners(out, pattern_size, corners, found)
    status = "FOUND" if found else "NOT FOUND"
    color = (0, 180, 0) if found else (0, 0, 255)
    cv2.putText(out, f"Chessboard: {status}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    if text_lines:
        y = 70
        for line in text_lines:
            cv2.putText(out, str(line), (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            y += 28
    return out


def save_intrinsics_npz_and_yaml(
    data_root: Path,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    width: int,
    height: int,
) -> None:
    """Save camera intrinsics in both npz and yaml formats."""
    intr_dir = data_root / "intrinsics"
    intr_dir.mkdir(parents=True, exist_ok=True)
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    np.savez(
        str(intr_dir / "camera_intrinsics.npz"),
        camera_matrix=camera_matrix,
        distortion_coeffs=dist_coeffs,
        image_width=int(width),
        image_height=int(height),
    )

    with open(intr_dir / "camera_intrinsics.yaml", "w", encoding="utf-8") as f:
        f.write("# Camera intrinsics captured from RealSense color stream.\n")
        f.write(f"image_width: {int(width)}\n")
        f.write(f"image_height: {int(height)}\n")
        f.write("camera_matrix:\n")
        for row in camera_matrix:
            f.write("  - [" + ", ".join(f"{float(v):.12g}" for v in row) + "]\n")
        f.write("distortion_coeffs: [" + ", ".join(f"{float(v):.12g}" for v in dist_coeffs) + "]\n")


def load_intrinsics(data_root: Path) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Load the saved camera intrinsics."""
    npz_path = data_root / "intrinsics" / "camera_intrinsics.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing camera intrinsics: {npz_path}")
    data = np.load(str(npz_path))
    return (
        np.asarray(data["camera_matrix"], dtype=np.float64).reshape(3, 3),
        np.asarray(data["distortion_coeffs"], dtype=np.float64).reshape(-1),
        int(data["image_width"]),
        int(data["image_height"]),
    )


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transform from rotation and translation."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Fast inverse of a rigid 4x4 transform."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ t
    return inv


def ur_pose_to_transform(pose: Sequence[float]) -> np.ndarray:
    """Convert UR TCP pose [x, y, z, rx, ry, rz] to T_base_tcp."""
    if pose is None or len(pose) != 6:
        raise ValueError(f"UR TCP pose must contain 6 values, got: {pose}")
    t = np.asarray(pose[:3], dtype=np.float64)
    rvec = np.asarray(pose[3:], dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    return make_transform(R, t)


def transform_to_ur_pose(T: np.ndarray) -> np.ndarray:
    """Convert T_base_tcp back to a UR TCP pose vector."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    return np.r_[T[:3, 3], rvec.reshape(3)]


def matrix_to_flat(T: np.ndarray) -> List[float]:
    """Flatten a 4x4 matrix into a plain Python list."""
    return [float(x) for x in np.asarray(T, dtype=np.float64).reshape(-1)]


def flat_to_matrix(values: Iterable[float]) -> np.ndarray:
    """Restore a 4x4 matrix from a flat list of 16 values."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size != 16:
        raise ValueError(f"Expected 16 values for a 4x4 matrix, got {arr.size}")
    return arr.reshape(4, 4)


def rotation_angle_rad(R: np.ndarray) -> float:
    """Rotation angle of a rotation matrix, in radians."""
    value = (float(np.trace(R)) - 1.0) / 2.0
    return math.acos(float(np.clip(value, -1.0, 1.0)))


def average_rotation_svd(rotations: Sequence[np.ndarray]) -> np.ndarray:
    """Average rotation matrices by SVD projection onto SO(3)."""
    if not rotations:
        return np.eye(3, dtype=np.float64)
    M = np.zeros((3, 3), dtype=np.float64)
    for R in rotations:
        M += np.asarray(R, dtype=np.float64).reshape(3, 3)
    U, _, Vt = np.linalg.svd(M)
    R_avg = U @ Vt
    if np.linalg.det(R_avg) < 0:
        U[:, -1] *= -1
        R_avg = U @ Vt
    return R_avg


def method_name_to_cv2(method_name: str) -> int:
    """Map a calibration method string to the OpenCV constant."""
    name = (method_name or "TSAI").strip().upper()
    mapping = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    if name not in mapping:
        raise ValueError(f"Unknown hand-eye method: {method_name}. Available: {', '.join(mapping)}")
    return mapping[name]


def load_handeye_numpy_result(data_root: Path, result_file: str = "handeye_result_numpy.py") -> Tuple[np.ndarray, np.ndarray]:
    """Load T_camera_to_tcp and T_tcp_to_camera from the generated result script."""
    script_path = data_root / "results" / result_file
    if not script_path.exists():
        raise FileNotFoundError(f"Missing hand-eye result file: {script_path}")

    module_name = f"handeye_result_{abs(hash(str(script_path.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load result script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "T_camera_to_tcp") or not hasattr(module, "T_tcp_to_camera"):
        raise AttributeError(f"Result script is missing matrix variables: {script_path}")

    T_camera_to_tcp = np.asarray(module.T_camera_to_tcp, dtype=np.float64).reshape(4, 4)
    T_tcp_to_camera = np.asarray(module.T_tcp_to_camera, dtype=np.float64).reshape(4, 4)
    return T_camera_to_tcp, T_tcp_to_camera


def write_matrix_yaml(f, name: str, T: np.ndarray, indent: int = 0) -> None:
    """Write a matrix as simple YAML."""
    prefix = " " * indent
    f.write(f"{prefix}{name}:\n")
    for row in np.asarray(T, dtype=np.float64):
        f.write(prefix + "  - [" + ", ".join(f"{float(v):.12g}" for v in row) + "]\n")
