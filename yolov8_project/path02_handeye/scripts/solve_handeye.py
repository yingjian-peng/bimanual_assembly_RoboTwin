"""Solve eye-in-hand calibration from captured chessboard samples."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from common import (
    average_rotation_svd,
    board_inner_corners,
    create_chessboard_object_points,
    draw_chessboard_detection,
    ensure_data_dirs,
    find_chessboard_corners,
    flat_to_matrix,
    get_section_config,
    invert_transform,
    load_intrinsics,
    load_yaml_config,
    make_transform,
    method_name_to_cv2,
    resolve_data_root,
    rotation_angle_rad,
    ur_pose_to_transform,
    write_matrix_yaml,
)


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "handeye_windows.yaml"


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    known, _ = pre_parser.parse_known_args()
    cfg = get_section_config(load_yaml_config(known.config), "solve")

    parser = argparse.ArgumentParser(description="Solve UR5 + D435 eye-in-hand calibration.")
    parser.add_argument("--config", default=known.config)
    parser.add_argument("--board-squares-x", type=int, default=int(cfg.get("board_squares_x", 12)))
    parser.add_argument("--board-squares-y", type=int, default=int(cfg.get("board_squares_y", 9)))
    parser.add_argument("--square-size-m", type=float, default=float(cfg.get("square_size_m", 0.010)))
    parser.add_argument("--data-root", default=str(cfg.get("data_root", "")))
    parser.add_argument("--samples-filename", default=str(cfg.get("samples_filename", "samples.csv")))
    parser.add_argument("--calibration-method", default=str(cfg.get("calibration_method", "TSAI")))
    parser.add_argument("--min-samples", type=int, default=int(cfg.get("min_samples", 10)))
    parser.add_argument("--no-annotated-images", action="store_true")
    return parser.parse_args()


def read_samples(samples_path: Path, min_samples: int) -> List[Dict[str, str]]:
    if not samples_path.exists():
        raise FileNotFoundError(f"Missing samples file: {samples_path}")
    with open(samples_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = [row for row in rows if row.get("image_path", "").strip()]
    if len(rows) < min_samples:
        raise RuntimeError(f"Not enough samples: {len(rows)} < {min_samples}")
    return rows


def row_to_T_base_tcp(row: Dict[str, str]) -> np.ndarray:
    matrix_keys = [f"T_base_tcp_{r}{c}" for r in range(4) for c in range(4)]
    if all(key in row and str(row[key]).strip() for key in matrix_keys):
        return flat_to_matrix([float(row[key]) for key in matrix_keys])
    pose_keys = ["tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz"]
    return ur_pose_to_transform([float(row[key]) for key in pose_keys])


def compute_residuals(
    T_base_tcp_list: List[np.ndarray],
    T_camera_target_list: List[np.ndarray],
    T_camera_to_tcp: np.ndarray,
) -> Dict[str, float]:
    T_base_target_list = [
        T_base_tcp @ T_camera_to_tcp @ T_camera_target
        for T_base_tcp, T_camera_target in zip(T_base_tcp_list, T_camera_target_list)
    ]
    translations = np.asarray([T[:3, 3] for T in T_base_target_list], dtype=np.float64)
    rotations = [T[:3, :3] for T in T_base_target_list]
    t_mean = np.mean(translations, axis=0)
    R_mean = average_rotation_svd(rotations)
    trans_err = np.linalg.norm(translations - t_mean.reshape(1, 3), axis=1)
    rot_err = np.asarray([rotation_angle_rad(R_mean.T @ R) for R in rotations], dtype=np.float64)
    return {
        "translation_mean_m": float(np.mean(trans_err)),
        "translation_max_m": float(np.max(trans_err)),
        "translation_std_m": float(np.std(trans_err)),
        "rotation_mean_deg": float(np.rad2deg(np.mean(rot_err))),
        "rotation_max_deg": float(np.rad2deg(np.max(rot_err))),
        "rotation_std_deg": float(np.rad2deg(np.std(rot_err))),
    }


def write_results(
    result_dir: Path,
    T_camera_to_tcp: np.ndarray,
    T_tcp_to_camera: np.ndarray,
    used_sample_ids: List[int],
    reproj_errors: List[float],
    residuals: Dict[str, float],
    image_width: int,
    image_height: int,
    args: argparse.Namespace,
) -> None:
    result_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_yaml = result_dir / "handeye_result.yaml"
    result_numpy = result_dir / "handeye_result_numpy.py"
    result_txt = result_dir / "handeye_result.txt"

    with open(result_yaml, "w", encoding="utf-8") as f:
        f.write("# Eye-in-hand calibration result from chessboard workflow.\n")
        f.write(f"timestamp: {timestamp}\n")
        f.write("target_type: chessboard\n")
        f.write(f"board_squares_x: {args.board_squares_x}\n")
        f.write(f"board_squares_y: {args.board_squares_y}\n")
        f.write(f"square_size_m: {args.square_size_m:.12g}\n")
        f.write(f"calibration_method: {args.calibration_method.upper()}\n")
        f.write(f"used_sample_count: {len(used_sample_ids)}\n")
        f.write("used_sample_ids: [" + ", ".join(str(i) for i in used_sample_ids) + "]\n")
        f.write(f"image_width: {image_width}\n")
        f.write(f"image_height: {image_height}\n")
        f.write(f"mean_reprojection_error_px: {float(np.mean(reproj_errors)):.12g}\n")
        f.write(f"max_reprojection_error_px: {float(np.max(reproj_errors)):.12g}\n")
        f.write("residuals:\n")
        for key, value in residuals.items():
            f.write(f"  {key}: {float(value):.12g}\n")
        write_matrix_yaml(f, "T_camera_to_tcp", T_camera_to_tcp)
        write_matrix_yaml(f, "T_tcp_to_camera", T_tcp_to_camera)

    def np_array_repr(name: str, T: np.ndarray) -> str:
        rows = []
        for row in np.asarray(T, dtype=np.float64):
            rows.append("    [" + ", ".join(f"{float(v): .12g}" for v in row) + "]")
        return f"{name} = np.array([\n" + ",\n".join(rows) + "\n], dtype=np.float64)\n"

    with open(result_numpy, "w", encoding="utf-8") as f:
        f.write("import numpy as np\n\n")
        f.write("# T_camera_to_tcp maps camera-frame coordinates to TCP-frame coordinates.\n")
        f.write("# T_tcp_to_camera maps TCP-frame coordinates to camera-frame coordinates.\n\n")
        f.write(np_array_repr("T_camera_to_tcp", T_camera_to_tcp))
        f.write("\n")
        f.write(np_array_repr("T_tcp_to_camera", T_tcp_to_camera))

    with open(result_txt, "w", encoding="utf-8") as f:
        f.write("Eye-in-hand chessboard calibration result\n")
        f.write("========================================\n")
        f.write(f"timestamp: {timestamp}\n")
        f.write(f"used samples: {len(used_sample_ids)}\n")
        f.write(f"mean reprojection error: {float(np.mean(reproj_errors)):.6f} px\n")
        f.write(f"max reprojection error: {float(np.max(reproj_errors)):.6f} px\n")
        f.write(f"translation residual mean: {residuals['translation_mean_m'] * 1000.0:.6f} mm\n")
        f.write(f"translation residual max: {residuals['translation_max_m'] * 1000.0:.6f} mm\n")
        f.write(f"rotation residual mean: {residuals['rotation_mean_deg']:.6f} deg\n")
        f.write(f"rotation residual max: {residuals['rotation_max_deg']:.6f} deg\n\n")
        f.write("T_camera_to_tcp:\n")
        f.write(str(T_camera_to_tcp))
        f.write("\n\nT_tcp_to_camera:\n")
        f.write(str(T_tcp_to_camera))
        f.write("\n")


def solve(args: argparse.Namespace) -> str:
    pattern_size = board_inner_corners(args.board_squares_x, args.board_squares_y)
    data_root = resolve_data_root(args.data_root)
    ensure_data_dirs(data_root)
    rows = read_samples(data_root / "poses" / args.samples_filename, args.min_samples)
    camera_matrix, dist_coeffs, image_width, image_height = load_intrinsics(data_root)
    object_points = create_chessboard_object_points(pattern_size, args.square_size_m)

    R_gripper2base: List[np.ndarray] = []
    t_gripper2base: List[np.ndarray] = []
    R_target2cam: List[np.ndarray] = []
    t_target2cam: List[np.ndarray] = []
    T_base_tcp_list: List[np.ndarray] = []
    T_camera_target_list: List[np.ndarray] = []
    used_sample_ids: List[int] = []
    reproj_errors: List[float] = []
    target_pose_rows: List[List[str]] = []

    annotated_dir = data_root / "images" / "annotated_solve"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        sample_id = int(float(row.get("sample_id", len(used_sample_ids) + 1)))
        image_path = data_root / row["image_path"]
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            print(f"Skip sample {sample_id}: failed to read image {image_path}")
            continue

        found, corners, _ = find_chessboard_corners(image_bgr, pattern_size, True)
        if not found or corners is None:
            print(f"Skip sample {sample_id}: chessboard not found")
            if not args.no_annotated_images:
                annotated = draw_chessboard_detection(image_bgr, pattern_size, corners, False, [f"sample {sample_id}: rejected"])
                cv2.imwrite(str(annotated_dir / f"solve_rejected_{sample_id:03d}.png"), annotated)
            continue

        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            corners,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            print(f"Skip sample {sample_id}: solvePnP failed")
            continue

        projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
        err = np.linalg.norm(projected.reshape(-1, 2) - corners.reshape(-1, 2), axis=1)
        mean_reproj = float(np.mean(err))
        reproj_errors.append(mean_reproj)

        R_tc, _ = cv2.Rodrigues(rvec)
        t_tc = tvec.reshape(3)
        T_camera_target = make_transform(R_tc, t_tc)
        T_base_tcp = row_to_T_base_tcp(row)

        R_gripper2base.append(T_base_tcp[:3, :3].copy())
        t_gripper2base.append(T_base_tcp[:3, 3].reshape(3, 1).copy())
        R_target2cam.append(R_tc.copy())
        t_target2cam.append(t_tc.reshape(3, 1).copy())
        T_base_tcp_list.append(T_base_tcp)
        T_camera_target_list.append(T_camera_target)
        used_sample_ids.append(sample_id)

        target_pose_rows.append([
            str(sample_id),
            *[f"{float(v):.12g}" for v in t_tc],
            *[f"{float(v):.12g}" for v in rvec.reshape(3)],
            f"{mean_reproj:.8f}",
        ])

        if not args.no_annotated_images:
            annotated = draw_chessboard_detection(
                image_bgr,
                pattern_size,
                corners,
                True,
                [f"sample: {sample_id}", f"reproj mean: {mean_reproj:.4f} px", f"target z: {float(t_tc[2]):.4f} m"],
            )
            cv2.imwrite(str(annotated_dir / f"solve_used_{sample_id:03d}.png"), annotated)

    if len(used_sample_ids) < args.min_samples:
        raise RuntimeError(f"Not enough usable samples: {len(used_sample_ids)} < {args.min_samples}")

    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_gripper2base,
        t_gripper2base,
        R_target2cam,
        t_target2cam,
        method=method_name_to_cv2(args.calibration_method),
    )
    T_camera_to_tcp = make_transform(R_cam2gripper, t_cam2gripper.reshape(3))
    T_tcp_to_camera = invert_transform(T_camera_to_tcp)
    residuals = compute_residuals(T_base_tcp_list, T_camera_target_list, T_camera_to_tcp)

    result_dir = data_root / "results"
    write_results(
        result_dir,
        T_camera_to_tcp,
        T_tcp_to_camera,
        used_sample_ids,
        reproj_errors,
        residuals,
        image_width,
        image_height,
        args,
    )

    with open(result_dir / "target_poses_in_camera.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id",
            "target_tx_m",
            "target_ty_m",
            "target_tz_m",
            "target_rx_rad",
            "target_ry_rad",
            "target_rz_rad",
            "mean_reproj_px",
        ])
        writer.writerows(target_pose_rows)

    return (
        f"Solved with {len(used_sample_ids)} samples; "
        f"mean reprojection={float(np.mean(reproj_errors)):.4f}px; "
        f"translation residual mean={residuals['translation_mean_m'] * 1000.0:.3f}mm; "
        f"results={result_dir}"
    )


def main() -> None:
    print(solve(parse_args()))


if __name__ == "__main__":
    main()
