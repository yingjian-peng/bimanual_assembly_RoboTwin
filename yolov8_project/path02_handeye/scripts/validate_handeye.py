"""Evaluate a solved hand-eye matrix with independent validation samples."""

from __future__ import annotations

import argparse
import csv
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
    load_handeye_numpy_result,
    load_intrinsics,
    load_yaml_config,
    make_transform,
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
    cfg = get_section_config(load_yaml_config(known.config), "validation")

    parser = argparse.ArgumentParser(description="Validate the solved hand-eye calibration.")
    parser.add_argument("--config", default=known.config)
    parser.add_argument("--board-squares-x", type=int, default=int(cfg.get("board_squares_x", 12)))
    parser.add_argument("--board-squares-y", type=int, default=int(cfg.get("board_squares_y", 9)))
    parser.add_argument("--square-size-m", type=float, default=float(cfg.get("square_size_m", 0.010)))
    parser.add_argument("--data-root", default=str(cfg.get("data_root", "")))
    parser.add_argument("--samples-filename", default=str(cfg.get("samples_filename", "validation_samples.csv")))
    parser.add_argument("--min-samples", type=int, default=int(cfg.get("min_samples", 5)))
    parser.add_argument("--no-annotated-images", action="store_true")
    return parser.parse_args()


def read_samples(samples_path: Path, min_samples: int) -> List[Dict[str, str]]:
    if not samples_path.exists():
        raise FileNotFoundError(f"Missing validation samples file: {samples_path}")
    with open(samples_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = [row for row in rows if row.get("image_path", "").strip()]
    if len(rows) < min_samples:
        raise RuntimeError(f"Not enough validation samples: {len(rows)} < {min_samples}")
    return rows


def row_to_T_base_tcp(row: Dict[str, str]) -> np.ndarray:
    matrix_keys = [f"T_base_tcp_{r}{c}" for r in range(4) for c in range(4)]
    if all(key in row and str(row[key]).strip() for key in matrix_keys):
        return flat_to_matrix([float(row[key]) for key in matrix_keys])
    pose_keys = ["tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz"]
    return ur_pose_to_transform([float(row[key]) for key in pose_keys])


def evaluate(args: argparse.Namespace) -> str:
    data_root = resolve_data_root(args.data_root)
    ensure_data_dirs(data_root)
    pattern_size = board_inner_corners(args.board_squares_x, args.board_squares_y)
    rows = read_samples(data_root / "validation" / "poses" / args.samples_filename, args.min_samples)
    camera_matrix, dist_coeffs, _, _ = load_intrinsics(data_root)
    T_camera_to_tcp, _ = load_handeye_numpy_result(data_root)
    object_points = create_chessboard_object_points(pattern_size, args.square_size_m)
    annotated_dir = data_root / "validation" / "images" / "annotated_eval"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    used_sample_ids: List[int] = []
    reproj_errors: List[float] = []
    T_base_target_list: List[np.ndarray] = []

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
        reproj_errors.append(float(np.mean(err)))

        R_tc, _ = cv2.Rodrigues(rvec)
        T_camera_target = make_transform(R_tc, tvec.reshape(3))
        T_base_tcp = row_to_T_base_tcp(row)
        T_base_target = T_base_tcp @ T_camera_to_tcp @ T_camera_target
        T_base_target_list.append(T_base_target)
        used_sample_ids.append(sample_id)

        if not args.no_annotated_images:
            annotated = draw_chessboard_detection(
                image_bgr,
                pattern_size,
                corners,
                True,
                [f"sample: {sample_id}", f"target z: {float(tvec.reshape(3)[2]):.4f} m"],
            )
            cv2.imwrite(str(annotated_dir / f"validation_used_{sample_id:03d}.png"), annotated)

    if len(T_base_target_list) < args.min_samples:
        raise RuntimeError(f"Not enough usable validation samples: {len(T_base_target_list)} < {args.min_samples}")

    translations = np.asarray([T[:3, 3] for T in T_base_target_list], dtype=np.float64)
    rotations = [T[:3, :3] for T in T_base_target_list]
    t_mean = np.mean(translations, axis=0)
    R_mean = average_rotation_svd(rotations)
    T_mean = make_transform(R_mean, t_mean)
    trans_err_m = np.linalg.norm(translations - t_mean.reshape(1, 3), axis=1)
    rot_err_deg = np.asarray([np.rad2deg(rotation_angle_rad(R_mean.T @ R)) for R in rotations], dtype=np.float64)

    result_dir = data_root / "validation" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    per_sample_csv = result_dir / "validation_per_sample.csv"
    with open(per_sample_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id",
            "translation_error_mm",
            "rotation_error_deg",
            "mean_reprojection_error_px",
            "base_target_x_m",
            "base_target_y_m",
            "base_target_z_m",
        ])
        for i, sample_id in enumerate(used_sample_ids):
            writer.writerow([
                sample_id,
                f"{trans_err_m[i] * 1000.0:.6f}",
                f"{rot_err_deg[i]:.6f}",
                f"{reproj_errors[i]:.6f}",
                *[f"{float(v):.12g}" for v in translations[i]],
            ])

    result_yaml = result_dir / "validation_result.yaml"
    with open(result_yaml, "w", encoding="utf-8") as f:
        f.write("# Hand-eye validation result.\n")
        f.write(f"used_sample_count: {len(used_sample_ids)}\n")
        f.write("used_sample_ids: [" + ", ".join(str(i) for i in used_sample_ids) + "]\n")
        f.write(f"mean_reprojection_error_px: {float(np.mean(reproj_errors)):.12g}\n")
        f.write(f"translation_error_mean_mm: {float(np.mean(trans_err_m) * 1000.0):.12g}\n")
        f.write(f"translation_error_max_mm: {float(np.max(trans_err_m) * 1000.0):.12g}\n")
        f.write(f"translation_error_std_mm: {float(np.std(trans_err_m) * 1000.0):.12g}\n")
        f.write(f"rotation_error_mean_deg: {float(np.mean(rot_err_deg)):.12g}\n")
        f.write(f"rotation_error_max_deg: {float(np.max(rot_err_deg)):.12g}\n")
        f.write(f"rotation_error_std_deg: {float(np.std(rot_err_deg)):.12g}\n")
        write_matrix_yaml(f, "T_base_target_mean", T_mean)

    result_txt = result_dir / "validation_result.txt"
    with open(result_txt, "w", encoding="utf-8") as f:
        f.write("Hand-eye validation result\n")
        f.write("==========================\n")
        f.write(f"used samples: {len(used_sample_ids)}\n")
        f.write(f"mean reprojection: {float(np.mean(reproj_errors)):.6f} px\n")
        f.write(f"translation error mean: {float(np.mean(trans_err_m) * 1000.0):.6f} mm\n")
        f.write(f"translation error max: {float(np.max(trans_err_m) * 1000.0):.6f} mm\n")
        f.write(f"rotation error mean: {float(np.mean(rot_err_deg)):.6f} deg\n")
        f.write(f"rotation error max: {float(np.max(rot_err_deg)):.6f} deg\n")

    return (
        f"Validated with {len(used_sample_ids)} samples; "
        f"translation mean={float(np.mean(trans_err_m) * 1000.0):.3f}mm; "
        f"translation max={float(np.max(trans_err_m) * 1000.0):.3f}mm; "
        f"results={result_dir}"
    )


def main() -> None:
    print(evaluate(parse_args()))


if __name__ == "__main__":
    main()
