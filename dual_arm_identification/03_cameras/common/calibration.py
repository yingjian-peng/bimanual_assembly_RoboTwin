"""双臂相机标定使用的PnP、Tsai 和固定板残差算法。
T_A_B 将 B 系变换到 A 系。平移单位 m，UR 旋转向量单位 rad。
"""
import cv2
import numpy as np


def rigid(matrix):
    t = np.asarray(matrix, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1)):
        raise ValueError("需要有效的 4×4 刚体变换")
    return t


def ur_pose(pose):
    p = np.asarray(pose, dtype=float)
    if p.shape != (6,) or not np.isfinite(p).all():
        raise ValueError("需要六个有限值 [x,y,z,rx,ry,rz]")
    t = np.eye(4)
    t[:3, :3] = cv2.Rodrigues(p[3:])[0]
    t[:3, 3] = p[:3]
    return t


def flange_pose(tcp_pose, tcp_offset):
    return ur_pose(tcp_pose) @ np.linalg.inv(ur_pose(tcp_offset))


def board_pose(image, K, distortion, inner, pitch_m, annotate=False):
    """输入 RGB 相机的 BGR 图或灰度图，仅接受 OpenCV 兼容的畸变系数。"""
    if pitch_m <= 0 or not np.isfinite(pitch_m):
        raise ValueError("格距应为正，单位 m")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    found, corners = cv2.findChessboardCornersSB(
        gray, inner, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not found:
        raise ValueError("未找到完整棋盘格")
    points = np.zeros((inner[0] * inner[1], 3), np.float32)
    points[:, :2] = np.mgrid[:inner[0], :inner[1]].T.reshape(-1, 2) * pitch_m
    K = np.asarray(K, dtype=float)
    dist = None if distortion is None else np.asarray(distortion, dtype=float)
    ok, r, t = cv2.solvePnP(points, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or t[2, 0] <= 0:
        raise ValueError("棋盘格 PnP 求解失败")
    projected = cv2.projectPoints(points, r, t, K, dist)[0]
    errors = np.linalg.norm((projected - corners).reshape(-1, 2), axis=1)
    pose = ur_pose(np.r_[t.ravel(), r.ravel()])
    if annotate:
        view = image.copy()
        cv2.drawChessboardCorners(view, inner, corners, True)
        cv2.drawFrameAxes(view, K, dist, r, t, 3 * pitch_m)
        return pose, errors, view
    return pose, errors


def solve_wrist(pairs):
    """每对为 (T_B_F, T_C_P)，输出 T_F_C。"""
    samples = [(rigid(a), rigid(b)) for a, b in pairs]
    if len(samples) < 10:
        raise ValueError("腕部标定至少 10 组，建议 20–30 组")
    arm, board = zip(*samples)
    for poses in (arm, board):
        axes = [cv2.Rodrigues(poses[0][:3, :3].T @ p[:3, :3])[0].ravel() for p in poses]
        if np.linalg.matrix_rank(axes, tol=1e-3) < 2:
            raise ValueError("旋转变化不足，需要至少两条不平行的旋转轴")
    R, t = cv2.calibrateHandEye(
        [p[:3, :3] for p in arm], [p[:3, 3] for p in arm],
        [p[:3, :3] for p in board], [p[:3, 3] for p in board],
        method=cv2.CALIB_HAND_EYE_TSAI)
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = R, t.ravel()
    return rigid(result)


def solve_head(T_W_P, T_C_P):
    return rigid(T_W_P) @ np.linalg.inv(rigid(T_C_P))


def errors(actual, expected):
    delta = np.asarray([np.linalg.inv(rigid(b)) @ rigid(a)
                        for a, b in zip(actual, expected)])
    xyz = np.linalg.norm(delta[:, :3, 3], axis=1) * 1000
    cos = (np.trace(delta[:, :3, :3], axis1=1, axis2=2) - 1) / 2
    angles = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return dict(count=len(delta), mean_mm=float(xyz.mean()), max_mm=float(xyz.max()),
                mean_deg=float(angles.mean()), max_deg=float(angles.max()))


def validate_wrist(pairs, T_F_C):
    poses = np.array([rigid(a) @ rigid(T_F_C) @ rigid(b) for a, b in pairs])
    if len(poses) < 2:
        raise ValueError("固定板一致性验证需要多个姿态")
    u, _, vt = np.linalg.svd(poses[:, :3, :3].sum(axis=0))
    mean = np.eye(4)
    mean[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    mean[:3, 3] = poses[:, :3, 3].mean(axis=0)
    return errors(poses, [mean] * len(poses))


def validate_head(pairs, T_W_C):
    """留出数据为独立测量的 (T_W_P, T_C_P)，允许移动板。"""
    world, camera = zip(*pairs)
    return errors([rigid(T_W_C) @ rigid(p) for p in camera], world)


def validate_intrinsics(info, images):
    from common.camera_io import board_parameters, rgb_parameters

    c = info["color"]
    errors = []
    for path in images:
        image = cv2.imread(path)
        if image is None or image.shape[:2] != (c["height"], c["width"]):
            raise ValueError(f"图像读取失败或尺寸不一致 {path}")
        _, err = board_pose(image, *rgb_parameters(info), **board_parameters())
        errors.extend(err)
        print(path, "mean_px", float(err.mean()))
    print("RMS_px", np.sqrt(np.mean(np.square(errors))), "P95_px", np.percentile(errors, 95))


def validate_depth(info, images, distance_m):

    if not np.isfinite(distance_m) or distance_m <= 0:
        raise ValueError("已知距离必须为正")
    medians, fractions = [], []
    for path in images:
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        h, w = (info["depth"][k] for k in ("height", "width"))
        if raw is None or raw.dtype != np.uint16 or raw.shape != (h, w):
            raise ValueError(f"需要匹配分辨率的单通道 16 位深度 PNG {path}")
        roi = raw[2*h//5:3*h//5, 2*w//5:3*w//5]
        fractions.append(np.mean(roi > 0))
        if np.any(roi):
            medians.append(np.median(roi[roi > 0]) * info["depth_scale_m"])
    if not medians:
        raise ValueError("中心区域无有效深度")
    print("valid_fraction", np.mean(fractions), "valid_frames", len(medians),
          "bias_mm", (np.mean(medians) - distance_m) * 1000,
          "frame_median_std_mm", np.std(medians) * 1000)
