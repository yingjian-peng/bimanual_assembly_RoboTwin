"""无需设备。合成棋盘与三相机外参测试。"""
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from all_cameras import compare
from common.calibration import board_pose, solve_wrist, ur_pose
from common.camera_io import config_path, ROOT, ROLES, board_parameters, read, save
from common.devices import load_configs


def setup_scripts(root):
    shutil.copytree(ROOT / "common", root / "common", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "board.json", root)
    for role in ROLES:
        (root / role).mkdir()
        for script in (ROOT / role).glob("*.py"):
            shutil.copy(script, root / role)


def run_step(root, role, step, *args):
    script, = (root / role).glob(f"{step:02d}_*.py")
    return subprocess.check_output([sys.executable, script, *args], cwd=root, text=True)


def to_vector(t):
    return np.r_[t[:3, 3], cv2.Rodrigues(t[:3, :3])[0].ravel()].tolist()


class CalibrationTests(unittest.TestCase):
    def test_capture_requires_explicit_inputs(self):
        for role in ROLES:
            for args, missing in [(("03_validate_rgbd.py", "capture"), "--live"),
                                  (("04_capture_samples.py", "fit"), "--live")]:
                proc = subprocess.run([sys.executable, *args],
                                      cwd=ROOT / role, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 2)
                self.assertIn(missing, proc.stderr)
        proc = subprocess.run([sys.executable, "04_capture_samples.py", "fit", "--live"],
                              cwd=ROOT / "head_camera", capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--board", proc.stderr)

    def test_board(self):
        # 12×9 格，每格 40 px，焦距 800 px，对应轴向距离 0.2 m。
        grid = (np.indices((9, 12)).sum(axis=0) % 2 * 255).astype("uint8")
        image = np.pad(np.kron(grid, np.ones((40, 40), np.uint8)), 60, constant_values=255)
        K = [[800, 0, 300], [0, 800, 240], [0, 0, 1]]
        t, err, _ = board_pose(image, K, None, **board_parameters(), annotate=True)
        self.assertAlmostEqual(t[2, 3], .2, places=3)
        self.assertLess(err.mean(), .5)

    def test_rgbd_scripts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            setup_scripts(root)
            cameras = {}
            stream = dict(width=640, height=480, fps=30)
            for i, role in enumerate(ROLES):
                save(config_path(root, role), dict(stream, serial=str(i)))
                cameras[role] = dict(serial=str(i), pairs=30,
                    depth=dict(stream, fx=500., fy=501., ppx=319., ppy=239.,
                               model="none", coeffs=[0.] * 5), depth_scale_m=.001,
                    color=dict(stream, fx=800., fy=800., ppx=320., ppy=240.,
                               model="none", coeffs=[0.] * 5),
                    T_C_D_rotation_column_major=[0, 1, 0, -1, 0, 0, 0, 0, 1],
                    T_C_D_translation_m=[0., 0., 0.])
            save(root / "report.json", dict(cameras=cameras, time_utc="synthetic"))

            for role in ROLES:
                output = run_step(root, role, 1)
                self.assertEqual([r for r in ROLES if r in output], [role])
                run_step(root, role, 2, "--report", "report.json")
                output = read(root / role / "data/intrinsics/factory.json")
                self.assertEqual(output["role"], role)
                self.assertEqual(output["color"]["K"][0], [800, 0, 320])
                self.assertEqual(output["depth"]["K"][1], [0, 501, 239])
                self.assertEqual(output["T_C_D"][0], [0, -1, 0, 0])
                help_text = run_step(root, role, 4, "--help")
                self.assertEqual("--board" in help_text, role == "head_camera")
            grid = (np.indices((9, 12)).sum(axis=0) % 2 * 255).astype("uint8")
            image = np.pad(np.kron(grid, np.ones((40, 40), np.uint8)), ((60, 60), (80, 80)),
                           constant_values=255)
            cv2.imwrite(str(root / "rgb.png"), image)
            cv2.imwrite(str(root / "z.png"), np.full((480, 640), 400, np.uint16))
            rgb = run_step(root, "left_camera", 3, "rgb", "rgb.png")
            self.assertLess(float(rgb.split("RMS_px")[1].split()[0]), .5)
            depth = run_step(root, "left_camera", 3, "depth", "z.png", "--distance-m", "0.4")
            self.assertIn("bias_mm 0.0", depth)

    def test_live_intrinsics_with_mock_sdk(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            setup_scripts(root)
            for role in ROLES:
                camera = root / role
                cfg = dict(serial=role + "-sn", width=640, height=480, fps=30)
                save(config_path(root, role), cfg)
                sdk = MagicMock()
                pipe = sdk.pipeline.return_value
                profile = pipe.start.return_value
                device = profile.get_device.return_value
                device.get_info.side_effect = ["wrong", "D435", cfg["serial"], "D435", "mock"]
                device.first_depth_sensor.return_value.get_depth_scale.return_value = .001
                stream = profile.get_stream.return_value
                stream.fps.return_value = 30
                stream.as_video_stream_profile.return_value.get_intrinsics.return_value = MagicMock(
                    width=640, height=480, fx=600., fy=601., ppx=320., ppy=240.,
                    model="none", coeffs=[0.] * 5)
                stream.get_extrinsics_to.return_value = MagicMock(
                    rotation=np.eye(3).ravel().tolist(), translation=[.01, 0., 0.])
                output = camera / "data/intrinsics/factory.json"
                with patch.dict(sys.modules, pyrealsense2=sdk), patch.object(sys, "path", sys.path.copy()), \
                        patch.object(sys, "argv", ["02_camera_intrinsics.py", "--live"]), \
                        patch("builtins.print"), patch("sys.stderr"):
                    entry = runpy.run_path(str(camera / "02_camera_intrinsics.py"))["main"]
                    with self.assertRaises(SystemExit) as error:
                        entry()
                    self.assertEqual(error.exception.code, 2)
                    self.assertFalse(output.exists())
                    entry()
                sdk.config.return_value.enable_device.assert_called_with(cfg["serial"])
                self.assertEqual(pipe.stop.call_count, 2)
                self.assertEqual(read(output)["serial"], cfg["serial"])
                self.assertEqual(read(output)["T_C_D"][0][3], .01)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            solve_wrist([(np.eye(4), np.eye(4))] * 20)

    def test_three_cameras(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            setup_scripts(root)
            board = read(ROOT / "board.json")
            scene = {}
            wp = ur_pose([.1, .2, .4, .2, .3, .1])
            scene["T_W_P"] = wp.tolist()
            offset = [.01, .02, .14, .02, .03, 0]
            rng = np.random.default_rng(25)
            for index, role in enumerate(ROLES):
                cfg = dict(read(config_path(ROOT, role)), serial=str(index))
                head = role == "head_camera"
                if not head:
                    cfg["tcp_offset"] = offset
                save(config_path(root, role), cfg)
                data = root / role / "data"
                save(data / "intrinsics/factory.json", dict(serial=str(index), color=cfg, depth=cfg))
                x = ur_pose([.03, .02, .04 * index, .1, -.05, .03])
                wb = ur_pose([index * .25, 0, 0, 0, 0, .2])
                scene[role] = {"id": "validation0", "T_W_B": wb.tolist()}
                for split, count in (("fit", 1 if head else 20), ("validation", 6)):
                    for i in range(count):
                        row = dict(cfg, id=split+str(i), role=role, split=split, board=board)
                        if head:
                            target = wp if split == "validation" else np.eye(4)
                            row["T_W_P"] = target.tolist()
                            cp = np.linalg.inv(x) @ target
                        else:
                            bf = ur_pose(rng.uniform(-.45, .45, 6))
                            row["tcp_pose"] = to_vector(bf @ ur_pose(offset))
                            cp = np.linalg.inv(wb @ bf @ x) @ wp
                        row["T_C_P"] = cp.tolist()
                        save(data / split / row["id"] / "sample.json", row)
                run_step(root, role, 5, "solve")
                result = read(data / "results/candidate.json")
                np.testing.assert_allclose(result["T_W_C" if head else "T_F_C"], x, atol=1e-8)
                run_step(root, role, 5, "validate")
                self.assertLess(read(data / "results/validation.json")["max_mm"], 1e-6)
            load_configs(root)
            stats = compare(scene, root)
            self.assertEqual(len(stats), 6)
            self.assertLess(max(r["max_mm"] for r in stats.values()), 1e-6)


if __name__ == "__main__":
    unittest.main()
