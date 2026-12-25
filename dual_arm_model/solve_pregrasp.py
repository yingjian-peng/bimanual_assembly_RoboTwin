"""Offline URDF IK for the two PGI reference TCPs. No hardware access."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent


def transform(xyz, rotation):
    mat = np.eye(4)
    mat[:3, :3] = rotation.as_matrix()
    mat[:3, 3] = xyz
    return mat


def chain(joints, child):
    path = []
    while child != "world":
        joint = joints[child]
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz"), sep=" ")
        rpy = np.fromstring(origin.get("rpy"), sep=" ")
        path.append((joint, transform(xyz, Rotation.from_euler("xyz", rpy))))
        child = joint.find("parent").get("link")
    return path[::-1]


def forward(path, angles=()):
    angles = iter(angles)
    pose = np.eye(4)
    for joint, offset in path:
        pose = pose @ offset
        if joint.get("type") != "fixed":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            pose = pose @ transform(np.zeros(3), Rotation.from_rotvec(axis * next(angles)))
    return pose


def main():
    joints = {j.find("child").get("link"): j for j in ET.parse(ROOT / "dual_pgi.urdf").findall("joint")}
    bases = [forward(chain(joints, arm + "_robotbase_link")) for arm in ("ur3", "ur3e")]
    origin = (bases[0][:3, 3] + bases[1][:3, 3]) / 2
    result = {"origin": origin.tolist(), "joints": {}, "targets": {}}
    # Seed the elbow-out solutions. The TCP targets use platform axes, in metres.
    for side, sign, base, seed in [
        ("left", -1, bases[0], [-25, -65, 90, -100, -60, -25]),
        ("right", 1, bases[1], [-155, -115, -90, -85, 60, 30]),
    ]:
        path = chain(joints, side + "_pgi_tool_Link")
        tcp = transform([sign * 0.10, -0.40, 0.10], Rotation.from_euler("y", -sign * 89.999, degrees=True))
        target = tcp.copy()
        target[:3, 3] += origin
        local = np.linalg.inv(base) @ target
        result["targets"][side] = tcp.tolist()
        print(side, "URDF base_link -> TCP [m, rotvec rad]:",
              np.r_[local[:3, 3], Rotation.from_matrix(local[:3, :3]).as_rotvec()])

        def residual(q):
            actual = forward(path, q)
            rotation = Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3])
            return np.r_[actual[:3, 3] - target[:3, 3], rotation.as_rotvec()]

        sol = least_squares(residual, np.radians(seed), gtol=1e-12, xtol=1e-12, ftol=1e-12)
        if not sol.success or np.max(np.abs(sol.fun)) > 1e-8:
            raise ValueError(f"{side}: no accurate IK solution")
        moving = [j for j, _ in path if j.get("type") != "fixed"]
        for joint, angle in zip(moving, sol.x):
            lim = joint.find("limit")
            if not float(lim.get("lower", "-inf")) <= angle <= float(lim.get("upper", "inf")):
                raise ValueError(f"{joint.get('name')} outside joint limits")
            result["joints"][joint.get("name")] = float(angle)
    (ROOT / "pregrasp.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
