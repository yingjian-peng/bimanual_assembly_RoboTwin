"""Static model inspection. No hardware connection."""
from pathlib import Path
import argparse
import time
import pybullet as p

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true", help="verify mounts without opening GUI")
args = parser.parse_args()
initial = {}
config = Path(__file__).resolve().parent / "references/official/ur/initial_positions.yaml"
for line in config.read_text(encoding="utf-8-sig").splitlines():
    line = line.split("#", 1)[0].strip()
    if line:
        key, value = line.split(":")
        initial[key] = float(value)

p.connect(p.DIRECT if args.check else p.GUI)
try:
    body = p.loadURDF(Path(__file__).with_name("dual_pgi.urdf").as_posix(), useFixedBase=True)
    links = {}
    for i in range(p.getNumJoints(body)):
        info = p.getJointInfo(body, i)
        links[info[12].decode()] = i
        if info[2] == p.JOINT_REVOLUTE:
            key = info[1].decode().split("_robot")[-1]
            p.resetJointState(body, i, initial[key])

    def pose(name):
        return p.getLinkState(body, links[name])[4:6]

    for side, arm in (("left", "ur3"), ("right", "ur3e")):
        flange = pose(arm + "_robottool0")
        for suffix, offset in (("base_link", 0), ("tool_Link", 0.1614)):
            actual = pose(side + "_pgi_" + suffix)
            expected = p.multiplyTransforms(*flange, [0, 0, offset], [0, 0, 0, 1])
            delta = p.getDifferenceQuaternion(actual[1], expected[1])[:3]
            if max(map(abs, delta)) > 1e-5 or max(abs(a-b) for a,b in zip(actual[0], expected[0])) > 1e-5:
                raise ValueError(f"{side} {suffix} transform mismatch")
        print(side, "mount and TCP verified", actual[0])
    if not args.check:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.resetDebugVisualizerCamera(1.65, 20, -22, [0, -0.16, 0.97])
        while p.isConnected():
            time.sleep(0.05)
finally:
    if p.isConnected():
        p.disconnect()
