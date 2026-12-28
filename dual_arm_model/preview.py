"""Static model inspection. No hardware connection."""
from pathlib import Path
import xml.etree.ElementTree as ET
import argparse
import json
import time
import pybullet as p

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true", help="verify mounts without opening GUI")
args = parser.parse_args()
config = json.loads(Path(__file__).with_name("pregrasp.json").read_text(encoding="utf-8"))
initial = config["joints"]

p.connect(p.DIRECT if args.check else p.GUI)
try:
    urdf = Path(__file__).with_name("dual_pgi.urdf")
    source = ET.parse(urdf)
    body = p.loadURDF(urdf.as_posix(), useFixedBase=True)
    links = {}
    for i in range(p.getNumJoints(body)):
        info = p.getJointInfo(body, i)
        links[info[12].decode()] = i
        if info[2] == p.JOINT_REVOLUTE:
            key = info[1].decode()
            p.resetJointState(body, i, initial[key])

    def pose(name):
        return p.getLinkState(body, links[name])[4:6]

    for side, arm in (("left", "ur3"), ("right", "ur3e")):
        flange = pose(arm + "_robottool0")
        for suffix, joint in (("base_link", "mount"), ("tool_Link", "tool")):
            origin = source.find(f"./joint[@name='{side}_pgi_{joint}_joint']/origin")
            offset = list(map(float, origin.get("xyz").split()))
            actual = pose(side + "_pgi_" + suffix)
            expected = p.multiplyTransforms(*flange, offset, [0, 0, 0, 1])
            delta = p.getDifferenceQuaternion(actual[1], expected[1])[:3]
            if max(map(abs, delta)) > 1e-5 or max(abs(a-b) for a,b in zip(actual[0], expected[0])) > 1e-5:
                raise ValueError(f"{side} {suffix} transform mismatch")
        target = config["targets"][side]
        xyz = [target[i][3] + config["origin"][i] for i in range(3)]
        rotation = p.getMatrixFromQuaternion(actual[1])
        if (max(abs(a-b) for a,b in zip(actual[0], xyz)) > 1e-6 or
                max(abs(rotation[3*i+j]-target[i][j]) for i in range(3) for j in range(3)) > 1e-6):
            raise ValueError(f"{side} pregrasp mismatch")
        print(side, "mount and TCP verified", actual[0])
    if not args.check:
        p.changeVisualShape(body, links["base_connector_link"], rgbaColor=[0.16, 0.49, 0.72, 1.0])
        p.changeVisualShape(body, links["base_camera_link"], rgbaColor=[0.68, 0.74, 0.79, 1.0])
        origin = config["origin"]
        for i in range(3):
            color = [int(j == i) for j in range(3)]
            end = origin.copy()
            end[i] += 0.19
            p.addUserDebugLine(origin, end, color, lineWidth=4)
            p.addUserDebugText("XYZ"[i], end, color)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.resetDebugVisualizerCamera(1.65, 20, -22, [0, -0.16, 0.97])
        while p.isConnected():
            time.sleep(0.05)
finally:
    if p.isConnected():
        p.disconnect()
