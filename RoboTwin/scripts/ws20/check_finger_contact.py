"""无渲染对照测试：在胶垫外侧用 PGI 指体推动自由球和接插件，核对接触和位移。"""
import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sapien
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "RoboTwin"))
from envs.custom._ws20_grip import HEAD_CUTS, S, _bands, _convex, _finger_pieces, _settings, px, Pose


def probe(name, sign, enabled, target):
    scene = sapien.Scene([px.PhysxCpuSystem()])
    scene.set_timestep(1 / 1200)
    builder = scene.create_actor_builder()
    mat = px.PhysxMaterial(.6, .4, 0)
    center = np.array([.02165, .0613 * sign, .0174 * sign])
    builder.add_box_collision(half_size=np.array([.00085, .0137, .00925]) * S, material=mat)
    with TemporaryDirectory() as tmp:
        if enabled:
            mesh = trimesh.load(ROOT / "dual_arm_model/modules/pgi" / f"pgi_{name}_Link.stl")
            _convex(builder, _finger_pieces(mesh, sign), Pose(-center), mat, tmp)
        builder.set_initial_pose(Pose(center * S))
        finger = builder.build_kinematic(name="pad0").find_component_by_type(px.PhysxRigidDynamicComponent)
    _settings(finger, .0001)
    for shape in finger.collision_shapes:
        if isinstance(shape, px.PhysxCollisionShapeConvexMesh):
            shape.set_collision_groups([4, 8, 0, 0])

    # 接触点选在胶垫前缘之外，工件自由运动，不受重力、支座或线缆约束。
    obj = scene.create_actor_builder()
    with TemporaryDirectory() as tmp:
        if target == "sphere":
            obj.add_sphere_collision(radius=.002 * S, material=mat)
            start = np.array([.0205, .035 * sign, .0174 * sign])
        else:
            mesh = trimesh.load(ROOT / "dual_arm_model/modules" / f"ws20_{target}" / "connector.stl")
            local = Pose([0, 0, 0], [2**-.5, 0, -2**-.5, 0])
            _convex(obj, _bands(mesh, HEAD_CUTS), local, px.PhysxMaterial(0, 0, 0), tmp)
            cfg = json.loads((ROOT / "RoboTwin/assets/custom/b0/ws20.json").read_text())[target]["connector"]
            obj.set_mass_and_inertia(cfg["mass_kg"], Pose(np.array(cfg["com_m"])*S),
                                     np.array(cfg["inertia_kg_m2"])*S**2)
            start = np.array([.0225 - mesh.bounds[1, 2], .032 * sign, .0174 * sign + .023])
        obj.set_initial_pose(Pose(start * S))
        body = obj.build(name=target).find_component_by_type(px.PhysxRigidDynamicComponent)
    body.disable_gravity = True
    _settings(body, .0001)
    for shape in body.collision_shapes:
        shape.set_collision_groups([9, 5, 0, 0])
    impulse = 0.
    for i in range(60):
        finger.kinematic_target = Pose((center - np.array([.00005 * (i+1), 0, 0])) * S)
        scene.step()
        for contact in scene.get_contacts():
            j = next(k for k, actor in enumerate(contact.bodies) if actor.entity.name == "pad0")
            assert isinstance(contact.shapes[j], px.PhysxCollisionShapeConvexMesh)
            impulse += sum(abs(pt.impulse @ pt.normal) for pt in contact.points)
    dx = (body.entity_pose.p[0] / S - start[0]) * 1000
    print(f"{target} {name} rigid={enabled} ΔX={dx:.4f} mm")
    if target == "sphere" or not enabled:
        np.testing.assert_allclose(dx, -2 if enabled else 0, atol=.1)
    else:
        assert dx < -.1
    assert (impulse > 0) == enabled


if __name__ == "__main__":
    for name, sign in (("up", 1), ("down", -1)):
        for enabled in (False, True):
            for target in ("sphere", "plug", "socket"):
                probe(name, sign, enabled, target)
