"""B0 静态预览的原网格碰撞与逐三角面检查。"""
from itertools import combinations

import numpy as np
import sapien
from sapien import physx

FINGERS = tuple(f"{side}_pgi_{finger}_Link" for side in ("left", "right")
                for finger in ("up", "down"))


def use_triangle_mesh(builder, material=None):
    """只接受视觉与碰撞共用一份网格且局部位姿相同的零件。"""
    visual, = builder.visual_records
    collision, = builder.collision_records
    if visual.filename != collision.filename or not np.array_equal(visual.scale, collision.scale):
        raise ValueError(f"{builder.name} 的碰撞网格与视觉网格不一致")
    np.testing.assert_allclose(visual.pose.to_transformation_matrix(),
                               collision.pose.to_transformation_matrix(), atol=1e-7)
    builder.collision_records.clear()
    builder.add_nonconvex_collision_from_file(
        visual.filename, pose=visual.pose, scale=visual.scale,
        material=material if material is not None else collision.material,
    )


def build_robot(scene, loader, urdf, contact_offset):
    # 普通三角网格不能直接作为动态关节的碰撞形状。静态预览用随动的运动学刚体。
    (articulation,), _, _ = loader.parse(str(urdf))
    builders = {}
    for link in articulation.link_builders:
        # Keep the DAE cap, tube and joint materials separate for rendering.
        if link.name.startswith("ur3"):
            for visual in link.visual_records:
                visual.material = None
        if link.name not in FINGERS:
            continue
        use_triangle_mesh(link)
        body = scene.create_actor_builder()
        body.collision_records.extend(link.collision_records)
        link.collision_records.clear()
        builders[link.name] = body
    robot = articulation.build()
    for name in FINGERS:
        builder = builders[name]
        builder.set_initial_pose(robot.find_link_by_name(name).entity_pose)
        entity = builder.build_kinematic(name=name + "_mesh")
        shape, = entity.find_component_by_type(physx.PhysxRigidDynamicComponent).collision_shapes
        shape.contact_offset = contact_offset
    return robot


def sync_fingers(scene, robot):
    """静态回放设置关节角后同步碰撞体。不对关节施加力。"""
    entities = {e.name: e for e in scene.entities}
    for name in FINGERS:
        entities[name + "_mesh"].set_pose(robot.find_link_by_name(name).entity_pose)


def _sorted_faces(vertices, triangles):
    # 忽略导入时顶点焊接和三角面重排，保留每个三角形的三个顶点。
    faces = np.asarray(vertices)[triangles]
    order = np.lexsort(faces.transpose(2, 0, 1))
    rows = np.take_along_axis(faces, order[:, :, None], axis=1).reshape(-1, 9)
    return rows[np.lexsort(rows.T)]


def check_meshes(scene, robot, parts):
    """核对实际碰撞面，排除同一座内根部的切分接缝。"""
    from mplib import Pose
    from mplib.collision_detection import fcl

    sync_fingers(scene, robot)
    entities = {e.name: e for e in scene.entities}
    objects = {}
    pieces = dict(parts)
    owners = {}
    for clip in parts.clips.values():
        for post in clip.posts:
            pieces[post.entity.name] = post.entity
            owners[post.entity.name] = clip.base.name
    for cable in parts.cables.values():
        for segment in cable.segments:
            pieces[segment.name] = segment
            owners[segment.name] = cable.head.name
    for name in (*FINGERS, *pieces):
        if name in FINGERS:
            entity = robot.find_link_by_name(name).entity
            body = entities[name + "_mesh"].find_component_by_type(physx.PhysxRigidDynamicComponent)
        else:
            entity = pieces[name]
            body = entity.find_component_by_type(physx.PhysxRigidStaticComponent)
            if body is None:
                body = entity.find_component_by_type(physx.PhysxRigidDynamicComponent)
        mesh, = body.collision_shapes
        visual, = entity.find_component_by_type(sapien.render.RenderBodyComponent).render_shapes
        part, = visual.parts
        if not isinstance(mesh, physx.PhysxCollisionShapeTriangleMesh):
            raise ValueError(f"{name} 未使用完整三角网格")
        pose = body.entity_pose * mesh.local_pose
        np.testing.assert_allclose(pose.to_transformation_matrix(),
                                   (entity.get_pose() * visual.local_pose).to_transformation_matrix(), atol=1e-6)
        vertices = mesh.vertices * mesh.scale
        np.testing.assert_allclose(_sorted_faces(vertices, mesh.triangles),
                                   _sorted_faces(part.vertices * visual.scale, part.triangles),
                                   atol=1e-7, rtol=0)
        model = fcl.BVHModel()
        model.begin_model(len(mesh.triangles), len(vertices))
        model.add_sub_model(vertices, mesh.triangles.astype(np.int32))
        model.end_model()
        objects[name] = fcl.CollisionObject(model, Pose(pose.p, pose.q))
        print(f"{name}: {len(mesh.triangles)} 个三角面与视觉网格一致")
    return [(a, b) for a, b in combinations(objects, 2)
            if owners.get(a, a) != owners.get(b, b)
            and fcl.collide(objects[a], objects[b]).is_collision()]


class FingerPads:
    """胶垫覆盖 CAD 指腹平面，受压时接触面沿法向退让，背面缩入指体。"""

    def __init__(self, scene, robot, cfg):
        self.cfg = cfg
        self.links = [robot.find_link_by_name(name) for name in FINGERS]
        self.entities = {}
        self.local = []
        self.half_size = np.array([cfg["thickness_m"], cfg["length_m"], cfg["width_m"]]) / 2
        x, y, z = cfg["finger_surface_center_m"]
        for name, link in zip(FINGERS, self.links):
            sign = 1 if "_up_" in name else -1
            xyz = np.array([x-self.half_size[0], sign*y, sign*z])
            self.local.append(xyz)
            builder = scene.create_actor_builder()
            builder.add_box_visual(half_size=self.half_size, material=[.115, .115, .125])
            builder.add_box_collision(half_size=self.half_size)
            builder.set_initial_pose(link.entity_pose * sapien.Pose(xyz))
            self.entities[name+"_pad"] = builder.build_kinematic(name=name+"_pad")

    def sync(self, compression):
        for i, pad in enumerate(self.entities.values()):
            pad.set_pose(self.links[i].entity_pose * sapien.Pose(self.local[i]+[compression[i], 0, 0]))
