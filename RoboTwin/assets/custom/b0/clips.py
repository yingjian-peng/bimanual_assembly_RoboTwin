"""WS20 轴向取件试验：原三角面接触约束 + 六个独立的等效扭簧。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sapien
import trimesh
from mplib import Pose
from mplib.collision_detection import fcl
from scipy.spatial.transform import Rotation

from .collision import _sorted_faces


class WS20Parts(dict):
    """保留四个零件的原有访问方式，座的运动部件由 clips 管理。"""

    def __init__(self):
        super().__init__()
        self.clips = {}
        self.cables = {}

    def update_cables(self, dt):
        for cable in self.cables.values():
            cable.update(dt)

    def update_clips(self, dt):
        for clip in self.clips.values():
            clip.update(dt)


def _split(mesh):
    # CAD 的 -X 朝上，X=0 为支柱根部。跨根部的小圆角面随支柱一起运动。
    moving = mesh.triangles[:, :, 0].min(axis=1) < -1e-8
    plate = mesh.submesh([~moving], append=True, repair=False)
    posts = mesh.submesh([moving], append=True, repair=False).split(
        only_watertight=False, repair=False)
    if len(posts) != 3:
        raise ValueError("WS20 座应有三个独立支柱，请核对 CAD 根部截面")
    pieces = [plate, *sorted(posts, key=lambda m: np.arctan2(*m.centroid[[2, 1]]))]
    combined = trimesh.util.concatenate(pieces)
    np.testing.assert_array_equal(_sorted_faces(mesh.vertices, mesh.faces),
                                  _sorted_faces(combined.vertices, combined.faces))
    return pieces


def _surface(mesh):
    model = fcl.BVHModel()
    model.begin_model(len(mesh.faces), len(mesh.vertices))
    model.add_sub_model(mesh.vertices, mesh.faces.astype(np.int32))
    model.end_model()
    return fcl.CollisionObject(model)


class Post:
    def __init__(self, mesh, entity, cfg):
        self.entity = entity
        self.surface = _surface(mesh)
        radial = mesh.centroid.copy()
        radial[0] = 0
        radial /= np.linalg.norm(radial)
        self.axis = np.cross([-1, 0, 0], radial)
        self.pivot = radial * cfg["root_radius_m"] + [cfg["pivot_depth_m"], 0, 0]
        self.limit = np.deg2rad(cfg["max_angle_deg"])
        self.k = cfg["stiffness_Nm_rad"]
        self.c = cfg["damping_Nms_rad"]
        self.angle = 0.0
        self.reaction_Nm = 0.0

    def transform(self, angle):
        rotation = Rotation.from_rotvec(self.axis * angle)
        return self.pivot - rotation.apply(self.pivot), np.roll(rotation.as_quat(), 1)

    def minimum_angle(self, connector, cad):
        # 在允许的张角内寻找与接插件表面分离的最小角度。
        def intersects(angle):
            world = cad * sapien.Pose(*self.transform(angle))
            self.surface.set_pose(Pose(world.p, world.q))
            return fcl.collide(self.surface, connector).is_collision()

        if not intersects(0):
            return 0.0
        lo, hi = 0.0, self.limit
        if intersects(hi):
            raise ValueError(f"{self.entity.name} 达到最大张角仍有干涉，请检查工件位置")
        for _ in range(14):
            mid = (lo + hi) / 2
            if intersects(mid):
                lo = mid
            else:
                hi = mid
        return min(hi + 1e-5, self.limit)  # 留出单精度位姿舍入余量

    def advance(self, lower, dt, cad):
        # 无惯量单向接触，后向欧拉解 c*dθ/dt + k*θ = 接触力矩。
        old = self.angle
        if dt == 0:  # 初始装入后静平衡
            self.angle = lower
            self.reaction_Nm = self.k * lower
        else:
            free = old * self.c / (self.c + self.k * dt)
            self.angle = max(lower, free)
            self.reaction_Nm = max(0.0, self.k * self.angle + self.c * (self.angle - old) / dt)
        self.entity.set_pose(cad * sapien.Pose(*self.transform(self.angle)))


class Clip:
    def __init__(self, scene, holder, base, connector, cfg, offset):
        visual, = holder.visual_records
        collision, = holder.collision_records
        self.cad = base * visual.pose
        self.connector = connector
        shape, = connector.find_component_by_type(sapien.render.RenderBodyComponent).render_shapes
        self.local = shape.local_pose
        part, = shape.parts
        self.surface = _surface(trimesh.Trimesh(part.vertices * shape.scale, part.triangles, process=False))
        self.posts = []
        mesh = trimesh.load_mesh(visual.filename, process=False)
        mesh.merge_vertices(digits_vertex=10)
        with TemporaryDirectory(prefix="ws20-") as tmp:
            for i, piece in enumerate(_split(mesh)):
                path = str(Path(tmp) / f"{i}.stl")
                piece.export(path)
                builder = scene.create_actor_builder()
                pose = visual.pose if i == 0 else sapien.Pose()
                builder.add_visual_from_file(path, pose=pose, material=visual.material)
                builder.add_nonconvex_collision_from_file(path, pose=pose, material=collision.material)
                builder.set_initial_pose(base if i == 0 else self.cad)
                if i == 0:
                    self.base = builder.build_static(name=holder.name)
                    body = self.base.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
                else:
                    entity = builder.build_kinematic(name=f"{holder.name}_post{i}")
                    self.posts.append(Post(piece, entity, cfg))
                    body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                body.collision_shapes[0].contact_offset = offset
        self.update(0)

    def update(self, dt):
        if dt < 0:
            raise ValueError("dt 应为非负秒数")
        pose = self.connector.get_pose() * self.local
        self.surface.set_pose(Pose(pose.p, pose.q))
        limits = [post.minimum_angle(self.surface, self.cad) for post in self.posts]
        for post, lower in zip(self.posts, limits):
            post.advance(lower, dt, self.cad)
