"""WS20 接触求解。独立 PhysX 场景积分，渲染场景只接收采样结果。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sapien
import trimesh
from scipy.spatial.transform import Rotation, Slerp

Pose = sapien.Pose
px = sapien.physx
# 放大毫米级接触特征，保持 kg、s 不变。长度、力乘 S，惯量和扭矩乘 S²。
S = 50.
HEAD_CUTS = [-.0478, -.02801, -.02649, -.0195, -.0148, -.011, -.00919, -.008, -.00649, -.003]

def _up(p):
    return Pose(p.p*S, p.q)

def _down(p):
    return Pose(p.p/S, p.q)


class GripLoss(RuntimeError):
    """执行已开始，不可换候选重抓。"""


class SimDHGripper:
    MOVING, EMPTY, HELD, LOST = range(4)

    def __init__(self, cfg):
        self.cfg = cfg
        self.status = self.EMPTY
        self.q = 0.
        self.grasp_gripper(**cfg["command"])

    def read_current_position(self):
        return round(1000*(self.cfg["zero_gap_m"] - 2*self.q)/self.cfg["stroke_m"])

    def read_set_position(self):
        return self.target_position

    def get_gripper_feedback(self):
        return self.status

    def grasp_gripper(self, position=260, velocity=50, force=50):
        """仅发指令，两侧由同一个物理时钟推进。"""
        if not (0 <= position <= 1000 and 1 <= velocity <= 100 and 20 <= force <= 100):
            raise ValueError("夹爪指令超出范围")
        self.target_position = position
        self.speed = self.cfg["finger_speed_m_s"]*velocity/100
        self.limit = self.cfg["normal_at_force_50_N"]*force/50
        self.target = (self.cfg["zero_gap_m"]-self.cfg["stroke_m"]*position/1000)/2
        self.status = self.MOVING


def _mesh(entity):
    shape, = entity.find_component_by_type(sapien.render.RenderBodyComponent).render_shapes
    part, = shape.parts
    return trimesh.Trimesh(part.vertices*shape.scale, part.triangles, process=False), shape.local_pose


def _bands(mesh, cuts):
    for cut in cuts:
        yield mesh.slice_plane([cut, 0, 0], [-1, 0, 0])
        mesh = mesh.slice_plane([cut, 0, 0], [1, 0, 0])
    yield mesh


def _post_pieces(mesh):
    # 沿圆周拆分内凹卡爪，再按轴向分出根部、卡口和导入面。
    angle = np.arctan2(*mesh.centroid[[2, 1]])
    edges = np.linspace(angle-.64, angle+.64, 9)
    for a, b in zip(edges, edges[1:]):
        sector = mesh.slice_plane(np.zeros(3), [0, -np.sin(a), np.cos(a)])
        sector = sector.slice_plane(np.zeros(3), [0, np.sin(b), -np.cos(b)])
        yield from _bands(sector, [-.011, -.009, -.007, -.006])


def _convex(builder, pieces, local, mat, tmp):
    # PhysX 动态体需要凸网格。以毫米烹制，加载时还原米，避免小特征被焊接。
    for mesh in pieces:
        if len(mesh.vertices) < 4 or np.linalg.matrix_rank(mesh.vertices-mesh.centroid, tol=1e-7)<3:
            continue
        path = str(Path(tmp)/f"{len(list(Path(tmp).iterdir()))}.stl")
        mesh.apply_scale(1000).export(path)
        builder.add_convex_collision_from_file(path, pose=_up(local), scale=[.001*S]*3, material=mat)


def _settings(body, offset):
    for shape in body.collision_shapes:
        shape.contact_offset = offset*S
        if "_post" in body.entity.name or "_plate" in body.entity.name:
            shape.set_collision_groups([2, 1, 0, 0])
    if hasattr(body, "solver_position_iterations"):
        body.solver_position_iterations = 32
        body.solver_velocity_iterations = 8


def _material(cfg):
    # PhysX 默认对两侧摩擦取平均，金属侧设零，使配对值等于配置的摩擦系数。
    return px.PhysxMaterial(2*cfg["static_friction"], 2*cfg["dynamic_friction"],
                            cfg.get("restitution", 0.))


def _finger_pieces(mesh, sign):
    """PGI CAD 沿指长分割，防止整体凸包填平指根和指腹之间的空隙。"""
    axis = [0, sign, 0]
    for cut in (.006, .021001, .02271, .0475, .0485):
        origin = [0, sign * cut, 0]
        block = mesh.slice_plane(origin, -np.array(axis))
        if cut == .021001:
            # L 形安装座，分开横梁和立边。
            for direction in (1, -1):
                yield block.slice_plane([0, 0, sign * .007251], [0, 0, sign * direction])
        else:
            yield block
        mesh = mesh.slice_plane(origin, axis)
    yield mesh


class Physics:
    def __init__(self, parts, assignment, drivers, ws, fps, *, rigid_fingers=False):
        original = px.get_scene_config()
        try:
            px.set_scene_config(gravity=[0,0,-9.81*S])
            self.scene = sapien.Scene([px.PhysxCpuSystem()])
        finally:
            px.set_scene_config(original)
        cfg = ws["grasp_preview"]
        self.steps = cfg["physics"]["substeps"]
        self.dt = 1/(fps*self.steps)
        self.scene.set_timestep(self.dt)
        self.parts = parts
        self.heads, self.holders, self.fingers = {}, {}, []
        self.drivers = drivers
        self.assignment = assignment
        self.offset = ws["contact_offset_m"]
        self.elapsed = 0.
        self.stiffness = cfg["pad"]["stiffness_N_m"]
        self.normal = np.zeros(4)
        self.rigid_normal = np.zeros(4)
        self.post_normal = np.zeros(2)
        self.tail_mass = np.concatenate([np.full(c["elements"], c["mass_per_m_kg"]*
                                     c["length_m"]/c["elements"]) for c in
                                     (ws["cable"]["sleeve"], ws["cable"]["wire"])])
        holder_mat = _material(ws["holder_material"])
        table = self.scene.create_actor_builder()
        table.add_box_collision(half_size=np.array([1, 1, .02])*S, material=holder_mat)
        table.set_initial_pose(Pose([0, 0, (next(iter(parts.clips.values())).base.pose.p[2]-.02)*S]))
        table.build_static(name="table")
        with TemporaryDirectory(prefix="ws20_physx_") as tmp:
            for side, name in assignment.items():
                clip = parts.clips[name]
                self._head(name, clip, ws[name]["connector"], tmp)
                self._holder(name, clip, holder_mat, tmp)
                drivers[side] = SimDHGripper(cfg["gripper"])
            if rigid_fingers:
                # 4/8 为指体与接插件专用配对。保留头部原来的胶垫、桌面与支座接触。
                for head in self.heads.values():
                    for shape in head.collision_shapes:
                        group, mask, ignore, ident = shape.collision_groups
                        shape.set_collision_groups([group | 8, mask | 4, ignore, ident])
            self._build_fingers(cfg, rigid_fingers, tmp)

    def _build_fingers(self, cfg, rigid_fingers, tmp):
        mat = _material(cfg["pad"])
        for i, pad in enumerate(self.parts.pads.entities.values()):
            driver = list(self.drivers.values())[i//2]
            base = self.scene.create_actor_builder()
            base.set_initial_pose(_up(pad.pose))
            anchor = base.build_kinematic().find_component_by_type(px.PhysxRigidDynamicComponent)
            b = self.scene.create_actor_builder()
            b.add_box_collision(half_size=self.parts.pads.half_size*S, material=mat)
            if rigid_fingers:
                # 胶垫系和指体系同向。局部变换直接取 CAD 装配偏移，避免世界坐标舍入。
                link = self.parts.pads.links[i]
                mesh, local = _mesh(link.entity)
                relative = Pose(-self.parts.pads.local[i]) * local
                sign = 1 if "_up_" in link.name else -1
                _convex(b, _finger_pieces(mesh, sign), relative,
                        _material(cfg["rigid_finger"]), tmp)
            # 沿用原有驱动等效质量，不重复叠加 CAD 的质量。
            b.set_mass_and_inertia(.04, Pose(), np.array([4e-6, 2e-6, 3e-6])*S**2)
            b.set_initial_pose(_up(pad.pose))
            finger = b.build(name=f"pad{i}").find_component_by_type(px.PhysxRigidDynamicComponent)
            if rigid_fingers and len(finger.collision_shapes) != 8:
                raise RuntimeError(f"{link.name} 指体凸分块加载不完整")
            if rigid_fingers:
                # 凸分块仅用于指体与头部。安装座近似凸包不能参与同夹爪自碰撞。
                for shape in finger.collision_shapes:
                    if isinstance(shape, px.PhysxCollisionShapeConvexMesh):
                        shape.set_collision_groups([4, 8, 0, 0])
            finger.disable_gravity = True
            _settings(finger, self.offset)
            joint = self.scene.create_drive(anchor, Pose(), finger, Pose())
            joint.set_limit_x(-.024*S, .016*S)
            joint.set_limit_y(0, 0)
            joint.set_limit_z(0, 0)
            joint.set_limit_twist(0, 0)
            joint.set_limit_pyramid(0, 0, 0, 0)
            # 本版本 D6 的 limit 限制单步冲量，须乘物理步长。
            joint.set_drive_property_x(cfg["pad"]["stiffness_N_m"], 75., driver.limit*S*self.dt)
            self.fingers.append((anchor, finger, joint, driver))

    def _head(self, name, clip, cfg, tmp):
        b = self.scene.create_actor_builder()
        mesh, local = _mesh(clip.connector)
        _convex(b, _bands(mesh, HEAD_CUTS), local, px.PhysxMaterial(0, 0, 0), tmp)
        b.set_mass_and_inertia(cfg["mass_kg"], Pose(np.array(cfg["com_m"])*S), np.array(cfg["inertia_kg_m2"])*S**2)
        b.set_initial_pose(_up(clip.connector.pose))
        body = b.build(name=name).find_component_by_type(px.PhysxRigidDynamicComponent)
        _settings(body, self.offset)
        body.sleep_threshold = 0
        self.heads[name] = body

    def _holder(self, name, clip, mat, tmp):
        base = self.scene.create_actor_builder()
        mesh, local = _mesh(clip.base)
        path = str(Path(tmp)/f"{name}_plate.stl")
        mesh.export(path)
        base.add_nonconvex_collision_from_file(path, pose=_up(local), scale=[S]*3, material=mat)
        base.set_initial_pose(_up(clip.base.pose))
        _settings(base.build_static(name=name+"_plate").find_component_by_type(px.PhysxRigidStaticComponent), self.offset)
        ab = self.scene.create_articulation_builder()
        root = ab.create_link_builder()
        root.set_name(name+"_base")
        for i, post in enumerate(clip.posts):
            link = ab.create_link_builder(root)
            link.set_name(f"{name}_post{i}")
            mesh, local = _mesh(post.entity)
            _convex(link, _post_pieces(mesh), local, mat, tmp)
            axis = post.axis
            basis = np.column_stack([axis, [1,0,0], np.cross(axis, [1,0,0])])
            pivot = Pose(post.pivot*S, np.roll(Rotation.from_matrix(basis).as_quat(), 1))
            link.set_joint_properties("revolute", [[0., post.limit]], pivot, pivot)
            link.set_mass_and_inertia(.002, Pose(mesh.centroid*S), [1e-7*S**2]*3)
        ab.set_initial_pose(_up(clip.cad))
        art = ab.build(fix_root_link=True)
        art.set_qpos([p.limit for p in clip.posts])
        for joint, post in zip(art.active_joints, clip.posts):
            joint.set_drive_properties(post.k*S**2, post.c*S**2)
            joint.set_drive_target(0.)
            _settings(joint.child_link, self.offset)
        self.holders[name] = art

    def advance(self, closing):
        # 输入是两只腕部的轨迹和四指电机指令，工件不接收目标位姿。
        paths = []
        times = np.arange(1, self.steps+1)/self.steps
        for (anchor, _, _, _), pad in zip(self.fingers, self.parts.pads.entities.values()):
            a, b = anchor.entity_pose, _up(pad.pose)
            rot = Rotation.from_quat(np.roll([a.q, b.q], -1, axis=1))
            qs = np.roll(Slerp([0, 1], rot)(times).as_quat(), 1, axis=1)
            paths.append([Pose(a.p+t*(b.p-a.p), q) for t,q in zip(times,qs)])
        loads = {}
        for name, cable in self.parts.cables.items():
            # 柔性线在首次触台处截断悬垂静载，载荷作用在护套根部。
            supported = np.flatnonzero(cable.nodes[:,2] <= cable.floor+1e-5)
            n = supported[0]+1 if supported.size else len(self.tail_mass)
            loads[name] = (self.tail_mass[:n].sum(), cable.base)
        self.normal.fill(0)
        self.rigid_normal.fill(0)
        self.post_normal.fill(0)
        for step in range(self.steps):
            if closing:
                self.elapsed += self.dt
            # 两指共用闭合行程。以实际平均行程限制弹簧预压，避免两个
            # 独立且始终饱和的电机在重力下同时向一侧漂移。
            positions = [-j.relative_pose.p[0]/S for _, _, j, _ in self.fingers]
            for i,(anchor, finger, joint, driver) in enumerate(self.fingers):
                anchor.kinematic_target = paths[i][step]
                q = np.clip(driver.target, -driver.speed*self.elapsed, driver.speed*self.elapsed)
                mean = (positions[i]+positions[i^1])/2
                q = min(q, mean + driver.limit/self.stiffness)
                joint.drive_target = Pose([-q*S, 0, 0])
            for name, body in self.heads.items():
                mass, root = loads[name]
                body.add_force_at_point([0,0,-9.81*S*mass], root*S)
            self.scene.step()
            for contact in self.scene.get_contacts():
                a,b = (c.entity.name for c in contact.bodies)
                finger_idx = 1 if a in self.heads else 0
                if a in self.heads:
                    a,b = b,a
                if b not in self.heads:
                    continue
                for pt in contact.points:
                    if a.startswith("pad"):
                        force = abs(pt.impulse @ pt.normal)/self.steps/self.dt/S
                        self.normal[int(a[-1])] += force
                        if isinstance(contact.shapes[finger_idx], px.PhysxCollisionShapeConvexMesh):
                            self.rigid_normal[int(a[-1])] += force
                    elif "_post" in a:
                        self.post_normal[list(self.heads).index(b)] += abs(pt.impulse @ pt.normal)/self.steps/self.dt/S
        q = np.array([-joint.relative_pose.p[0]/S for _,_,joint,_ in self.fingers])
        for i,(side, name) in enumerate(self.assignment.items()):
            self.drivers[side].q = q[2*i:2*i+2].mean()
            clip = self.parts.clips[name]
            clip.connector.set_pose(_down(self.heads[name].entity_pose))
            for post, joint, angle in zip(clip.posts, self.holders[name].active_joints, self.holders[name].qpos):
                post.entity.set_pose(_down(joint.child_link.entity_pose))
                post.angle = angle
        return q
