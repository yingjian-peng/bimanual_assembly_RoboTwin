"""WS20 刚性头与柔性尾段。CAD 局部 -X 由插接端指向线尾。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sapien
import trimesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def _split(mesh, lengths):
    """沿原网格切分，不缩小外径，不生成遮挡内部孔道的端盖。"""
    x = mesh.vertices[:, 0]
    root = x.min() + sum(lengths)
    remainder = mesh
    pieces = []
    for cut in root - np.r_[0., np.cumsum(lengths[:-1])]:
        nearest = x[np.argmin(abs(x - cut))]
        if abs(nearest - cut) < 1e-8:
            cut = nearest
        pieces.append(remainder.slice_plane([cut, 0, 0], [1, 0, 0]))
        remainder = remainder.slice_plane([cut, 0, 0], [-1, 0, 0])
    pieces.append(remainder)
    np.testing.assert_allclose(sum(piece.area for piece in pieces), mesh.area, rtol=1e-6)
    return root, pieces


class Cable:
    """不可伸长离散杆。两段共用连续中心线，每个单元的碰撞与外观同步运动。"""

    def __init__(self, scene, builder, pose, cfg, offset, table_z, direction):
        visual, = builder.visual_records
        collision, = builder.collision_records
        self.local = visual.pose
        sections = [cfg["sleeve"], cfg["wire"]]
        lengths, stiffness, density, colors = [], [], [], []
        for section in sections:
            n = section["elements"]
            lengths.extend([section["length_m"] / n] * n)
            stiffness.extend([section["EI_Nm2"]] * n)
            density.extend([section["mass_per_m_kg"]] * n)
            colors.extend([section["rgb"]] * n)
        self.lengths = np.asarray(lengths)
        self.damping = cfg["damping_time_s"]
        if min(lengths + stiffness + density) <= 0 or self.damping < 0:
            raise ValueError("线缆长度、刚度、线密度须为正，阻尼时间不得为负")
        self._beam(np.asarray(stiffness), np.asarray(density))
        mesh = trimesh.load_mesh(visual.filename, process=False)
        # CAD 仅画出 25 mm 直线段。固定护套接缝，沿局部 -X 延伸至实物长度。
        wire = cfg["wire"]
        x = mesh.vertices[:, 0]
        seam = x.min() + wire["cad_length_m"]
        tail = x < seam - 1e-8
        self.radius = np.linalg.norm(mesh.vertices[tail, 1:], axis=1).max()
        x[tail] = seam + (x[tail] - seam) * wire["length_m"] / wire["cad_length_m"]
        self.sleeve_end = cfg["sleeve"]["elements"] - 1
        self.radii = np.where(np.arange(len(lengths)) < cfg["sleeve"]["elements"], 0.0062, self.radius)
        self.floor = table_z + self.radii + 0.00005  # 桌面接触留 50 µm 数值余量
        self.direction = direction / np.linalg.norm(direction)
        self.root, pieces = _split(mesh, self.lengths)
        self.segments = []
        with TemporaryDirectory(prefix="ws20_cable_") as tmp:
            for i, piece in enumerate(pieces):
                path = str(Path(tmp) / f"{i}.stl")
                piece.export(path)
                b = scene.create_actor_builder()
                local = self.local if i == 0 else sapien.Pose()
                material = visual.material if i == 0 else colors[i-1]
                b.add_visual_from_file(path, pose=local, material=material)
                b.add_nonconvex_collision_from_file(path, pose=local, material=collision.material)
                b.set_initial_pose(pose if i == 0 else pose * self.local)
                key = builder.name if i == 0 else f"{builder.name}_cable_{i}"
                entity = b.build_kinematic(name=key)
                body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                body.collision_shapes[0].contact_offset = offset
                if i == 0:
                    self.head = entity
                else:
                    self.segments.append(entity)
        self.update(0)

    def _beam(self, ei, density):
        # 节点横向位移为自由度，根部固支。相邻段的相对转角由斜率差近似。
        size = len(ei)
        diff = np.eye(size) - np.eye(size, k=-1)
        self.diff = diff
        self.integrate = np.tril(np.ones_like(diff)) * self.lengths
        compliance = self.lengths / (2 * ei)
        self.k = 1 / (compliance + np.r_[0., compliance[:-1]])
        mass = self.lengths * density
        self.mass = (mass + np.r_[mass[1:], 0.]) / 2

    def _solve(self, base, axis, dt, contacts):
        # 以单位切向为未知量，最小化弯曲能、重力势能及隐式时间步的惯性项。
        n = len(self.lengths)
        if not dt:
            angle = np.minimum(self.lengths.cumsum() * 18, 2.0)[:, None]
            guess = np.cos(angle)*axis + np.sin(angle)*self.direction
            guess /= np.linalg.norm(guess, axis=1)[:, None]
        else:
            guess = self.tangents
        diff, integ = self.diff, self.integrate
        k = self.k[:, None]
        rest = np.zeros_like(guess)
        rest[0] = axis
        force = np.zeros_like(guess)
        force[:, 2] = self.mass * 9.81
        H = diff.T @ (k * diff)
        rhs = diff.T @ (k * rest) - integ.T @ force
        if dt:
            damping = self.damping / dt
            rhs += damping * diff.T @ (k * (self.bends + rest))
            H *= 1 + damping
            weight = self.mass[:, None] / dt**2
            H += integ.T @ (weight * integ)
            rhs += integ.T @ (weight * (self.nodes + dt*self.velocity - base))

        def energy(x):
            t = x.reshape(n, 3)
            h = H @ t
            return np.sum((0.5*h-rhs)*t), (h-rhs).ravel()

        jac = np.zeros((n, 3*n))
        jac[:, 2::3] = integ
        constraints = [
            dict(type="eq", fun=lambda x: (x.reshape(n, 3)**2).sum(1)-1,
                 jac=lambda x: 2*np.repeat(np.eye(n), 3, axis=1)*x),
            dict(type="ineq", fun=lambda x: base[2]+integ@x[2::3]-self.floor, jac=lambda x: jac),
        ]
        if contacts:
            # 局部接触平面只在实际接触时生成，约束接触点沿外法向退出表面。
            rows, offsets = [], []
            for index, fraction, normal, point in contacts:
                weights = integ[index].copy()
                weights[index] *= fraction
                rows.append(np.kron(weights, normal))
                offsets.append((base-point) @ normal - self.radii[index] - 0.0001)
            mat, bias = np.array(rows), np.array(offsets)
            constraints.append(dict(type="ineq", fun=lambda x: mat@x+bias, jac=lambda x: mat))
        result = minimize(energy, guess.ravel(), jac=True, method="SLSQP", constraints=constraints,
                          options={"ftol": 1e-10, "maxiter": 300})
        if not result.success:
            raise ValueError(f"线缆求解失败: {result.message}")
        self.tangents = result.x.reshape(n, 3)
        self.bends = diff @ self.tangents - rest
        nodes = base + integ @ self.tangents
        self.velocity = (nodes-self.nodes)/dt if dt else np.zeros_like(nodes)
        if np.any(nodes[:, 2] < self.floor - 1e-7):
            raise ValueError("线缆穿过桌面")
        np.testing.assert_allclose(np.linalg.norm(np.diff(np.vstack((base, nodes)), axis=0), axis=1),
                                   self.lengths, atol=1e-8)
        self.nodes = nodes
        self.tip_offset = nodes[-1] - base - axis*self.lengths.sum()

    def update(self, dt, contacts=()):
        if dt < 0:
            raise ValueError("dt 不能为负")
        cad = self.head.get_pose() * self.local
        basis = cad.to_transformation_matrix()[:3, :3].astype(float)
        base = cad.p + basis[:, 0] * self.root
        self._solve(base, -basis[:, 0], dt, contacts)
        self.base = base
        # 将每个原始网格单元的 -X 轴转到对应切向，起点与上一段终点重合。
        local = self.tangents @ basis
        cross = np.cross([-1., 0., 0.], local)
        rot = Rotation.from_quat(np.column_stack((cross, 1-local[:, 0])))
        starts = np.vstack((base, self.nodes[:-1]))
        origin = np.zeros_like(starts)
        origin[:, 0] = self.root - np.r_[0., self.lengths.cumsum()[:-1]]
        translations = starts - rot.apply(origin) @ basis.T
        quats = (Rotation.from_matrix(basis) * rot).as_quat()
        for entity, p, q in zip(self.segments, translations, quats):
            entity.set_pose(sapien.Pose(p, np.roll(q, 1)))
