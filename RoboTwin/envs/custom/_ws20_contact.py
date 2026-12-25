"""WS20 抓取的网格干涉、柔性线缆接触和胶垫闭合计算。"""
from itertools import combinations

import numpy as np
import sapien
import trimesh
from mplib import Pose
from mplib.collision_detection import fcl


def _scale(shape):
    return shape.half_size if isinstance(shape, sapien.render.RenderShapeBox) else shape.scale


def _mesh(entity):
    visual, = entity.find_component_by_type(sapien.render.RenderBodyComponent).render_shapes
    model = fcl.BVHModel()
    model.begin_model(sum(len(p.triangles) for p in visual.parts), sum(len(p.vertices) for p in visual.parts))
    for part in visual.parts:
        model.add_sub_model(part.vertices * _scale(visual), part.triangles.astype(np.int32))
    model.end_model()
    return fcl.CollisionObject(model), visual.local_pose


class MeshCheck:
    """对回放采样点执行原始视觉三角网格相交查询，跳过装配相邻件。"""

    def __init__(self, robot, parts, assignment, stages, fps):
        self.stages = stages
        self.dt = 1 / fps
        self.entities = {link.name: link.entity for link in robot.links
                         if link.entity.find_component_by_type(sapien.render.RenderBodyComponent)
                         and not link.name.endswith("_tool_Link")}
        self.entities.update(parts)
        self.pads = parts.pads
        self.entities.update(self.pads.entities)
        self.cable_map = {e.name: (c, i) for c in parts.cables.values() for i, e in enumerate(c.segments)}
        self.surfaces = {}
        self.soft = []
        self.contact_frames = 0
        self.table_frames = 0
        for cable in parts.cables.values():
            self.entities.update({e.name: e for e in cable.segments})
        for clip in parts.clips.values():
            self.entities.update({post.entity.name: post.entity for post in clip.posts})
        self.mesh = {k: _mesh(e) for k, e in self.entities.items()}
        self.grips = [(side + "_pgi_" + finger + "_Link", "ws20_" + name + "_connector")
                      for side, name in assignment.items() for finger in ("up", "down")]

        self.pad_grips = [(a+"_pad", b) for a,b in self.grips]

        def group(name):
            for arm, side in (("ur3_robot", "left"), ("ur3e_robot", "right")):
                if name.startswith(side + "_"):
                    return side, 7
                if name.startswith(arm):
                    links = ["base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link",
                             "wrist_1_link", "wrist_2_link", "wrist_3_link"]
                    return side, links.index(name[len(arm):])
            if "_cable_" in name:
                owner, i = name.rsplit("_cable_", 1)
                return owner, int(i)
            if name.endswith("_connector"):
                return name, 0
            return "fixed", 0

        self.seated = []
        self.pairs = []
        for a, b in combinations(self.entities, 2):
            ga, ia = group(a)
            gb, ib = group(b)
            if ga == gb and abs(ia - ib) <= 1:
                continue
            if "fixed" in (ga, gb) and (ga in ("left", "right") and ia == 0 or
                                       gb in ("left", "right") and ib == 0):
                continue
            if (a,b) in self.pad_grips or (b,a) in self.pad_grips:
                continue
            if (a,b) in self.grips or (b,a) in self.grips:
                continue
            # 本座支柱由 Clip 单独求解；底板与工件在装入时共面。
            if a.startswith("ws20_") and a.split("_")[1] == b.split("_")[1] and ia == ib == 0:
                self.seated.append((a, b))
                continue
            if a in self.cable_map and (gb in ("left", "right") or b.startswith("base_") or "_holder" in b):
                self.soft.append((a,b))
            elif b in self.cable_map and (ga in ("left", "right") or a.startswith("base_") or "_holder" in a):
                self.soft.append((b,a))
            else:
                self.pairs.append((a, b))

    def update(self):
        for name, (obj, local) in self.mesh.items():
            p = self.entities[name].get_pose() * local
            obj.set_pose(Pose(p.p, p.q))

    def hit(self, a, b):
        return fcl.collide(self.mesh[a][0], self.mesh[b][0]).is_collision()

    def _contact_plane(self, obstacle, cable, index):
        # 在命中的单元轴线上取样，查询夹具真实三角面上的最近点。
        entity = self.entities[obstacle]
        if obstacle not in self.surfaces:
            shape, = entity.find_component_by_type(sapien.render.RenderBodyComponent).render_shapes
            self.surfaces[obstacle] = trimesh.util.concatenate([
                trimesh.Trimesh(p.vertices * _scale(shape), p.triangles, process=False)
                for p in shape.parts])
        pose = (entity.get_pose()*self.mesh[obstacle][1]).to_transformation_matrix()
        R, origin = pose[:3,:3], pose[:3,3]
        start = cable.nodes[index-1] if index else cable.base
        samples = np.linspace(start, cable.nodes[index], 17)
        mesh = self.surfaces[obstacle]
        local = (samples-origin) @ R
        points, distances, faces = trimesh.proximity.closest_point(mesh, local)
        k = distances.argmin()
        normal = mesh.face_normals[faces[k]]
        delta = local[k]-points[k]
        if delta @ normal > 1e-8:
            normal = delta / distances[k]
        return index, k/16, R @ normal, origin + R @ points[k]

    def verify(self, stage, cfg, previous):
        self.update()
        planes = {}
        touched = set()
        table_contact = False
        free = {}
        for _ in range(8):
            hits = [(a,b) for a,b in self.soft if self.hit(a,b)]
            if not hits:
                break
            changed = set()
            for a,b in hits:
                cable, i = self.cable_map[a]
                touched.add((cable,i))
                free.setdefault(cable, cable.nodes)
                fixture = b.startswith("base_") or "_holder" in b
                table_contact |= b == "base_desk_link" and i > cable.sleeve_end
                if stage == 0 or (stage >= 4 and "_pgi_" not in b and not fixture):
                    raise ValueError(f"{self.stages[stage]} 线缆与 {b} 干涉")
                if not fixture and stage < 4 and sum(c.lengths[j] for c,j in touched if c is cable) > cfg["light_contact_m"]+1e-8:
                    raise ValueError(f"{self.stages[stage]} 接触范围过大 {hits}")
                planes.setdefault(cable, []).append(self._contact_plane(b,cable,i))
                changed.add(cable)
            for c in changed:
                c.nodes, c.velocity, c.tangents, c.bends = previous[c]
                try:
                    c.update(self.dt, planes[c])
                except ValueError as exc:
                    raise ValueError(f"{hits} 接触求解失败 {exc}") from exc
                if stage < 4 and np.max(np.linalg.norm(c.nodes-free[c], axis=1)) > cfg["light_deflection_m"]:
                    raise ValueError(f"{self.stages[stage]} 线缆受到过大推挤 {hits} {np.max(np.linalg.norm(c.nodes-free[c],axis=1))}")
            self.update()
        else:
            raise ValueError(f"线缆接触迭代后仍有穿透 {hits}")
        if stage == 5 and (any(np.any(c.nodes[c.sleeve_end+1:, 2] <= c.floor[c.sleeve_end+1:]+1e-6)
                               for c in previous) or table_contact):
            self.table_frames += 1
        if touched:
            self.contact_frames += 1
        for a, b in self.grips:
            if self.hit(a,b):
                raise ValueError(f"刚性指体与金属头相交: {a}")
        for a,b in self.pad_grips:
            if stage < 3 and self.hit(a,b):
                raise ValueError(f"闭合前胶垫与金属头相交: {a}")
            if stage in (1,2) and fcl.distance(self.mesh[a][0], self.mesh[b][0]).min_distance < cfg["approach_clearance_m"]:
                raise ValueError(f"接近时胶垫间隙不足: {a}")
        for a, b in self.pairs:
            if self.hit(a, b):
                raise ValueError(f"{self.stages[stage]} 干涉: {a} / {b}")
        if stage == 5:
            for a, b in self.seated:
                if self.hit(a, b):
                    raise ValueError(f"回程工件与支撑座干涉: {a} / {b}")
