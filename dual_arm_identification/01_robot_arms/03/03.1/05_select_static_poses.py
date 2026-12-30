"""离线筛选 UR3 裸臂静态候选。只检查终点，不生成运动指令。"""
import csv
import runpy
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/05_pose_plan"
plan = runpy.run_path(str(ROOT.parent / "03.4/03_plan_trajectory.py"))
mj = plan["mj"]


def calibrated_scene(scene, files):
    """只校准本次静态分析场景，保留桌脚和桌面的世界高度。"""
    plan["split_stand"](scene, files)
    desk = scene.find(".//body[@name='base_desk_link']")
    geom = desk.find("geom")
    asset = scene.find("asset")
    mesh = asset.find(f"mesh[@name='{geom.get('mesh')}']")
    faces = np.frombuffer(files[mesh.get("file")], dtype="3f4,(3,3)f4,u2", offset=84).copy()
    vertices = faces["f1"]
    z = vertices[:, :, 2]
    posts = z.max(axis=1) > -0.13999
    # 原桌面 -145 mm，安装板下表面 -75 mm，立柱上端原来伸进安装座。
    shift = 0.1595 - (0.145 - 0.075)
    assert np.all(np.isclose(z[posts], -0.140) | np.isclose(z[posts], 0, atol=1e-7))
    pos = np.fromstring(desk.get("pos"), sep=" ")
    pos[2] += shift
    desk.set("pos", " ".join(map(str, pos)))
    z[:] = np.where(z > -0.001, -0.075, z - shift)
    masks = [~posts]
    for x, y in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        masks.append(posts & (vertices[:, :, 0]*x > 0).all(1) & (vertices[:, :, 1]*y > 0).all(1))
    assert np.all(np.sum(masks, axis=0) == 1)
    desk.remove(geom)
    asset.remove(mesh)
    for index, mask in enumerate(masks):
        name = f"static_desk_{index}"
        files[name + ".stl"] = struct.pack("<80sI", name.encode(), int(mask.sum())) + faces[mask].tobytes()
        ET.SubElement(asset, "mesh", name=name, file=name + ".stl")
        ET.SubElement(desk, "geom", dict(geom.attrib, mesh=name))


def measured():
    recorder = runpy.run_path(str(ROOT / "03_record_repeats.py"))
    poses = []
    for pose in ("01", "02", "03"):
        means = []
        for i in range(1, 4):
            path, = (ROOT / "data/05_static").glob(f"ur3_{pose}_r{i:02}_*.csv")
            rows = np.genfromtxt(path, delimiter=",", skip_header=1)
            means.append(recorder["check"](rows, means[0] if means else None))
        poses.append(np.mean(means, axis=0))
    return np.array(poses)


def select(base, candidates):
    # 依次补充 J1 低值、J2/J3 低值、J4 正负端和 J5 低值。
    torque = np.array([row[1][:5] for row in candidates])
    low, high = torque.min(axis=0), torque.max(axis=0)
    span = high - low
    normalized = (torque - low) / span
    seen = list((base[:, :5] - low) / span)
    scores = [1-normalized[:, 0], 1-normalized[:, 1:3].mean(axis=1),
              normalized[:, 3], 1-normalized[:, 3], 1-normalized[:, 4]]
    chosen = []
    for score in scores:
        # 目标得分距最优不超过 0.05 时，优先扩展各轴跨度并避免相似负载。
        idx = np.flatnonzero(score >= score.max() - 0.05)
        x = normalized[idx]
        extra = np.maximum(np.min(seen, axis=0)-x, 0) + np.maximum(x-np.max(seen, axis=0), 0)
        distance = np.linalg.norm(x[:, None, :] - seen, axis=2).min(axis=1)
        merit = extra.sum(axis=1) + distance + score[idx]
        merit[distance < 1e-6] = -np.inf
        if not np.isfinite(merit).any():
            raise ValueError("缺少互补候选")
        best = idx[merit.argmax()]
        chosen.append(candidates[best])
        seen.append(normalized[best])
    return chosen


def main():
    model, data = plan["build"]("dual", bare=True, decorate=calibrated_scene)
    if model.nq != 12 or not all(model.joint(i).name.startswith("ur3_robot") for i in range(6)):
        raise ValueError("请核对双臂模型关节顺序")
    urdf = ET.parse(plan["platform"] / "dual_pgi.urdf")
    effort = [float(urdf.find(f"joint[@name='{model.joint(i).name}']/limit").get("effort"))
              for i in range(6)]
    i, j = plan["geometry_pairs"](model, model.jnt_bodyid[:6])
    left = np.array([model.body(b).name.startswith("ur3_robot") for b in model.geom_bodyid])
    internal = left[i] & left[j]
    pairs = [(i[mask], j[mask]) for mask in (internal, ~internal)]
    low, high = model.jnt_range[:6].T
    limited = model.jnt_limited[:6].astype(bool)
    q0 = measured()

    def evaluate(q):
        data.qpos[:6] = q
        mj.mj_forward(model, data)
        return data.qfrc_bias[:6].copy()

    base = np.array([evaluate(q) for q in q0])
    # J6 采用示教器的单圈范围 [0, 2π)，原始多圈数据保持不变。
    j6 = q0[-1, 5] % (2 * np.pi)
    rng = np.random.default_rng(31415)
    grid = rng.integers([-125, -185, -130, -110, 40], [-14, -44, -19, 91, 166], (16000, 5))
    pool = []
    for angles in grid:
        q = np.r_[np.radians(angles), j6]
        if np.any(limited & ((q < low) | (q > high))):
            continue
        tau = evaluate(q)
        if np.any(abs(tau) > effort):
            continue
        try:
            # 初筛仅判断是否低于阈值，入选后再求精确最小间隙。
            gaps = [plan["clearance"](model, data, pair, (limit, "", ""))
                    for pair, limit in zip(pairs, (.010, .050))]
        except ValueError as exc:
            if "凸包接触" not in str(exc):
                raise
            continue
        if gaps[0][0] >= .010 and gaps[1][0] >= .050:
            pool.append((q, tau, gaps))
    print(len(pool), "/", len(grid))
    if not pool:
        raise ValueError("无合格候选")
    chosen = select(base, pool)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "poses.csv.tmp").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pose", "goal"] + [f"J{i}_{u}" for u in ("deg", "Nm") for i in range(1, 7)]
                        + ["self_mm", "self_a", "self_b", "external_mm", "external_a", "external_b"])
        for i, (q, tau, _) in enumerate(chosen):
            evaluate(q)
            gaps = []
            for a, b in pairs:
                # 包围球间距是实际间距的下界，先检查下界最小的几何对。
                lower = np.linalg.norm(data.geom_xpos[a]-data.geom_xpos[b], axis=1)
                order = np.argsort(lower - model.geom_rbound[a] - model.geom_rbound[b])
                gaps.append(plan["clearance"](model, data, (a[order], b[order]), (3., "", "")))
            goal = ["J1_low", "J2_J3_low", "J4_high", "J4_low", "J5_low"][i]
            writer.writerow([f"{i+4:02}", goal, *np.degrees(q), *tau,
                             *[v for gap, a, b in gaps for v in (1000*gap, a, b)]])
            print(goal, np.degrees(q).round(2), tau.round(3), np.round([g[0]*1000 for g in gaps], 2))
    (OUT / "poses.csv.tmp").replace(OUT / "poses.csv")
    combined = np.vstack([base, [row[1] for row in chosen]])
    with (OUT / "coverage.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["joint", "before_min_Nm", "before_max_Nm", "before_span_Nm",
                         "planned_min_Nm", "planned_max_Nm", "planned_span_Nm"])
        for i, (old, new) in enumerate(zip(base.T, combined.T), 1):
            writer.writerow([f"J{i}", min(old), max(old), np.ptp(old), min(new), max(new), np.ptp(new)])
    print("Right arm (deg)", np.degrees(data.qpos[6:]).round(3))
    print("Span (Nm)", np.ptp(base, axis=0).round(3), "->", np.ptp(combined, axis=0).round(3))


if __name__ == "__main__":
    main()
