"""03.2.2 离线检查裸臂重力回归矩阵及逐轴电流模型的可辨识性。"""
import csv
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/04_gravity_rank"
POSES = [f"{i:02}" for i in range(1, 9)]
PARAMS = [f"{p}{i}" for i in range(1, 7) for p in ("m", "hx", "hy", "hz")]
XY = [i for i in range(24) if i % 4 in (1, 2)]
TOL = 1e-9


def save(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def measured():
    with (ROOT.parent / "03.1/data/04_current/records.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    result = []
    for pose in POSES:
        files = sorted({r["file"] for r in rows if r["pose"] == pose})
        if len(files) != 3:
            raise ValueError(f"{pose} 需要三次记录")
        for file in files:
            group = sorted([r for r in rows if r["file"] == file], key=lambda r: r["joint"])
            if [r["joint"] for r in group] != [f"J{i}" for i in range(1, 7)]:
                raise ValueError(file)
            result.append([[float(r["q_rad"]), float(r["gravity_Nm"])] for r in group])
    return np.asarray(result).transpose(2, 0, 1)


def spectrum(matrix):
    s = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(s > TOL * max(1., s[0])))
    return rank, s[0] / s[rank-1] if rank else None, s


def main():
    plan = runpy.run_path(str(ROOT / "02_plan_gravity.py"))
    mj = plan["mj"]
    m, d = plan["build"]("dual", zero=True, bare=True)
    ids = [m.joint("ur3_robot" + name + "_joint").id for name in
           ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")]
    links, dofs = m.jnt_bodyid[ids], m.jnt_dofadr[ids]
    np.testing.assert_allclose(m.jnt_axis[ids], np.tile([0., 0., 1.], (6, 1)))
    np.testing.assert_allclose(m.jnt_pos[ids], 0)
    mass = m.body_mass[links, None]
    theta = np.hstack((mass, mass*m.body_ipos[links])).ravel()
    jp, jr = np.empty((2, 3, m.nv))
    up = -m.opt.gravity

    def regressor(q):
        d.qpos[m.jnt_qposadr[ids]] = q
        mj.mj_forward(m, d)
        blocks = []
        for link in links:
            mj.mj_jacBody(m, d, jp, jr, link)
            rotation = d.xmat[link].reshape(3, 3)
            # 单位质量在连杆原点的贡献，及三个局部单位一阶矩的贡献。
            blocks.append(np.column_stack((jp[:, dofs].T @ up,
                          jr[:, dofs].T @ np.cross(rotation.T, up).T)))
        y = np.hstack(blocks)
        np.testing.assert_allclose(y @ theta, d.qfrc_bias[dofs], atol=1e-10, rtol=0)
        return y

    q, expected = measured()
    raw = np.array([regressor(a) for a in q])
    np.testing.assert_allclose(raw @ theta, expected, atol=1e-9, rtol=0)
    samples = raw.reshape(8, 3, 6, 24).mean(axis=1)
    # 随机角只用于检验结构秩，不做路径或碰撞规划。
    limits = m.jnt_range[ids].copy()
    limits[~m.jnt_limited[ids].astype(bool)] = [-np.pi, np.pi]
    random_q = np.random.default_rng(3202).uniform(*limits.T, (256, 6))
    reference = np.array([regressor(a) for a in random_q])
    full = reference.reshape(-1, 24)
    # 将每个质量及轴向一阶矩列表示为横向一阶矩列的线性组合。
    transform = np.linalg.lstsq(full[:, XY], full, rcond=TOL)[0]
    np.testing.assert_allclose(samples[:, :, XY] @ transform, samples, atol=1e-10)
    np.testing.assert_allclose(full[:, XY] @ transform, full, atol=1e-10)
    OUT.mkdir(parents=True, exist_ok=True)
    save("combinations.csv", ["combination", *PARAMS],
         [[f"B_{PARAMS[k]}", *np.where(abs(r) < 1e-12, 0., r)] for k, r in zip(XY, transform)])
    save("regressor.csv", ["pose", "joint", *PARAMS],
         [[pose, f"J{j+1}", *r] for pose, a in zip(POSES, samples) for j, r in enumerate(a)])

    results, spectra = [], []
    groups = [("reference", reference), ("all", samples)]
    groups += [(f"omit_{p}", np.delete(samples, i, axis=0)) for i, p in enumerate(POSES)]
    for label, a in groups:
        # 假定末端质心在 J6 轴线上时，仅保留前五个连杆的横向组合。
        base = a[:, :, XY]
        centered = base - base.mean(axis=0)
        matrices = {"raw24": a.reshape(-1, 24), "base12": base.reshape(-1, 12),
                    "centered12": centered.reshape(-1, 12),
                    "centered10": centered[:, :5, :10].reshape(-1, 10)}
        # I_j = k_j Y_j beta + b_j。按轴去均值消除偏置。
        # 在名义 beta 处对 10 个组合和 5 个相对增益做局部线性化。
        # 假定增益非零，每轴除以自身增益不改变秩。
        y = centered[:, :5, :10]
        beta = (transform @ theta)[:10]
        gain_columns = (y @ beta)[:, :, None] * np.eye(5)
        jac = np.concatenate([y, gain_columns], axis=2).reshape(-1, 15)
        np.testing.assert_allclose(jac @ np.r_[beta, -np.ones(5)], 0., atol=1e-10)
        matrices["current_local15"] = jac
        for j in range(6):
            matrices[f"J{j+1}_centered12"] = centered[:, j, :]
            matrices[f"J{j+1}_centered10"] = centered[:, j, :10]
        for name, matrix in matrices.items():
            rank, cond, s = spectrum(matrix)
            results.append([label, name, *matrix.shape, rank, cond])
            spectra.extend([label, name, k+1, v] for k, v in enumerate(s))
    save("ranks.csv", ["dataset", "matrix", "rows", "cols", "rank", "nonzero_condition"], results)
    save("singular_values.csv", ["dataset", "matrix", "index", "value"], spectra)
    for name in dict.fromkeys(r[1] for r in results):
        rows = [r for r in results if r[1] == name]
        print(name, "ref/all", rows[0][4], rows[1][4], "cond", rows[1][5],
              "LOO rank", sorted({r[4] for r in rows[2:]}),
              "worst", max((r[5] or 0, r[0]) for r in rows[2:]))


if __name__ == "__main__":
    main()
