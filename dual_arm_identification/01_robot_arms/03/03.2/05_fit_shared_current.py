"""03.2.3 静态电流域共享重力组合拟合。只读 03.2.1、03.2.2 的离线结果。"""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "05_shared_current"
POSES = [f"{i:02}" for i in range(1, 9)]
JOINTS = [f"J{i}" for i in range(1, 6)]
TERMS = [f"h{axis}{i}" for i in range(1, 6) for axis in "xy"]
# 约束强度的单位为 A，内层按整姿态留出选择。
PENALTIES = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


def read(path):
    with (DATA / path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    lookup = {(r["pose"], r["joint"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError(f"{path} 存在重复的姿态和关节")
    return lookup


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def inputs():
    reg = read("04_gravity_rank/regressor.csv")
    obs = read("03_gravity_current/predictions.csv")
    keys = [(p, j) for p in POSES for j in JOINTS]
    x = np.array([[reg[key][t] for t in TERMS] for key in keys], float).reshape(8, 5, 10)
    g, y, baseline = [np.array([obs[k][field] for k in keys], float).reshape(8, 5)
                      for field in ("gravity_Nm", "actual_A", "predicted_A")]
    if not all(np.isfinite(v).all() for v in (x, g, y, baseline)):
        raise ValueError("输入中存在非有限值")
    return x, g, y, baseline


def fit(x, gravity, current, penalty):
    # 仅用训练姿态的模型力矩还原名义组合，固定 B_hx2 为 -1。
    nominal, _, rank, _ = np.linalg.lstsq(x.reshape(-1, 10), gravity.ravel(), rcond=1e-10)
    if rank != 10 or not np.allclose(x @ nominal, gravity, atol=1e-8, rtol=0) or nominal[2] >= -1e-8:
        raise ValueError("请核对重力矩阵、名义模型和 B_hx2 的尺度")
    nominal /= -nominal[2]
    # 同一连杆的两个方向使用相同尺度，避免名义值接近零的分量被锁死。
    scales = np.repeat(np.linalg.norm(nominal.reshape(5, 2), axis=1), 2)
    yc = current - current.mean(axis=0)

    def coefficients(z):
        beta = nominal + scales * np.insert(z, 2, 0.)
        u = x @ beta
        uc = u - u.mean(axis=0)
        # 对给定共享组合，逐轴解析求解非负增益及自由偏置。
        gain = np.maximum(0., (uc*yc).sum(axis=0) / np.maximum((uc**2).sum(axis=0), 1e-15))
        bias = current.mean(axis=0) - gain*u.mean(axis=0)
        return beta, gain, bias

    def residual(z):
        beta, gain, bias = coefficients(z)
        error = (x @ beta)*gain + bias - current
        return np.r_[error.ravel()/np.sqrt(error.size), penalty*z/np.sqrt(z.size)]

    solution = least_squares(residual, np.zeros(9), ftol=1e-10, max_nfev=500)
    if not solution.success:
        raise RuntimeError(solution.message)
    return nominal, *coefficients(solution.x)


def predict(model, x):
    _, beta, gain, bias = model
    return (x @ beta)*gain + bias


def rmse(values):
    return np.sqrt(np.mean(np.square(values)))


def main():
    x, g, y, baseline = inputs()
    models, tuning, predictions, summary = [], [], [], []
    cache = {}
    indices = np.arange(len(POSES))
    held = np.empty_like(y)

    def train(ids, strength):
        key = tuple(ids), strength
        if key not in cache:
            cache[key] = fit(x[ids], g[ids], y[ids], strength)
        return cache[key]

    for fold, label in enumerate(POSES + ["all"]):
        ids = indices[indices != fold]
        scores = []
        for strength in PENALTIES:
            errors = [predict(train(ids[ids != k], strength), x[k]) - y[k] for k in ids]
            scores.append(rmse(errors))
            tuning.append(dict(held_out=label, penalty_A=strength, inner_rmse_A=scores[-1],
                               train_rmse_A=rmse(predict(train(ids, strength), x[ids])-y[ids])))
        best = PENALTIES[np.argmin(scores)]
        model = train(ids, best)
        nominal, beta, gain, bias = model
        params = dict(held_out=label, penalty_A=best, train_rmse_A=rmse(predict(model, x[ids])-y[ids]))
        params.update(zip(["B_"+t for t in TERMS], beta))
        params.update(zip(["gain_"+j for j in JOINTS], gain))
        params.update(zip(["bias_A_"+j for j in JOINTS], bias))
        models.append(params)
        if label == "all":
            continue
        held[fold] = predict(model, x[fold])
        # 检查旧基线与当前输入确实使用相同训练集。
        for j, joint in enumerate(JOINTS):
            a, b = np.polyfit(g[ids, j], y[ids, j], 1)
            np.testing.assert_allclose(a*g[fold, j]+b, baseline[fold, j], atol=1e-9, rtol=0)
            predictions.append(dict(pose=label, joint=joint, actual_A=y[fold, j],
                                    baseline_A=baseline[fold, j], shared_A=held[fold, j],
                                    baseline_error_A=baseline[fold, j]-y[fold, j],
                                    shared_error_A=held[fold, j]-y[fold, j]))

    for j, joint in enumerate(JOINTS + ["pooled"]):
        old, new = baseline-y, held-y
        if joint != "pooled":
            old, new = old[:, j], new[:, j]
        worst = np.argmax(np.abs(new)) if new.ndim == 1 else np.argmax(np.mean(new**2, axis=1))
        summary.append(dict(joint=joint, baseline_rmse_A=rmse(old), shared_rmse_A=rmse(new),
                            reduction_pct=100*(1-rmse(new)/rmse(old)), worst_pose=POSES[worst],
                            worst_rmse_A=rmse(new[worst]), pose08_rmse_A=rmse(new[7])))
        print(joint, "RMSE (A)", round(rmse(old), 5), "->", round(rmse(new), 5))

    stability = []
    for key in models[-1]:
        if not key.startswith(("B_", "gain_", "bias_A_")):
            continue
        values = np.array([r[key] for r in models[:-1]])
        delta = np.abs(values-models[-1][key])
        stability.append(dict(parameter=key, nominal=nominal[TERMS.index(key[2:])] if key.startswith("B_") else "",
                              full=models[-1][key], fold_min=values.min(), fold_max=values.max(),
                              fold_std=values.std(), largest_shift_pose=POSES[delta.argmax()] if delta.max() else "",
                              omit08=values[7]))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [("summary", summary), ("predictions", predictions), ("coefficients", models),
                       ("stability", stability), ("tuning", tuning)]:
        save(name+".csv", rows)


if __name__ == "__main__":
    main()
