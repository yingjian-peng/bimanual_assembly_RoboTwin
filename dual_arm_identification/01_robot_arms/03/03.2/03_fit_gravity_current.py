"""03.2 · 用模型重力补偿力矩预测左臂静态电流，逐姿态留出验证。"""
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "03.1/data/04_current/records.csv"
OUT = ROOT / "data/03_gravity_current"


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fit(x, y):
    # 每行是一个姿态，第一列为模型重力力矩，第二列为常数偏置。
    matrix = np.column_stack((x, np.ones(len(x))))
    coef, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=1e-10)
    if rank != 2:
        raise ValueError("重力激励不足，无法同时估计斜率与偏置")
    return coef


def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    poses = [f"{i:02}" for i in range(1, 9)]
    summary, predictions = [], []
    for j in range(1, 7):
        joint = f"J{j}"
        means = []
        for pose in poses:
            group = [r for r in records if r["pose"] == pose and r["joint"] == joint]
            if len(group) != 3 or len({r["file"] for r in group}) != 3:
                raise ValueError(f"{pose} {joint} 需要三组记录，请先更新 03.1 分析")
            values = np.array([[r["gravity_Nm"], r["actual_A"]] for r in group], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{pose} {joint} 数据异常")
            means.append(values.mean(axis=0))
        x, y = np.array(means).T
        row = dict(joint=joint, role="fit" if j <= 3 else "diagnostic",
                   min_Nm=x.min(), max_Nm=x.max(), rank=1, slope_A_per_Nm="", offset_A="",
                   loo_rmse_A="", mean_baseline_rmse_A="", max_abs_error_A="", worst_pose="")
        summary.append(row)
        if np.ptp(x) < 1e-8:
            row["role"] = "no_excitation"
            print(joint, "无有效重力变化，跳过")
            continue

        # 每折仅用其余七个姿态，基线也只计算训练集均值。
        errors, baseline = [], []
        for i, pose in enumerate(poses):
            train = np.arange(len(poses)) != i
            a, b = fit(x[train], y[train])
            predicted = a*x[i] + b
            reference = y[train].mean()
            errors.append(predicted - y[i])
            baseline.append(reference - y[i])
            predictions.append(dict(joint=joint, pose=pose, gravity_Nm=x[i], actual_A=y[i],
                                    predicted_A=predicted, error_A=errors[-1], baseline_A=reference,
                                    extrapolation=not (x[train].min() <= x[i] <= x[train].max())))

        a, b = fit(x, y)
        worst = np.argmax(np.abs(errors))
        row.update(rank=2, slope_A_per_Nm=a, offset_A=b, loo_rmse_A=np.sqrt(np.mean(np.square(errors))),
                   mean_baseline_rmse_A=np.sqrt(np.mean(np.square(baseline))),
                   max_abs_error_A=abs(errors[worst]), worst_pose=poses[worst])
        print(joint, row["role"], "留出 RMSE (A)", round(row["loo_rmse_A"], 5))

    OUT.mkdir(parents=True, exist_ok=True)
    save("summary.csv", summary)
    save("predictions.csv", predictions)


if __name__ == "__main__":
    main()
