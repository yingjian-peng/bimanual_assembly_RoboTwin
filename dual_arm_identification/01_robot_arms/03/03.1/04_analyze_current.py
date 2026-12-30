"""03.1.4 左臂静态电流与力矩参考值的离线比较。"""
import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/04_current"
JOINTS = ["J1", "J2", "J3", "J4", "J5", "J6"]


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calculate():
    # 沿用 03.2 的裸臂模型，输入来自本次记录，避免按编号套用旧姿态。
    plan = runpy.run_path(str(ROOT.parent / "03.2/02_plan_gravity.py"))
    mj = plan["mj"]
    model, data = plan["build"]("dual", zero=True, bare=True)
    names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    ids = [model.joint(f"ur3_robot{x}_joint").id for x in names]
    limits = model.jnt_range[ids]
    recorder = runpy.run_path(str(ROOT / "03_record_repeats.py"))
    rows = []
    for pose in recorder["POSES"]:
        files = sorted((ROOT / "data/05_static").glob(f"ur3_{pose}_r*.csv"))
        if not files:
            continue
        if [p.stem.split("_")[2] for p in files] != ["r01", "r02", "r03"]:
            raise ValueError(f"姿态 {pose} 需要三组唯一记录")
        reference = None
        for path in files:
            a = np.genfromtxt(path, delimiter=",", skip_header=1)
            q = recorder["check"](a, reference)
            if reference is None:
                reference = q
            if np.any(model.jnt_limited[ids] & ((q < limits[:, 0]) | (q > limits[:, 1]))):
                raise ValueError(f"{path.name} 超出模型限位")
            mj.mj_resetData(model, data)
            data.qpos[model.jnt_qposadr[ids]] = q
            mj.mj_forward(model, data)
            gravity = data.qfrc_bias[model.jnt_dofadr[ids]]
            # 03_record_repeats.save_csv 的固定列顺序，最后六列腕力为空。
            for j, joint in enumerate(JOINTS):
                actual = a[:, 14+j].mean()
                target = a[:, 44+j].mean()
                moment = a[:, 50+j].mean()
                rows.append(dict(pose=pose, file=path.name, joint=joint, q_rad=q[j],
                                 actual_A=actual, target_A=target, bias_A=actual-target,
                                 temp_C=a[:, 20+j].mean(), target_Nm=moment,
                                 gravity_Nm=gravity[j], difference_Nm=moment-gravity[j]))
    poses = sorted({r["pose"] for r in rows})
    if len(poses) < 3:
        raise ValueError("至少需要三个完整姿态")
    save("records.csv", rows)

    summary, errors = [], []
    for joint in JOINTS:
        groups = [[r for r in rows if r["pose"] == p and r["joint"] == joint] for p in poses]
        for label, current, torque in [("controller", "target_A", "target_Nm"),
                                       ("model", "actual_A", "gravity_Nm")]:
            samples = np.array([[r[current] for r in group] for group in groups])
            x = samples.mean(axis=1)
            y = np.array([np.mean([r[torque] for r in group]) for group in groups])
            result = dict(joint=joint, source=label, min_A=min(x), max_A=max(x),
                          repeat_span_A=np.ptp(samples, axis=1).max(), span_Nm=np.ptp(y),
                          K_Nm_per_A="", b_Nm="", loo_rmse_Nm="", worst_pose="")
            summary.append(result)
            # 每个姿态等权。只对有力矩变化、各训练集电流可区分的轴做探索拟合。
            if np.ptp(y) < 1e-8 or any(np.ptp(np.delete(x, i)) < 1e-8 for i in range(len(x))):
                continue
            k, b = np.polyfit(x, y, 1)
            residuals = []
            for i, pose in enumerate(poses):
                train = np.arange(len(x)) != i
                ki, bi = np.polyfit(x[train], y[train], 1)
                predicted = ki*x[i] + bi
                residuals.append(predicted-y[i])
                errors.append(dict(joint=joint, source=label, held_pose=pose,
                                   predicted_Nm=predicted, reference_Nm=y[i],
                                   error_Nm=residuals[-1]))
            result.update(K_Nm_per_A=k, b_Nm=b, loo_rmse_Nm=np.sqrt(np.mean(np.square(residuals))),
                          worst_pose=poses[np.argmax(np.abs(residuals))])
    save("fits.csv", summary)
    if errors:
        save("holdout.csv", errors)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(name):
        with (OUT / name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    rows, fits, errors = read("records.csv"), read("fits.csv"), read("holdout.csv")
    poses = sorted({r["pose"] for r in rows})
    colors = plt.cm.tab10(np.arange(len(poses)))
    fig, axes = plt.subplots(6, 6, figsize=(18, 15), constrained_layout=True)
    for j, joint in enumerate(JOINTS):
        groups = [[r for r in rows if r["joint"] == joint and r["pose"] == p] for p in poses]
        for col, (field, ref, label) in enumerate([("target_A", "target_Nm", "controller"),
                                                   ("actual_A", "gravity_Nm", "model")]):
            ax, err = axes[j, 2*col:2*col+2]
            fit = next(r for r in fits if r["joint"] == joint and r["source"] == label)
            for i, group in enumerate(groups):
                ax.scatter([float(r[field]) for r in group], [float(r[ref]) for r in group],
                           color=colors[i], s=26, label=poses[i])
            if fit["K_Nm_per_A"]:
                x = np.array([float(fit["min_A"]), float(fit["max_A"])])
                ax.plot(x, float(fit["K_Nm_per_A"])*x+float(fit["b_Nm"]), color="#425060", lw=1)
                e = [float(r["error_Nm"]) for r in errors if r["joint"] == joint and r["source"] == label]
                err.bar(poses, e, color=colors)
                err.axhline(0, color="black", lw=.7)
            else:
                ax.set_ylim(-.01, .01)
                err.text(.5, .5, "No excitation", ha="center", transform=err.transAxes)
                err.set_axis_off()
        for col, key in enumerate(["bias_A", "difference_Nm"], 4):
            axes[j, col].bar(poses, [np.mean([float(r[key]) for r in g]) for g in groups], color=colors)
            axes[j, col].axhline(0, color="black", lw=.7)
        axes[j, 0].set_ylabel(joint + "  /  Nm")
        for ax in axes[j]:
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
    for ax, title in zip(axes[0], ["Target Nm vs target A", "Held-out error (Nm)",
                                  "Gravity Nm vs actual A", "Held-out error (Nm)",
                                  "Actual - target (A)", "Target - gravity (Nm)"]):
        ax.set_title(title, fontsize=11)
    axes[0, 0].legend(title="Pose", fontsize=8)
    fig.savefig(OUT / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="仅根据已有统计表绘图")
    OUT.mkdir(parents=True, exist_ok=True)
    if parser.parse_args().plot:
        plot()
    else:
        calculate()
    print(OUT)
