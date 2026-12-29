"""
文件名称: 02_check_signals.py
功能说明: 离线检查左臂 UR3 静态记录，按每次采集分别输出统计表和电流曲线。
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
PERIOD = 1 / 125
FIELDS = ("q_rad", "qd_rad_s", "current_A", "temperature_C",
          "target_current_A", "target_moment_Nm")


def read_record(path):
    """按列名取数，左臂空置的原始腕力列不参与检查。"""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        names = ["controller_s", "host_s"] + [
            f"{field}_J{i}" for field in FIELDS for i in range(1, 7)]
        missing = set(names) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} 缺少字段 {sorted(missing)}")
        rows = [[float(row[key] or "nan") for key in names] for row in reader]
    if len(rows) < 2:
        raise ValueError(f"{path.name} 有效记录不足两帧")
    data = np.asarray(rows)
    if not np.isfinite(data).all():
        i, j = np.argwhere(~np.isfinite(data))[0]
        raise ValueError(f"{path.name} 第 {i+2} 行 {names[j]} 缺失或非有限")
    return data[:, 0], data[:, 1], np.split(data[:, 2:], len(FIELDS), axis=1)


def timing(t):
    dt = np.diff(t)
    ok = np.all(dt > 0)
    lost = int(np.maximum(np.rint(dt / PERIOD) - 1, 0).sum()) if ok else None
    return dict(frames=len(t), duration_s=t[-1]-t[0],
                mean_hz=1/dt.mean() if ok else None,
                max_gap_ms=dt.max()*1000, repeated=int(sum(dt == 0)),
                backwards=int(sum(dt < 0)), estimated_missing=lost,
                missing_pct=100*lost/(len(t)+lost) if ok else None)


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(path):
    t, host, (q, qd, current, temp, target, moment) = read_record(path)
    out = DATA / "02_quality" / path.stem
    out.mkdir(parents=True, exist_ok=True)
    info = timing(t)
    dh = np.diff(host)
    info.update(host_nonincreasing=int(sum(dh <= 0)), host_max_gap_ms=dh.max()*1000,
                max_q_span_rad=np.ptp(q, axis=0).max(), max_abs_qd_rad_s=np.abs(qd).max())
    # 沿用采集脚本的停稳阈值。整段不合格时不自动截取片段。
    ok = (info["mean_hz"] is not None and info["duration_s"] >= 4.9
          and info["max_gap_ms"] <= 100 and dh.min() > 0
          and info["max_q_span_rad"] <= 0.001 and info["max_abs_qd_rad_s"] <= 0.005)
    info["static_ok"] = bool(ok)
    write_table(out / "sampling.csv", [info])
    print(path.name, info)
    if not ok:
        raise ValueError("整段未通过时间或静止检查，详见 sampling.csv")

    stats = []
    n = len(t) // 2
    for j in range(6):
        row = dict(joint=f"J{j+1}", q_span_rad=np.ptp(q[:, j]),
                   peak_abs_qd_rad_s=np.abs(qd[:, j]).max())
        for label, values in (("actual_A", current), ("target_A", target),
                              ("target_Nm", moment), ("temp_C", temp)):
            x = values[:, j]
            for key, value in zip(("mean", "std", "min", "max", "ptp", "drift"),
                                  (x.mean(), x.std(), x.min(), x.max(), np.ptp(x),
                                   x[-n:].mean() - x[:n].mean())):
                row[f"{label}_{key}"] = value
        err = current[:, j] - target[:, j]
        row.update(bias_A=err.mean(), rmse_A=np.sqrt(np.mean(err**2)))
        stats.append(row)
        print(row["joint"], "实际电流标准差、跟踪偏差、RMSE (A)",
              np.round([row["actual_A_std"], row["bias_A"], row["rmse_A"]], 6))
    write_table(out / "joints.csv", stats)

    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True, constrained_layout=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(t-t[0], current[:, j], color="#146391", lw=0.9, label="Actual")
        ax.plot(t-t[0], target[:, j], color="#c14912", lw=1.3, label="Target")
        ax.set_title(f"J{j+1}", loc="left")
        ax.set_ylabel("Current (A)")
        ax.grid(alpha=0.2)
        ax.ticklabel_format(axis="y", useOffset=False)
    axes[0, 0].legend(ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("Controller time (s)")
    fig.suptitle(f"UR3   |   {path.stem}")
    fig.savefig(out / "currents.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", nargs="?", default="00", help="姿态编号，默认 00")
    args = parser.parse_args()
    if not args.pose.isdigit():
        parser.error("姿态编号必须是数字")
    paths = sorted((DATA / "05_static").glob(f"ur3_{args.pose}_*.csv"))
    if not paths:
        parser.error("未找到该姿态的左臂记录")
    for path in paths:
        analyze(path)
