"""
文件名称: 05_sync_mujoco.py
功能说明: 只读同步两台裸臂的实际关节角，关闭 MuJoCo 窗口后断开连接。
"""
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from datetime import datetime


"""================================================================================
* 1.final_env 只读取控制器时间戳和实际关节角
==================================================================================="""
def receive():
    from rtde_receive import RTDEReceiveInterface

    left = right = None
    try:
        fields = ["timestamp", "actual_q"]
        left = RTDEReceiveInterface("192.168.100.7", 50.0, fields)
        right = RTDEReceiveInterface("192.168.100.9", 50.0, fields)
        stop = threading.Event()
        def wait_for_close():
            sys.stdin.readline()
            stop.set()

        threading.Thread(target=wait_for_close, daemon=True).start()
        while not stop.is_set() and left.isConnected() and right.isConnected():
            packet = [time.monotonic(), left.getTimestamp(), right.getTimestamp(),
                      left.getActualQ() + right.getActualQ()]
            print(json.dumps(packet), flush=True)
            time.sleep(0.02)
    finally:
        if right is not None:
            right.disconnect()
        if left is not None:
            left.disconnect()


"""================================================================================
* 2.mujoco_env 显示最新一帧。任一臂数据停更时冻结双臂并提示
==================================================================================="""
def show(record):
    import mujoco as mj
    import numpy as np
    from mujoco import viewer

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "dual_arm_model/mujoco_preview"))
    from preview import build

    model, data = build("dual", bare=True, zero=True)
    joints = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    names = [arm + "_robot" + j + "_joint" for arm in ("ur3", "ur3e") for j in joints]
    indices = [model.joint(name).qposadr[0] for name in names]
    latest = None
    log = None

    def read_frames():
        nonlocal latest
        previous = [0, 0]
        for line in reader.stdout:
            sent, left, right, q = json.loads(line)
            if left > previous[0] and right > previous[1] and len(q) == 12 and np.isfinite(q).all():
                latest = sent, left, right, q
                previous = [left, right]

    python = Path(sys.executable).parent.parent / "final_env/python.exe"
    reader = subprocess.Popen([python, "-B", __file__, "--receive"], stdout=subprocess.PIPE,
                              stdin=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        threading.Thread(target=read_frames, daemon=True).start()
        deadline = time.monotonic() + 12
        while latest is None:
            if reader.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("未收到双臂数据，请检查只读连接")
            time.sleep(0.05)

        data.qpos[indices] = latest[3]
        mj.mj_forward(model, data)
        with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
            with window.lock():
                window.cam.lookat[:] = [0, -0.09, 0.96]
                window.cam.azimuth = 76
                window.cam.elevation = -15
                window.cam.distance = 1.83
            frozen = latest[3]
            if record:
                path = Path(__file__).resolve().parent / "data/05_03_live"
                path.mkdir(parents=True, exist_ok=True)
                filename = path / f"sync_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
                log = filename.open("x", newline="", encoding="utf-8")
                writer = csv.writer(log)
                writer.writerow(["read_s", "sync_s", "ur3_s", "ur3e_s", "live"] +
                                [name + "_rad" for name in names])
                print("同步记录", filename)
            while window.is_running():
                sent, left, right, q = latest
                age = time.monotonic() - sent
                live = age < 0.25 and reader.poll() is None
                if live:
                    frozen = q
                with window.lock():
                    data.qpos[indices] = frozen
                    data.qvel[:] = 0
                    mj.mj_forward(model, data)
                status = "LIVE  |  READ ONLY" if live else "STALE  |  FROZEN"
                window.set_texts((None, None, status, f"UR3 + UR3e   |   {age*1000:.0f} ms"))
                window.sync()
                if record:
                    writer.writerow([sent, time.monotonic(), left, right, int(live), *frozen])
                    log.flush()
                time.sleep(0.02)
    finally:
        reader.stdin.close()
        try:
            reader.wait(timeout=3)
        except subprocess.TimeoutExpired:
            reader.terminate()
            reader.wait()
        if log is not None:
            log.close()
            summarize(filename)


def summarize(filename):
    import numpy as np

    rows = np.loadtxt(filename, delimiter=",", skiprows=1, ndmin=2)
    if len(rows) < 2:
        return
    live = rows[:, 4] == 1
    fresh = live & np.r_[True, np.diff(rows[:, 0]) > 0]
    t = rows[fresh, 1]
    print("有效新帧", len(t), "冻结帧", np.sum(~live))
    if len(t) < 2:
        return
    print("整段有效更新率 Hz", round((len(t) - 1) / (rows[-1, 1] - rows[0, 1]), 2))
    print("新帧最大间隔 ms", round(np.diff(t).max() * 1000, 1))
    delay = (t - rows[fresh, 0]) * 1000
    print("本机读取至同步返回 ms，中位数和 P95", np.percentile(delay, [50, 95]).round(1))
    for arm, start in [("UR3", 5), ("UR3e", 11)]:
        span = np.ptp(rows[fresh, start:start+6], axis=0)
        print(arm, "各关节角度跨度 °", np.degrees(span).round(2))


if __name__ == "__main__":
    if "--receive" in sys.argv:
        receive()
    else:
        show("--record" in sys.argv)
