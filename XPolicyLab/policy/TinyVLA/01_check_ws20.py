"""检查 WS20 六阶段数据、跨阶段掩码和状态机，不启动模型训练。"""
import json
from pathlib import Path
import numpy as np
import torch
from ws20_stages import ROOT, CAMERAS, DATA, INSTRUCTIONS, StageMachine, load_ws20


def check_machine():
    config = json.loads((ROOT/"RoboTwin/assets/custom/b0/ws20.json").read_text())["grasp_preview"]
    machine = StageMachine(config)
    def tick(z, *, closed=False, raised=0, home=20, valid=True):
        return machine.update(home_deg=home, offset=np.zeros(2), height=np.full(2, z),
                              tilt=np.zeros(2), opening=np.full(2, 24 if closed else 48),
                              forces=np.array([2, 2, 2, 2 if valid else 0]) if closed else np.zeros(4),
                              raised=np.full(2, raised))
    for _ in range(30):
        assert tick(200, home=0) == INSTRUCTIONS[0]
    assert tick(200, home=0) == INSTRUCTIONS[1]
    assert machine.stage == 1
    for _ in range(3):
        tick(90)
    assert machine.stage == 2
    for _ in range(3):
        tick(30)
    assert machine.stage == 3
    for _ in range(10):
        assert tick(30, closed=True, valid=False) == INSTRUCTIONS[3]
    for _ in range(3):
        tick(30, closed=True)
    assert machine.stage == 4
    for _ in range(3):
        tick(90, closed=True, raised=60)
    assert machine.stage == 5
    for _ in range(3):
        result = tick(200, closed=True, raised=150, home=0)
    assert result is None


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, val, stats, _ = load_ws20([DATA], None, CAMERAS, 2, 2, 16,
                                      llava_pythia_process=None, policy_class="droid_diffusion")
    rows = []
    for split, dataset in (("train", train), ("val", val)):
        print(split, len(dataset), "帧", [ep[0] for ep in dataset.episodes])
        base = 0
        for seed, path, q, a, bounds in dataset.episodes:
            for stage, (start, end) in enumerate(zip(bounds, bounds[1:])):
                rows.append(dict(split=split, seed=seed, source=str(path.relative_to(ROOT)),
                                 stage=stage, start=start, stop=end, instruction=INSTRUCTIONS[stage]))
                for t in (start, end-1):
                    sample = dataset[base+t]
                    assert sample["raw_lang"] == INSTRUCTIONS[stage]
                    assert sample["image"].shape == (3, 3, 180, 320)
                    assert sample["is_pad"].sum() == max(0, 16 - (end-t))
                    decoded = (sample["action"].numpy()+1)/2*(stats["action_max"]-stats["action_min"])+stats["action_min"]
                    np.testing.assert_allclose(decoded, a[np.minimum(t+np.arange(16), end-1)], atol=1e-6)
            base += len(q)
    check_machine()
    out = Path(__file__).with_name("data") / "ws20_stages.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"共 {len(rows)} 段，边界和状态机测试通过。索引文件 {out}")
