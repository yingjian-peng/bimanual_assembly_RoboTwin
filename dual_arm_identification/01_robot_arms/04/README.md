# 04 · 右臂 UR3e 裸臂动力学辨识

本目录仅处理右臂 UR3e，不包含末端总成。数据保存在本目录的 `data/` 下。

| 子阶段 | 工作内容 |
|---|---|
| 04.1 | 裸臂动力学信号与力矩观测验证 |
| 04.2 | 裸臂重力参数辨识 |
| 04.3 | 关节摩擦参数辨识 |
| 04.4 | 动态激励轨迹设计 |
| 04.5 | 动态惯性参数辨识 |
| 04.6 | 参数联合优化与独立验证 |
| 04.7 | 更新裸臂仿真模型 |

## 脚本

- [01_record_signals.py](01_record_signals.py) 只读采集 5 秒，传入姿态编号（例如 `01`），保存到 `data/05_static/`。
- [02_plan_gravity.py](02_plan_gravity.py) 离线计算重力补偿力矩，写入 `data/05_gravity_plan.csv`。
- [03_plan_trajectory.py](03_plan_trajectory.py) 离线预演本臂轨迹，另一臂静止参与碰撞检查，结果保存到 `data/05_03_simulation/`。
