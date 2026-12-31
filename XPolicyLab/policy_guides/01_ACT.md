# 01 · ACT：为什么预测曲线对得上，机器人还是会撞？

[五种策略总览](README.md) · [下一篇 DP](02_DP.md)

**原论文**　Zhao 等，[Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://www.roboticsproceedings.org/rss19/p016.html)，RSS 2023。[论文 PDF](https://arxiv.org/pdf/2304.13705) · [ALOHA 演示](https://tonyzhaozh.github.io/aloha/) · [作者代码](https://github.com/tonyzhaozh/act)

## 从一帧数据读懂 ACT

1. 视觉骨干提取多相机特征，Transformer 结合当前关节状态，一次输出未来一段动作。WS20 以 15 Hz 预测 15 步，相当于未来 1 秒。
2. 训练时条件变分自编码器（CVAE）利用专家动作编码示范差异。损失中 L1 衡量动作偏差，KL 约束潜变量分布。部署时没有未来专家动作，本实现使用零潜变量。
3. 设当前时刻为 t。新预测的第 1 项和上一轮预测的第 2 项都指向 t+1。本地闭环将指向同一时刻的预测等权平均，最多融合 15 份。平均能减少抖动，也可能拖慢突然的闭合动作。原论文讨论了加权融合，复现时应区分。

**读代码**　[训练与数据窗口](../policy/ACT/train_ws20.py) 的 `read_episode → Windows → evaluate`，再读 [ACTPolicy](../policy/ACT/detr/act_policy.py)、[离线对比](../policy/ACT/eval_ws20_offline.py) 和 [闭环执行](../policy/ACT/eval_ws20_closed_loop.py) 的 `observe → ensemble → check.verify`。

## 公司和工位

原论文在真实双臂上演示电池装入、打开小杯等精细操作。Hugging Face 在 [LeRobot 文档](https://huggingface.co/docs/lerobot/act) 中提供 ACT 工具链。前者证明实验装置可以学到协调动作，后者提供企业维护的实现。对电池装配，工厂还要测插入深度、极性、接触可靠性和异常恢复。公开演示没有给出本工位的连续节拍或返修率。

## WS20 实验 A：时间融合是否掩盖腕部误差？

本地 21 条示范、30 轮训练，最佳验证损失出现在第 29 轮。已有四条验证轨迹的离线结果如下。保持基线将当前姿态复制到预测时间点。

| 关节平均绝对误差 | ACT | 保持基线 |
|---|---:|---:|
| 每隔 5 帧取一个窗口，平均未来 15 步 | 1.023° | 3.150° |
| 逐帧只取下一步 | 1.104° | 0.378° |

保持基线在静止段特别占优。两个指标的时间范围和采样窗口不同，无法由它们推出抓取成功率。seed 19 的一次闭环在第 105 步出现右前臂与 D435 干涉，需对比实际闭环腕角及净空后再定位原因。

从仓库根目录运行，需已有对应权重。第一条复算离线结果，后两条分别测默认融合和仅取首步。

```bash
conda activate RoboTwin
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
ACT=XPolicyLab/policy/ACT
CKPT=$ACT/checkpoints/ws20_grasp_21_ep30
python "$ACT/eval_ws20_offline.py" "$CKPT"
python "$ACT/eval_ws20_closed_loop.py" "$CKPT" --seed 19 --steps 300 --view right
python "$ACT/eval_ws20_closed_loop.py" "$CKPT" --seed 19 --steps 300 --view right --first-only
```

**如何判断**　融合后若腕角更平滑但闭合提前，需分开比较腕角和夹爪时序。两组都在相同姿态碰撞时，核对专家净空、相机安装与轨迹分布。没有接近工件也要记失败，不能只比较碰撞次数。参见[冻结现场操作](../../RoboTwin/docs/WS20_SAPIEN操作指南.md)。
