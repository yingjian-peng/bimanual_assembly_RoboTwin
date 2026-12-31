# 04 · SmolVLA：本地算力能否跟上工位节拍？

[总览](README.md) · [上一篇 TinyVLA](03_TinyVLA.md) · [下一篇 π0.5](05_Pi05.md)

**原论文**　Shukor 等，[SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844)，2025 技术报告。[论文 PDF](https://arxiv.org/pdf/2506.01844) · [Hugging Face 技术说明](https://huggingface.co/blog/smolvla) · [基础权重](https://huggingface.co/lerobot/smolvla_base)

## 学习重点

约 4.5 亿参数的模型通过视觉语言骨干处理多视角图像和指令，将机器人状态与任务相关特征用于生成动作。动作专家使用流匹配（flow matching）：训练时学习从噪声向示范动作变化的速度场，推理时沿这个方向逐步生成连续动作块。

论文还讨论异步推理。机器人执行当前动作队列时，另一个过程可提前请求后续动作。它能减少等待，但可能在物体位置改变后继续执行旧计划。模型架构、推理调度是两个独立变量。本仓库中是否启用了异步路径必须单独检查。

## 企业与工业机器人证据

- [Hugging Face 实验](https://huggingface.co/blog/smolvla) 涵盖 SO100、SO101 等平台，可用于了解小模型的微调和执行成本。
- [ROS2SmolVLA 论文](https://arxiv.org/abs/2608.23320) 报告了通过 ROS 2 将 SmolVLA 适配到 Universal Robots UR10e 的抓放实验。对本项目有用的是本地推理和工业机械臂接口验证。该实验不能证明 UR3 与 UR3e 双臂互相避碰或精密插接已解决，也不能据此认定 UR 官方将其作为量产控制器交付。

## 本地复现

先读 [安装说明](../policy/SmolVLA/INSTALLATION.md)、[训练命令](../policy/SmolVLA/train.sh) 和 [运行时封装](../policy/SmolVLA/model.py)。脚本通过外部 LeRobot 实现加载模型，需记录实际安装的版本。先检查以下数据映射。

| WS20 HDF5 | 本地训练脚本使用的映射 |
|---|---|
| `vision/cam_head/colors` | `observation.images.cam_high` → `camera1` |
| `vision/cam_left_wrist/colors` | `observation.images.cam_left_wrist` → `camera2` |
| `vision/cam_right_wrist/colors` | `observation.images.cam_right_wrist` → `camera3` |
| `state/*` 和 `action/*` | 分别拼接为 14 维 `observation.state` 和 `action` |

当前训练启动脚本声明三路 256×256 图像。WS20 是 16:9，转换前决定等比补边或裁剪，检查夹指和线缆是否留在画面中。对三路各抽取同一时刻的一张图验证左右顺序。

## 工位测试

1. 先串行推理，记录相机曝光、推理开始、动作可用、动作实际执行四个时间点。预热与稳定阶段分开。
2. 固定权重和场景，再测试异步调度。记录每百步队列耗尽次数、动作执行时距观测的时间、两段动作衔接处最大角度跳变。
3. 在相同成功率定义下比较正常回程和失败恢复。若每秒输出步数增加，但闭爪时仍在使用下降前的画面，应优先处理陈旧动作。

**选型判断**　关注端到端时延和稳定性。不能用 GPU 单次前向耗时替代完整工位节拍，也不能把模型小视为必然适合现有控制周期。
