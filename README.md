# bimanual_assembly_RoboTwin

[WS20 仿真窗口操作指南（鼠标、快捷键、碰撞排查）](RoboTwin/docs/WS20_SAPIEN操作指南.md)

本工程基于 **RoboTwin 2.0** 和 **XPolicyLab** 的开源代码进行二次开发，面向双臂机器人协同装配研究。当前以 ALOHA AgileX 双臂抓瓶为基线任务，使用头部和左右腕部三路 RGB 图像及 14 维关节与夹爪目标训练 ACT。

## 项目来源与致谢

| 上游项目与贡献者 | 本工程采用的内容 | 参考版本与论文 |
| --- | --- | --- |
| [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) · 陈天行（Tianxing Chen）等 | SAPIEN 仿真环境、双臂抓瓶任务、专家轨迹采集和任务成功判定 | [1170211](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) · [论文](https://arxiv.org/abs/2506.18088) |
| [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) · XPolicyLab 社区、Tianxing Chen 等 | 观测与动作数据格式、策略适配接口、训练及推理工具 | [e17e8b0](https://github.com/XPolicyLab/XPolicyLab/tree/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e) · [论文](https://arxiv.org/abs/2608.09892) |
| [ACT](https://github.com/tonyzhaozh/act) · Tony Z. Zhao 等 | 动作分块与时间集成算法。本工程使用 RoboDojo 团队为 XPolicyLab 提供的 [ACT 适配实现](XPolicyLab/policy/ACT/) | [论文](https://arxiv.org/abs/2304.13705) |

感谢上述项目的作者和贡献者。表中的提交号标明本工程采用的上游源码版本，便于后续对照修改。

## 本工程的主要改动

- 将 RoboTwin 和 XPolicyLab 作为同级源码目录，在一个 Git 仓库中维护，并精简策略目录。
- 为抓瓶任务增加前置相机开关，按需加载辅助相机和干扰物资源。
- 增加[三路图像与关节动作同步回放工具](RoboTwin/visualize_data.py)，方便逐帧核对训练数据。
- 在 [ACT 训练脚本](XPolicyLab/policy/ACT/imitate_episodes.py) 中增加训练与验证指标、CSV 记录、损失曲线、显存统计及最佳权重保存。

## 目录结构

| 目录 | 职责 |
| --- | --- |
| [dual_arm_model](dual_arm_model/) | UR3 与 UR3e 双臂平台第一版模型、MuJoCo 静态预览及实测校准方法，独立于 RoboTwin 抓瓶任务 |
| [dual_arm_identification](dual_arm_identification/README.md) | WS20 双臂具身智能装配的系统标定、数据准备和仿真实机对齐，参见[后续工作清单](dual_arm_identification/TASKS.md) |
| [RoboTwin](RoboTwin/) | 仿真环境、任务、专家数据采集与可视化 |
| [XPolicyLab](XPolicyLab/) | 数据转换、策略训练与推理，保留 ACT、DP、SmolVLA、TinyVLA 和 Pi_05，另附[策略模板](XPolicyLab/templates/demo_policy/) |

## 当前基线

本版本记录两个目录移至同级后的源码。旧文档和脚本中可能仍有嵌套目录假设，不能直接照搬子模块初始化和更新命令。[自研平台 WS20 双臂抓取回程](RoboTwin/README.md#ws20-双臂抓取回程与-act-试训)的专家示范包含带件回到默认臂姿的过程。完整轨迹的 ACT 训练、插接及策略闭环评估仍待验证。

[双臂平台第一版](dual_arm_model/双臂平台模型文件第一版.md)的 URDF、网格与参考资料随仓库提供。RoboTwin 另行下载的仿真资源、采集数据、转换后的数据集、训练权重及评估输出由本地单独管理。

## 许可证与引用

RoboTwin 采用 [MIT 许可证](RoboTwin/LICENSE)，XPolicyLab 采用 [Apache 2.0 许可证](XPolicyLab/LICENSE)。ACT 及其 DETR 组件分别保留 [ACT 许可证](XPolicyLab/policy/ACT/LICENSE) 和 [DETR 许可证](XPolicyLab/policy/ACT/detr/LICENSE)。其他第三方代码的授权条件见各自目录。

使用相关代码开展研究时，请根据实际使用的组件引用原始论文。完整引用信息可参阅 [RoboTwin 说明](RoboTwin/README.md)、[XPolicyLab 中文说明](XPolicyLab/README.md) 和 [ACT 说明](XPolicyLab/policy/ACT/README.md)。
