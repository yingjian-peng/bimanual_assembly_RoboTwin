# 03 · TinyVLA：换料时，机器人能否听懂该抓哪个？

[总览](README.md) · [上一篇 DP](02_DP.md) · [下一篇 SmolVLA](04_SmolVLA.md)

**原论文**　Wen 等，[TinyVLA: Towards Fast, Data-Efficient Vision-Language-Action Models for Robotic Manipulation](https://arxiv.org/abs/2409.12514)。[作者仓库](https://github.com/liyaxuanliyaxuan/TinyVLA) 记录了 IEEE RA-L 2025 接收信息。[论文 PDF](https://arxiv.org/pdf/2409.12514) · [任务视频与团队信息](https://tiny-vla.github.io/)

## 工作原理

视觉语言模型（VLM）从图像和文字中提取与任务相关的特征，扩散动作解码器再把特征转换为连续控制序列。读论文时把两部分分开：网络能否识别“公头”和“母头”，以及腕部能否以合适角度避开线缆。识别正确仍可能抓偏。

TinyVLA 使用已有多模态骨干，减少从头做大规模机器人动作预训练的需求。复现依然需要兼容的预训练权重、分词器和工位示范。小骨干有利于降低资源需求，扩散解码仍有耗时。对固定工件、固定目标的单一工位，额外的语言输入可能没有收益。

## 美的集团参与的真实机器人研究

[项目页](https://tiny-vla.github.io/) 列出了美的集团等参与单位，展示单臂 Franka 多任务实验、不同指令和新物体测试。新玩具车装盒示例明确提到有人协助。复现时应分别记录自主完成、人工恢复后完成和失败。团队所属企业不能直接证明该模型已在其工厂量产。

**可迁移的工位问题**　混料托盘上有两种接插件。工单变化时，相机画面几乎相同，只有指定料位或型号变化。若控制器始终抓离自己最近的那个，说明动作可能主要依赖位置线索。

## 本地复现

1. 打开 [训练脚本](../policy/TinyVLA/train.sh)，查找 `pretrained_vlm_dir`，记录实际骨干版本、权重来源和冻结层。再读 [训练实现](../policy/TinyVLA/tinyvla/train_tinyvla.py) 与 [动作头](../policy/TinyVLA/tinyvla/policy_heads/)。
2. 检查 [process_data.py](../policy/TinyVLA/process_data.py) 的 `read_state_action`，确认关节模式、14 维顺序和相机映射。检查 [model.py](../policy/TinyVLA/model.py) 的部署预处理与训练一致。WS20 专用入口见[六阶段复现记录](../policy/TinyVLA/README_WS20.md)，已完成 10000 步训练与离线对照，场景 19 闭环仍在保持默认位姿阶段停止。
3. **固定任务对照。** 先用现有 21 条数据和统一的真实任务描述，例如“左臂抓公头，右臂抓母头，提起后带件回位”。记录与 DP 相同的碰撞、抓持和回程指标，并记录峰值显存。
4. **语言消融。** 补采有 A、B 两个可选料位的配对场景。保持初始画面一致，分别要求选 A、选 B，再测试同义表达和空指令。每条训练指令必须对应真实执行的示范。禁止只改文本、沿用错误动作。
5. **故障定位。** 分开统计目标选对率、选对后的抓稳率和完整周期成功率。若目标选对率提高但掉件未减少，应优先检查动作头、夹持方式和数据覆盖。

当前数据只有固定左右分工，做完第 3 步仍不能判断模型能否按指令换型。
