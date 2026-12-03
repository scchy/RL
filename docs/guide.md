# 学习路线与算法地图

不用按目录硬读。先根据你的任务选择算法，再沿“直觉 → 图解 → 实现 → 实验”往下走。

## 先选择你的目标

| 你想解决的问题 | 推荐入口 | 先弄懂什么 | 对照实验 |
| --- | --- | --- | --- |
| 第一次接触 RL | [MDP 与交互循环](./zh-cn/02-隐马尔可夫决策过程.md) | 状态、动作、奖励、价值如何连接 | [DQN 快速开始](./quickstart.md) |
| 离散动作，想学会“选动作” | [DQN 家族](./zh-cn/07-基于价值的DQN_DoubleDQN_DuelingDQN.md) | TD target、经验回放、目标网络 | LunarLander、DemonAttack |
| 想了解如何直接优化策略 | [策略梯度与 REINFORCE](./zh-cn/06-基于价值的策略梯度.md) | 回报如何变成策略的梯度 | CartPole |
| 想要稳定、通用的策略更新 | [PPO 与 Actor-Critic](./zh-cn/09-基于策略的PPO.md) | 概率比、优势函数、Clip | Hopper、Humanoid、Atari |
| 做连续控制 | [DDPG](./zh-cn/11-基于策略的离线算法DDPG.md) → [TD3](./zh-cn/12-基于策略的离线算法TD3.md) → [SAC](./zh-cn/13-基于策略的离线算法SAC.md) | 确定性策略、双 Critic、最大熵 | BipedalWalker、Pusher、CarRacing |
| 只有固定数据集，不能在线交互 | [Offline RL 与 CQL](./zh-cn/17-batchRL_CQL.md) | 分布外动作与保守价值估计 | Walker2d |
| 想对齐大语言模型偏好 | [RLHF 与 DeepSeek-R1](./zh-cn/16-RLHF_VS_deepseek-r1.md) | 奖励模型、PPO、DPO | 概念推导与公式对照 |

## 一张图理解 RL 的基本循环

<DiagramView src="/diagrams/agent-loop.svg" alt="智能体与环境在每个 timestep 的交互循环" />

读任何算法页时，都先问三个问题：

1. **数据从哪里来**：在线交互、经验回放，还是固定数据集？
2. **目标怎么算**：Q 值、策略梯度、优势函数，还是保守价值？
3. **策略怎么更新**：直接取最大 Q、梯度上升，还是带约束的 Actor 更新？

## 四条渐进路线

### 路线一：先建立基础直觉

1. [强化学习概述](./zh-cn/01-强化学习概述.md)：看算法谱系与方法演进。
2. [MDP](./zh-cn/02-隐马尔可夫决策过程.md)：理解交互五元组。
3. [贝尔曼方程](./zh-cn/03-贝尔曼方程.md)：把长期回报写成递归价值。
4. [探索与利用](./zh-cn/04-基于价值的探索方法总结.md)：理解为什么只选当前最优并不够。
5. [表格方法](./zh-cn/05-基于价值的传统表格方法总结.md)：用小型状态空间看清更新过程。

### 路线二：从价值方法到 DQN

1. [DQN、Double DQN 与 Dueling DQN](./zh-cn/07-基于价值的DQN_DoubleDQN_DuelingDQN.md)：分别理解 TD target 与网络结构。
2. [深度价值方法总结](./zh-cn/08-基于价值的DRL方法总结.md)：对照变体、配置与实验效果。

### 路线三：从策略梯度到连续控制

1. [策略梯度与 REINFORCE](./zh-cn/06-基于价值的策略梯度.md)：理解为什么回报能直接改变动作概率。
2. [置信域与 TRPO](./zh-cn/09_1_置信域算法.md)：理解为什么要限制更新幅度。
3. [PPO](./zh-cn/09-基于策略的PPO.md) 与 [PPO2](./zh-cn/10-基于策略的PPO2.md)：看 Clip 和工程实现如何稳定训练。
4. [DDPG](./zh-cn/11-基于策略的离线算法DDPG.md)、[TD3](./zh-cn/12-基于策略的离线算法TD3.md)、[SAC](./zh-cn/13-基于策略的离线算法SAC.md)：逐步解决连续控制中的样本效率、高估和探索问题。
5. [策略方法总结](./zh-cn/14-基于策略的方法总结.md)：集中对照连续控制配置。

### 路线四：离线与前沿

- [Offline RL 与 CQL](./zh-cn/17-batchRL_CQL.md)：理解为什么离线数据会让 OOD 动作被高估。
- [RLHF 与 DeepSeek-R1](./zh-cn/16-RLHF_VS_deepseek-r1.md)：把 PPO 的思路连接到语言模型偏好优化。

## 用实验检验理解

不要只复现一条成功曲线。一次只改一个变量，并记录环境 ID、随机种子、设备、关键配置和评估回合。

[历史实验结果](./results.md)提供 23 组回放；[检查点清单](https://github.com/scchy/RL/blob/main/src/test/checkpoints.json)记录对应的网络参数、预处理、入口和权重哈希。19 组权重可用，4 组缺失项已明确标记。它们用于对照与复现，不代表所有随机种子下都有相同表现。
