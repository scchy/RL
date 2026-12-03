# 学习路线

不必一次读完所有内容。先运行一个示例建立直觉，再按阶段理解公式、算法与实验。

## 动手与理论并行

1. **先跑起来**：完成[快速开始](./quickstart.md)，观察 Double DQN 在 CartPole-v1 上的训练与评估。
2. **读懂核心概念**：学习 MDP、贝尔曼方程和表格方法，建立价值函数与策略的基本直觉。
3. **对照实现**：每学一个算法，都对照 `src/RLAlgo/` 中的实现和历史实验，不停留在公式层面。
4. **完成一次自己的实验**：修改环境或参数，记录随机种子、配置与结果，再和历史回放比较。

## 阶段一：基础理论

- [强化学习概述](./zh-cn/01-强化学习概述.md)：智能体、环境、奖励与学习目标。
- [马尔可夫决策过程](./zh-cn/02-隐马尔可夫决策过程.md)：状态转移与决策建模。
- [贝尔曼方程](./zh-cn/03-贝尔曼方程.md)：价值函数与最优性递推。
- [基于价值的探索方法](./zh-cn/04-基于价值的探索方法总结.md)：如何在探索与利用之间取舍。
- [传统表格方法](./zh-cn/05-基于价值的传统表格方法总结.md)：用表格方法建立可计算的基础。

## 阶段二：价值方法

- [策略梯度](./zh-cn/06-基于价值的策略梯度.md)
- [DQN、Double DQN 与 Dueling DQN](./zh-cn/07-基于价值的DQN_DoubleDQN_DuelingDQN.md)
- [深度强化学习方法总结](./zh-cn/08-基于价值的DRL方法总结.md)

## 阶段三：策略优化与连续控制

- [置信域算法](./zh-cn/09_1_置信域算法.md)
- [PPO 与 Actor-Critic](./zh-cn/09-基于策略的PPO.md)
- [PPO2](./zh-cn/10-基于策略的PPO2.md)
- [DDPG](./zh-cn/11-基于策略的离线算法DDPG.md)、[TD3](./zh-cn/12-基于策略的离线算法TD3.md)、[SAC](./zh-cn/13-基于策略的离线算法SAC.md)
- [策略方法总结](./zh-cn/14-基于策略的方法总结.md)：集中对照连续控制实验与参数。

## 阶段四：离线与前沿

- [Offline RL 与 CQL](./zh-cn/17-batchRL_CQL.md)
- [Decision Transformer 选择时机](./zh-cn/papers/2024_When_should_we_prefer_DECISION_TRANSFORMERS_FOR_offline-RL.md)
- [RLHF 与 DeepSeek-R1](./zh-cn/16-RLHF_VS_deepseek-r1.md)

## 按论文的演进阅读

从 1983 年的自适应神经元、1988 年的 TD 学习，到 Dyna、策略梯度、Decision Transformer 与 ICM，[论文索引](./zh-cn/15-paper.md)把原始论文和阅读笔记放在一起。

## 用实验检验理解

[历史实验结果](./results.md)收录 23 组 CartPole、Atari、MuJoCo 等环境的回放。它们来自历史实验，用于记录和复现，不代表所有随机种子下都能获得相同表现。
