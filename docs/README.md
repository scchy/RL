# AstraRL 强化学习笔记

从基础理论、算法推导到代码实践和论文阅读，建立可执行、可复现的强化学习学习路径。

## 从这里开始

- **学习理论**：按[强化学习概述](zh-cn/01-强化学习概述.md)和左侧目录顺序阅读。
- **运行代码**：前往[项目快速开始](https://github.com/scchy/RL#快速开始)，完成 DQN 示例。
- **查看实验**：浏览[历史结果与 GIF](results.md)。

## 文档地图

- [基础理论](zh-cn/01-强化学习概述.md)：MDP、贝尔曼方程与表格方法。
- [价值方法](zh-cn/07-基于价值的DQN_DoubleDQN_DuelingDQN.md)：DQN、Double DQN、Dueling DQN。
- [策略优化](zh-cn/09-基于策略的PPO.md)：PPO/PPO2、DDPG、TD3、SAC。
- [离线与前沿](zh-cn/17-batchRL_CQL.md)：CQL、Decision Transformer、RLHF。
- [论文索引](zh-cn/15-paper.md)：经典论文与阅读笔记。

## 项目约定

算法实现位于 `src/RLAlgo/`，最小示例位于 `examples/`，自动化测试位于 `tests/`。项目保持旧导入路径和历史权重兼容，详细计划见[迭代路线图](https://github.com/scchy/RL/blob/main/ROADMAP.md)。
