# AstraRL 强化学习笔记

从基础理论、算法推导到代码实践和论文阅读，记录一条可执行、可复现的强化学习学习路径。

## 快速入口

- **第一次使用**：从[强化学习概述](zh-cn/01-强化学习概述.md)开始，按左侧目录顺序阅读。
- **关注代码**：前往[项目快速开始](https://github.com/scchy/RL#快速开始)，运行 CartPole 上的 DQN 示例。
- **关注算法推导**：阅读[贝尔曼方程](zh-cn/03-贝尔曼方程.md)、[策略梯度](zh-cn/06-基于价值的策略梯度.md)和 [PPO](zh-cn/09-基于策略的PPO.md)。
- **关注前沿方法**：查看[离线强化学习 CQL](zh-cn/17-batchRL_CQL.md)、[Decision Transformer](zh-cn/papers/2024_When_should_we_prefer_DECISION_TRANSFORMERS_FOR_offline-RL.md)和 [RLHF](zh-cn/16-RLHF_VS_deepseek-r1.md)。

## 推荐学习路径

1. **基础概念**：MDP、贝尔曼方程、价值函数与表格方法。
2. **深度价值方法**：DQN、Double DQN、Dueling DQN 及价值方法总结。
3. **策略优化**：策略梯度、置信域方法、PPO/PPO2、DDPG、TD3 和 SAC。
4. **离线与序列决策**：CQL、Decision Transformer 及相关论文。
5. **扩展主题**：RLHF、ICM 和经典论文阅读。

## 文档与代码的关系

文档站点负责解释概念和算法；仓库提供算法实现、最小示例、自动化测试和历史实验结果。阅读笔记时，可结合 `src/RLAlgo/` 中的实现进行调试。

- [安装与运行](https://github.com/scchy/RL#安装)
- [算法与实验结果](https://github.com/scchy/RL#训练结果展示)
- [贡献指南](https://github.com/scchy/RL/blob/main/CONTRIBUTING.md)
- [迭代路线图](https://github.com/scchy/RL/blob/main/ROADMAP.md)
- [变更记录](https://github.com/scchy/RL/blob/main/CHANGELOG.md)

## 学习资源

- [《蘑菇书 EasyRL》](https://datawhalechina.github.io/easy-rl/#/)
- [《动手强化学习》](https://hrl.boyuai.com/)
- [李宏毅深度强化学习课程](https://speech.ee.ntu.edu.tw/~tlkagk/courses_MLDS18.html)
- [Reinforcement Learning: Theory and Algorithms](https://rltheorybook.github.io/)
