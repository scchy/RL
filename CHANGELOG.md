# 变更记录

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 格式，并使用语义化版本。

## [0.2.0] - 2026-12-03

### 新增

- 项目品牌由 ToyRL 升级为 AstraRL，保留 `RLAlgo`、`RLUtils` 和历史实验入口。
- 增加真实历史检查点加载与推理测试，覆盖 MLP、CNN 和共享 CNN。
- 增加后续版本路线图和历史权重兼容契约。

### 修复

- 为旧 SAC 可选参数、旧 PPO Normal 输出头提供显式兼容加载。
- 恢复旧 TD3 CNN 的 LayerNorm 和共享 PPO CNN 的首层 MLP 结构。
- 按检查点形状恢复 CQL 归一化参数，兼容新版 PyTorch 的严格形状校验。

## [0.1.0] - 2026-12-03

### 新增

- 标准 Python 打包、可选依赖、DQN 快速开始和发行包构建。
- Python 3.10–3.12 CI、全核心 Ruff 检查和覆盖率门槛。
- 配置、经验池、README 链接和主要在线/离线算法的回归测试。
- 贡献、安全、Issue 和 Pull Request 规范。
- 响应式 Docsify 首页、分组导航、学习路径和文档链接回归测试。

### 修复

- Dueling DQN 优势值归一化、SAC Tanh 对数概率和 TD3 动作边界。
- DQN 目标网络、探索率衰减和检查点保存/加载。
- PPO 优势值广播、CQL 默认温度学习率和 Gymnasium 版本兼容。
- 经验池轨迹权重淘汰、数值稳定性和参数校验。
- 可选依赖在基础算法导入时被强制加载的问题。

### 说明

- `src/test/` 保留为历史实验入口；自动化测试统一位于 `tests/`。
- 历史模型和二进制实验资产暂保留，不在本次重构中改写 Git 历史。
