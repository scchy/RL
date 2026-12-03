<div align="center">
  <img src="./.github/assets/banner.svg" alt="AstraRL：从公式到智能体，能跑、能学、能复现" width="100%" />

  <h3>把强化学习的「原理、代码与实验」连成一条完整路径</h3>

  [![CI](https://github.com/scchy/RL/actions/workflows/ci.yml/badge.svg)](https://github.com/scchy/RL/actions/workflows/ci.yml)
  [![Docs](https://img.shields.io/badge/Docs-online-6d4aff)](https://scchy.github.io/RL/)
  [![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
  [![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
  [![Algorithms](https://img.shields.io/badge/Algorithms-10%2B-blueviolet)](#算法地图)
  [![License](https://img.shields.io/badge/License-MIT-22c55e)](./LICENSE)

  [快速开始](#快速开始) · [算法地图](#算法地图) · [实验回放](./docs/results.md) · [中文文档](https://scchy.github.io/RL/) · [English](#english)
</div>

---

很多 RL 仓库只给你算法代码；AstraRL 把「为什么、怎么实现、效果如何」连成闭环——**中文推导、PyTorch 实现、最小示例、论文笔记与 23 组历史实验回放彼此对应**。默认 CPU、固定随机种子，真实历史权重参与 CI，让学习不止于 `import` 成功。

<a id="english"></a>
**English:** AstraRL is a reproducible reinforcement learning project built with PyTorch and Gymnasium, combining readable implementations, hands-on examples, Chinese tutorials, paper notes, and experiment replays—from DQN and PPO to offline RL.

## 快速开始

要求 Python 3.10+。四行命令跑通第一个 Double DQN 智能体：

```bash
git clone https://github.com/scchy/RL.git
cd RL
pip install -e .
python examples/quickstart_dqn.py --episodes 200
```

默认使用 CPU 和固定随机种子，在 CartPole-v1 上训练并评估，模型保存至 `runs/dqn_cartpole/q_net.ckpt`。有 CUDA 环境时追加 `--device cuda`；全部参数可通过 `--help` 查看。

<div align="center">
  <img src="./docs/pic/PPO2_Humanoid-v4-simple.gif" alt="PPO2 在 Humanoid-v4 高维连续控制环境中的历史实验回放" width="720" />
  <p><sub>PPO2 · Humanoid-v4 · 376 维状态 / 17 维连续动作 · <a href="./docs/results.md">查看全部 23 组实验</a></sub></p>
</div>

## 为什么是 AstraRL

| 只有算法代码 | AstraRL 的完整学习闭环 |
| --- | --- |
| 公式、实现与实验彼此分散 | 中文推导 → 可读实现 → 最小示例 → 历史回放 |
| 不知道从何学起 | MDP → 价值方法 → 策略优化 → 离线 RL 的明确路线 |
| 环境、种子与结果难以追踪 | 固定随机种子，支持 CPU/CUDA，记录环境与实验入口 |
| `import` 成功就算完成 | CI 覆盖算法更新、文档链接和真实历史权重前向推理 |

**想动手？** 从最小示例开始，修改环境、网络与训练参数，再用真实回放对照实验结果。

**想读懂？** 沿中文路线学习，让公式、代码与论文笔记互相对照。

## 算法地图

| 方向 | 已实现算法 | 推荐入口 |
| --- | --- | --- |
| 价值方法 | DQN、Double DQN、Dueling DQN | [DQN 原理与变体](./docs/zh-cn/07-基于价值的DQN_DoubleDQN_DuelingDQN.md) |
| 策略优化 | A2C、TRPO、PPO、PPO2 | [PPO 与 Actor-Critic](./docs/zh-cn/09-基于策略的PPO.md) |
| 连续控制 | DDPG、TD3、SAC | [策略方法总结](./docs/zh-cn/14-基于策略的方法总结.md) |
| 离线与序列决策 | CQL、Decision Transformer | [Offline RL 与 CQL](./docs/zh-cn/17-batchRL_CQL.md) |

不知道从哪开始？打开[完整学习路线](./docs/guide.md)。

## 按需安装

```bash
pip install -e ".[atari]"    # Atari 与图像预处理
pip install -e ".[logging]"  # W&B 与 GPU 信息
pip install -e ".[offline]"  # 离线强化学习
pip install -e ".[dev]"      # 测试、静态检查与构建
```

## 发布与容器

- [GitHub Releases](https://github.com/scchy/RL/releases)：wheel 与源码包。
- [GHCR 容器包](https://github.com/scchy/RL/pkgs/container/astral)：`linux/amd64`、CPU 版 PyTorch。

```bash
docker run --rm ghcr.io/scchy/astral:latest --device cpu --episodes 2 --eval-episodes 0
```

## 文档与实验

- [在线学习文档](https://scchy.github.io/RL/)：教程、公式、论文笔记与全站搜索。
- [历史实验结果与 GIF](./docs/results.md)：环境、实验入口与回放一一对应。
- [迭代路线图与兼容契约](./ROADMAP.md)：项目计划和历史兼容边界。

## 历史权重兼容

保留 `RLAlgo`、`RLUtils` 和旧实验入口。CI 使用真实历史权重执行严格加载与前向推理，覆盖 MLP、CNN 和共享 CNN；结构差异通过显式适配处理，而不是无条件使用 `strict=False`。

```bash
pytest tests/test_historical_checkpoints.py
```

## 质量检查

```bash
pip install -e ".[dev]"
pytest
ruff check src/RLAlgo src/RLUtils tests examples
python -m build
```

## 目录

```text
├── src/          # 核心算法与运行工具
├── examples/     # 官方最小示例
├── tests/        # 自动化与历史权重测试
├── docs/         # VitePress 教程、论文笔记与实验结果
├── projects/     # 独立算法实践
└── experiments/  # 课程、自学与探索性实验
```

## 社区

如果这个项目帮你跑通了一个算法或读懂了一篇论文，欢迎 Star、分享或参与贡献。

[贡献指南](./CONTRIBUTING.md) · [变更记录](./CHANGELOG.md) · [行为准则](./CODE_OF_CONDUCT.md) · [安全政策](./SECURITY.md) · [MIT License](./LICENSE)
