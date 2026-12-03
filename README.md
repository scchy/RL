# AstraRL

> 从算法理解到可复现研究与工程实践。

AstraRL 是基于 PyTorch 与 Gymnasium 的强化学习项目，提供清晰的算法实现、中文教程、可运行示例和历史权重兼容能力。

## 特点

- **算法覆盖**：DQN、DDPG、TD3、SAC、PPO/PPO2、A2C、TRPO、CQL 和 Decision Transformer。
- **可复现**：固定随机种子，支持 CPU/CUDA、可选依赖和真实历史权重加载。
- **可验证**：CI 覆盖 Python 3.10–3.12，包含算法更新、文档链接和真实检查点测试。

## 安装

要求 Python 3.10+：

```bash
pip install -e .
```

按需安装扩展：

```bash
pip install -e ".[atari]"    # Atari 与图像预处理
pip install -e ".[logging]"  # W&B 与 GPU 信息
pip install -e ".[offline]"  # 离线强化学习
pip install -e ".[dev]"      # 测试、静态检查与构建
```

## 快速开始

```bash
python examples/quickstart_dqn.py --episodes 200
```

该命令在 CartPole-v1 上训练 Double DQN，默认使用 CPU，并将模型保存到 `runs/dqn_cartpole/q_net.ckpt`。

使用 GPU：

```bash
python examples/quickstart_dqn.py --device cuda --episodes 200
```

更多参数见 `python examples/quickstart_dqn.py --help`。

## 发布与容器

- [GitHub Releases](https://github.com/scchy/RL/releases)：wheel 与源码包。
- [GHCR 容器包](https://github.com/scchy/RL/pkgs/container/astral)：`linux/amd64`、CPU 版 PyTorch。

```bash
docker run --rm ghcr.io/scchy/astral:latest --device cpu --episodes 2 --eval-episodes 0
```

## 文档与实验

- [在线学习文档](https://scchy.github.io/RL/)
- [历史实验结果与 GIF](./docs/results.md)
- [迭代路线图与兼容契约](./ROADMAP.md)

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
├── docs/         # 教程、论文笔记与实验结果
├── projects/     # 独立算法实践
└── experiments/  # 课程、自学与探索性实验
```

## 社区

[贡献指南](./CONTRIBUTING.md) · [变更记录](./CHANGELOG.md) · [行为准则](./CODE_OF_CONDUCT.md) · [安全政策](./SECURITY.md) · [MIT License](./LICENSE)
