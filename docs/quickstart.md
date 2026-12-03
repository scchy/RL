# 快速开始

用四行命令在 CartPole-v1 上训练一个 Double DQN 智能体。示例默认使用 CPU 和固定随机种子，无需 CUDA。

## 环境要求

- Python 3.10、3.11 或 3.12
- 推荐使用虚拟环境隔离依赖

## 安装并训练

```bash
git clone https://github.com/scchy/RL.git
cd RL
pip install -e .
python examples/quickstart_dqn.py --episodes 200
```

训练完成后会自动评估，模型保存到 `runs/dqn_cartpole/q_net.ckpt`。

有 CUDA 环境时，可以切换到 GPU：

```bash
python examples/quickstart_dqn.py --device cuda --episodes 200
```

查看环境、网络、经验回放和评估等全部参数：

```bash
python examples/quickstart_dqn.py --help
```

## 按需安装扩展

```bash
pip install -e ".[atari]"    # Atari 与图像预处理
pip install -e ".[logging]"  # W&B 与 GPU 信息
pip install -e ".[offline]"  # 离线强化学习
pip install -e ".[dev]"      # 测试、静态检查与构建
```

## 使用容器

项目提供 `linux/amd64`、CPU 版 PyTorch 的 GHCR 镜像：

```bash
docker run --rm ghcr.io/scchy/astral:latest --device cpu --episodes 2 --eval-episodes 0
```

## 下一步

- 想理解算法：沿[学习路线](./guide.md)从强化学习概述开始。
- 想看更多效果：浏览 [23 组历史实验回放](./results.md)。
- 想修改实现：核心算法位于 [`src/RLAlgo/`](https://github.com/scchy/RL/tree/main/src/RLAlgo)，最小示例位于 [`examples/`](https://github.com/scchy/RL/tree/main/examples)。
- 想验证环境：运行 `pytest`，或单独执行 `pytest tests/test_dqn.py`。
