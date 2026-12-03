# AstraRL

> 从算法理解到可复现研究与工程实践，探索强化学习的更大边界。

AstraRL（原 ToyRL）是基于 PyTorch 与 Gymnasium 的强化学习学习、研究和实验仓库。包含算法实现、可复现实验、中文教程以及 CS285 作业记录。

项目重点不是封装一个黑盒训练框架，而是提供**可以阅读、运行、调试和复现的算法代码**。

## 功能

- 在线算法：DQN、Double DQN、Dueling DQN、DDPG、TD3、SAC、PPO、PPO2、A2C、TRPO。
- 离线算法：CQL、Decision Transformer；CS285 作业目录另含 IQL 实现。
- 支持离散/连续控制、Atari 图像输入、向量环境与经验回放。
- 默认固定 Python、NumPy 和 PyTorch 随机种子，支持 CPU/CUDA。
- W&B、EnvPool、Atari 和离线数据依赖均为可选安装，不影响核心算法使用。
- 核心模块具有单元测试和 CartPole 端到端训练测试。

## 安装

要求 Python 3.10 或更高版本。推荐使用虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

按需安装扩展：

```bash
pip install -e ".[atari]"    # Atari、OpenCV、Torchvision
pip install -e ".[logging]"  # W&B 与 GPU 显存信息
pip install -e ".[envpool]"  # EnvPool 向量环境
pip install -e ".[offline]"  # Minari 与离线强化学习依赖
pip install -e ".[dev]"      # 测试、静态检查和构建工具
```

## 快速开始

训练 Double DQN，保存最终模型并评估：

```bash
python examples/quickstart_dqn.py --episodes 200
```

执行一个短时间冒烟训练：

```bash
python examples/quickstart_dqn.py \
  --episodes 2 \
  --max-steps 10 \
  --off-minimal-size 16 \
  --sample-size 16 \
  --eval-episodes 0 \
  --output runs/smoke
```

常用参数可通过 `python examples/quickstart_dqn.py --help` 查看。模型默认写入 `runs/dqn_cartpole/q_net.ckpt`。

也可以直接使用原有 API：

```python
import gymnasium as gym

from RLAlgo.DQN import DQN
from RLUtils import Config, train_off_policy

env = gym.make("CartPole-v1")
cfg = Config(
    env,
    device="cpu",
    save_path="runs/dqn",
    hidden_layers_dim=[128, 128],
    num_episode=200,
    off_buffer_size=10_000,
    off_minimal_size=1_000,
    sample_size=64,
    max_episode_steps=500,
)
agent = DQN(
    state_dim=cfg.state_dim,
    hidden_layers_dim=cfg.hidden_layers_dim,
    action_dim=cfg.action_dim,
    learning_rate=1e-3,
    gamma=0.99,
    device=cfg.device,
    dqn_type="DoubleDQN",
)
train_off_policy(env, agent, cfg)
agent.save_model(cfg.save_path)
```

更多历史实验入口位于 `src/test/`；这些脚本用于复现实验，不属于快速单元测试。

## 质量检查

```bash
pip install -e ".[dev]"
pytest
ruff check src/RLAlgo src/RLUtils tests examples
python -m build
```

CI 在 Python 3.10、3.11 和 3.12 上执行相同检查，并要求核心语句覆盖率不低于 40%。测试不需要 GPU、Atari ROM 或外部服务。

## 可复现性

- 使用 `Config(seed=42, device="cpu")` 显式记录种子与设备。
- `Config.to_dict()` 返回配置副本，可交给实验跟踪器，避免日志配置污染运行配置。
- 网络保存为 PyTorch `state_dict`；加载时使用目标设备映射。
- 完整复现实验时应同时记录依赖版本、环境 ID、算法参数和评估种子。

## 历史权重兼容

AstraRL 保留原算法导入路径和历史实验入口。CI 使用仓库中的真实权重执行严格加载与前向推理，覆盖 MLP、CNN、共享 CNN 及多种 Agent 加载路径：

```bash
pytest tests/test_historical_checkpoints.py
```

旧 SAC、PPO、TD3 CNN 和共享 PPO CNN 的结构差异由显式适配处理，不会用无条件 `strict=False` 隐藏参数错误。完整环境回放与 GIF 再生成计划见[迭代路线图](./ROADMAP.md)。

## 目录

```text
.
├── src/
│   ├── RLAlgo/          # 在线与离线算法、网络定义
│   ├── RLUtils/         # 配置、经验池、训练循环、环境工具
│   ├── LLMRL/           # LLMRL 实验
│   └── RAGRL/           # RAGRL 实验
├── examples/            # 可直接运行的最小示例
├── tests/               # 快速单元与集成测试
├── docs/                # 中文教程和论文笔记
├── projects/            # 独立算法实践
└── experiments/         # 课程、自学与探索性实验（不进入核心发行包）
    ├── cs285_2023HW/
    ├── joyRLTask/
    ├── Self_Study/
    └── train.ipynb
```

在线文档：[https://scchy.github.io/RL](https://scchy.github.io/RL)。项目采用 [MIT License](./LICENSE)。

## 协作与维护

- [贡献指南](./CONTRIBUTING.md)
- [迭代路线图与历史权重兼容契约](./ROADMAP.md)
- [变更记录](./CHANGELOG.md)
- [行为准则](./CODE_OF_CONDUCT.md)
- [安全政策](./SECURITY.md)

## 训练结果展示

以下结果来自历史实验，用于记录和复现，不代表在所有随机种子下都能获得相同表现。

| 环境与描述 | 实验入口 | 效果 |
|-|-|-|
| Hopper-v4；状态 (11,)，动作 (3,)，连续 [-1.0, 1.0] | [PPO2](./src/test/test_ppo.py) | ![PPO2 Hopper](./docs/pic/PPO2_Hopper-v4.gif) |
| Humanoid-v4；状态 (376,)，动作 (17,)，连续 [-0.4, 0.4] | [PPO2](./src/test/test_ppo.py) | ![PPO2 Humanoid](./docs/pic/PPO2_Humanoid-v4-simple.gif) |
| ALE/DemonAttack-v5；状态 (210, 160, 3)，6 个离散动作 | [PPO2](./src/test/test_ppo_atari.py) | ![PPO2 DemonAttack](./docs/pic/PPO2_DemonAttack_v5.gif) |
| ALE/AirRaid-v5；状态 (250, 160, 3)，6 个离散动作 | [PPO2](./src/test/test_ppo_atari.py) | ![PPO2 AirRaid](./docs/pic/PPO2_AirRaid_v5.gif) |
| ALE/Alien-v5；状态 (210, 160, 3)，18 个离散动作 | [PPO2](./src/test/test_ppo_atari.py) | ![PPO2 Alien](./docs/pic/PPO2_Alien_v5.gif) |
| Walker2d-v4；状态 (17,)，动作 (6,)，连续 [-1.0, 1.0] | [PPO2](./src/test/test_ppo.py) | ![PPO2 Walker2d](./docs/pic/PPO2_Walker2d_v4.gif) |
| HumanoidStandup-v4；状态 (376,)，动作 (17,)，连续 [-0.4, 0.4] | [PPO2](./src/test/test_ppo.py) | ![PPO2 HumanoidStandup](./docs/pic/PPO2_HumanoidStandup_v4.gif) |
| CartPole-v1；状态 (4,)，2 个离散动作 | [Dueling DQN](./src/test/test_dqn.py) | ![Dueling DQN CartPole](./docs/pic/duelingDQN_CartPole-v1.gif) |
| MountainCar-v0；状态 (2,)，3 个离散动作 | [Dueling DQN](./src/test/test_dqn.py) | ![Dueling DQN MountainCar](./docs/pic/duelingDQN_MountainCar-v0.gif) |
| Acrobot-v1；状态 (6,)，3 个离散动作 | [Dueling DQN](./src/test/test_dqn.py) | ![Dueling DQN Acrobot](./docs/pic/DQN_Acrobot-v1.gif) |
| LunarLander-v2；状态 (8,)，4 个离散动作 | [Dueling DQN](./src/test/test_dqn.py) | ![Dueling DQN LunarLander](./docs/pic/duelingDQN_LunarLander-v2.gif) |
| ALE/DemonAttack-v5；状态 (210, 160, 3)，6 个离散动作 | [Double DQN](./src/test/test_dqn.py) | ![Double DQN DemonAttack](./docs/pic/DQN_DemonAttack-v5.gif) |
| BipedalWalker-v3；状态 (24,)，动作 (4,)，连续 [-1.0, 1.0] | [DDPG](./src/test/test_ddpg.py) | ![DDPG BipedalWalker](./docs/pic/DDPG_BipedalWalker.gif) |
| BipedalWalkerHardcore-v3；状态 (24,)，动作 (4,)，连续 [-1.0, 1.0] | [TD3](./src/test/test_TD3.py) | ![TD3 BipedalWalkerHardcore](./docs/pic/TD3_perf_new.gif) |
| Reacher-v4；状态 (11,)，动作 (2,)，连续 [-1.0, 1.0] | [SAC](./src/test/test_sac.py) | ![SAC Reacher](./docs/pic/SAC_Reacher-v4.gif) |
| Pusher-v4；状态 (23,)，动作 (7,)，连续 [-2.0, 2.0] | [SAC](./src/test/test_sac.py) | ![SAC Pusher](./docs/pic/SAC_Pusher-v4.gif) |
| CarRacing-v2；状态 (96, 96, 3)，动作 (3,)，连续 [-1.0, 1.0] | [TD3](./src/test/test_TD3.py) | ![TD3 CarRacing](./docs/pic/TD3_CarRacing-v2.gif) |
| InvertedPendulum-v4；状态 (4,)，动作 (1,)，连续 [-3.0, 3.0] | [TD3](./src/test/test_TD3.py) | ![TD3 InvertedPendulum](./docs/pic/TD3_InvertedPendulum-v4.gif) |
| HalfCheetah-v4；状态 (17,)，动作 (6,)，连续 [-1.0, 1.0] | [PPO](./src/test/test_ppo.py) | ![PPO HalfCheetah](./docs/pic/PPO_HalfCheetah-v4.gif) |
| ALE/Breakout-v5；状态 (210, 160, 3)，4 个离散动作 | [PPO2](./src/test/test_ppo_atari.py) | ![PPO2 Breakout](./docs/pic/PPO2_Breakout_v5.gif) |
| ALE/DoubleDunk-v5；状态 (210, 160, 3)，18 个离散动作 | [PPO2](./src/test/test_ppo_atari.py) | ![PPO2 DoubleDunk](./docs/pic/PPO2_DoubleDunk_v5.gif) |
| ALE/Galaxian-v5；状态 (210, 160, 3)，6 个离散动作 | [PPO2](./src/test/test_ppo_atari.py) | ![PPO2 Galaxian](./docs/pic/PPO2_Galaxian_v5.gif) |
| Walker2d-v4；状态 (17,)，动作 (6,)，连续 [-1.0, 1.0] | [CQL](./src/test/test_cql.py) | ![CQL Walker2d](./docs/pic/CQL_Walk2d-v4.gif) |
