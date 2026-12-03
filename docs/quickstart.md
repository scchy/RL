# 快速开始

用四行命令在 CartPole-v1 上训练一个 Double DQN 智能体。默认使用 CPU 和固定随机种子，不需要 CUDA，也不需要先读完整套理论。

## 1. 准备环境

要求 Python 3.10、3.11 或 3.12。推荐使用虚拟环境隔离依赖：

```bash
python -m venv .venv
source .venv/bin/activate        # Windows 使用 .venv\Scripts\activate
python -m pip install --upgrade pip
```

## 2. 安装并训练

```bash
git clone https://github.com/scchy/RL.git
cd RL
pip install -e .
python examples/quickstart_dqn.py --episodes 200
```

这段命令会完成四件事：

1. 创建 CartPole-v1 环境；
2. 用 Double DQN 收集经验并更新网络；
3. 保存模型到 `runs/dqn_cartpole/q_net.ckpt`；
4. 再运行 5 个评估回合，打印每回合回报。

回报会随训练波动，不代表每次都得到相同曲线。当前示例固定 `seed=42`，便于你重复自己的对照实验。

## 3. 用两分钟读懂这段示例

官方入口只有 78 行，可以按下面的顺序阅读：

| 位置 | 作用 | 你可以改什么 |
| --- | --- | --- |
| [参数解析](https://github.com/scchy/RL/blob/main/examples/quickstart_dqn.py#L10-L23) | 环境、训练轮数、种子、设备和输出目录 | 改 `--env`、`--episodes`、`--seed` |
| [训练配置](https://github.com/scchy/RL/blob/main/examples/quickstart_dqn.py#L28-L46) | 网络宽度、学习率、经验回放与探索率 | 改网络容量、buffer 和探索衰减 |
| [创建 Agent](https://github.com/scchy/RL/blob/main/examples/quickstart_dqn.py#L47-L59) | 创建 Double DQN 与目标网络 | 对照 `src/RLAlgo/DQN.py` 看 TD target |
| [训练与保存](https://github.com/scchy/RL/blob/main/examples/quickstart_dqn.py#L60-L61) | 真实参数更新并保存 `state_dict` | 调整训练轮数与输出目录 |
| [独立评估](https://github.com/scchy/RL/blob/main/examples/quickstart_dqn.py#L63-L74) | 新建环境执行策略 | 增加评估回合或改为渲染 |

训练时可以先看动作选择：`policy` 负责探索或取最大 Q 值；更新时再对照 `update`，重点看下面两行分别由谁选择动作、谁评估动作：

```python
next_actions = self.q(next_states).argmax(dim=1, keepdim=True)
max_next_q = target_next_q.gather(1, next_actions)
```

这就是 Double DQN 减少高估的关键。想继续对比，打开 [DQN 家族图解](./zh-cn/07-基于价值的DQN_DoubleDQN_DuelingDQN.md)。

## 4. 做第一个自己的实验

只改一个变量，其他配置保持不变，结果才容易比较。

```bash
# 基线：CPU，种子 42
python examples/quickstart_dqn.py --episodes 200 --seed 42

# 对照：换一个随机种子
python examples/quickstart_dqn.py --episodes 200 --seed 7

# 使用 CUDA（需要本机已安装可用的 CUDA 环境）
python examples/quickstart_dqn.py --device cuda --episodes 200

# 记录到 W&B（先安装 logging 扩展并登录）
pip install -e ".[logging]"
python examples/quickstart_dqn.py --wandb --episodes 200
```

全部参数可通过 `python examples/quickstart_dqn.py --help` 查看。

## 按需安装扩展

```bash
pip install -e ".[atari]"    # Atari 与图像预处理
pip install -e ".[logging]"  # W&B 与 GPU 信息
pip install -e ".[offline]"  # 离线强化学习
pip install -e ".[dev]"      # 测试、静态检查与构建
```

也可以使用 `linux/amd64`、CPU 版 PyTorch 的 GHCR 镜像：

```bash
docker run --rm ghcr.io/scchy/astral:latest --device cpu --episodes 2 --eval-episodes 0
```

## 下一步

- 还不熟悉 RL：先读[智能体与环境](./zh-cn/02-隐马尔可夫决策过程.md)，再理解 DQN。
- 想按任务选算法：打开[学习路线与算法地图](./guide.md)。
- 想看复杂控制：浏览 [Humanoid、Atari 等 23 组历史回放](./results.md)。
- 想验证环境：运行 `pytest tests/test_dqn.py`。
