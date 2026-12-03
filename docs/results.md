# 历史实验结果

这些结果来自历史实验，用于记录和复现，不代表所有随机种子下都能获得相同表现。完整环境回放与 GIF 再生成计划见[迭代路线图](https://github.com/scchy/RL/blob/main/ROADMAP.md)。

| 环境与描述 | 实验入口 | 效果 |
|-|-|-|
| Hopper-v4；状态 (11,)，动作 (3,)，连续 [-1.0, 1.0] | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo.py) | ![PPO2 Hopper](pic/PPO2_Hopper-v4.gif) |
| Humanoid-v4；状态 (376,)，动作 (17,)，连续 [-0.4, 0.4] | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo.py) | ![PPO2 Humanoid](pic/PPO2_Humanoid-v4-simple.gif) |
| ALE/DemonAttack-v5；状态 (210, 160, 3)，6 个离散动作 | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo_atari.py) | ![PPO2 DemonAttack](pic/PPO2_DemonAttack_v5.gif) |
| ALE/AirRaid-v5；状态 (250, 160, 3)，6 个离散动作 | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo_atari.py) | ![PPO2 AirRaid](pic/PPO2_AirRaid_v5.gif) |
| ALE/Alien-v5；状态 (210, 160, 3)，18 个离散动作 | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo_atari.py) | ![PPO2 Alien](pic/PPO2_Alien_v5.gif) |
| Walker2d-v4；状态 (17,)，动作 (6,)，连续 [-1.0, 1.0] | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo.py) | ![PPO2 Walker2d](pic/PPO2_Walker2d_v4.gif) |
| HumanoidStandup-v4；状态 (376,)，动作 (17,)，连续 [-0.4, 0.4] | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo.py) | ![PPO2 HumanoidStandup](pic/PPO2_HumanoidStandup_v4.gif) |
| CartPole-v1；状态 (4,)，2 个离散动作 | [Dueling DQN](https://github.com/scchy/RL/blob/main/src/test/test_dqn.py) | ![Dueling DQN CartPole](pic/duelingDQN_CartPole-v1.gif) |
| MountainCar-v0；状态 (2,)，3 个离散动作 | [Dueling DQN](https://github.com/scchy/RL/blob/main/src/test/test_dqn.py) | ![Dueling DQN MountainCar](pic/duelingDQN_MountainCar-v0.gif) |
| Acrobot-v1；状态 (6,)，3 个离散动作 | [Dueling DQN](https://github.com/scchy/RL/blob/main/src/test/test_dqn.py) | ![Dueling DQN Acrobot](pic/DQN_Acrobot-v1.gif) |
| LunarLander-v2；状态 (8,)，4 个离散动作 | [Dueling DQN](https://github.com/scchy/RL/blob/main/src/test/test_dqn.py) | ![Dueling DQN LunarLander](pic/duelingDQN_LunarLander-v2.gif) |
| ALE/DemonAttack-v5；状态 (210, 160, 3)，6 个离散动作 | [Double DQN](https://github.com/scchy/RL/blob/main/src/test/test_dqn.py) | ![Double DQN DemonAttack](pic/DQN_DemonAttack-v5.gif) |
| BipedalWalker-v3；状态 (24,)，动作 (4,)，连续 [-1.0, 1.0] | [DDPG](https://github.com/scchy/RL/blob/main/src/test/test_ddpg.py) | ![DDPG BipedalWalker](pic/DDPG_BipedalWalker.gif) |
| BipedalWalkerHardcore-v3；状态 (24,)，动作 (4,)，连续 [-1.0, 1.0] | [TD3](https://github.com/scchy/RL/blob/main/src/test/test_TD3.py) | ![TD3 BipedalWalkerHardcore](pic/TD3_perf_new.gif) |
| Reacher-v4；状态 (11,)，动作 (2,)，连续 [-1.0, 1.0] | [SAC](https://github.com/scchy/RL/blob/main/src/test/test_sac.py) | ![SAC Reacher](pic/SAC_Reacher-v4.gif) |
| Pusher-v4；状态 (23,)，动作 (7,)，连续 [-2.0, 2.0] | [SAC](https://github.com/scchy/RL/blob/main/src/test/test_sac.py) | ![SAC Pusher](pic/SAC_Pusher-v4.gif) |
| CarRacing-v2；状态 (96, 96, 3)，动作 (3,)，连续 [-1.0, 1.0] | [TD3](https://github.com/scchy/RL/blob/main/src/test/test_TD3.py) | ![TD3 CarRacing](pic/TD3_CarRacing-v2.gif) |
| InvertedPendulum-v4；状态 (4,)，动作 (1,)，连续 [-3.0, 3.0] | [TD3](https://github.com/scchy/RL/blob/main/src/test/test_TD3.py) | ![TD3 InvertedPendulum](pic/TD3_InvertedPendulum-v4.gif) |
| HalfCheetah-v4；状态 (17,)，动作 (6,)，连续 [-1.0, 1.0] | [PPO](https://github.com/scchy/RL/blob/main/src/test/test_ppo.py) | ![PPO HalfCheetah](pic/PPO_HalfCheetah-v4.gif) |
| ALE/Breakout-v5；状态 (210, 160, 3)，4 个离散动作 | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo_atari.py) | ![PPO2 Breakout](pic/PPO2_Breakout_v5.gif) |
| ALE/DoubleDunk-v5；状态 (210, 160, 3)，18 个离散动作 | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo_atari.py) | ![PPO2 DoubleDunk](pic/PPO2_DoubleDunk_v5.gif) |
| ALE/Galaxian-v5；状态 (210, 160, 3)，6 个离散动作 | [PPO2](https://github.com/scchy/RL/blob/main/src/test/test_ppo_atari.py) | ![PPO2 Galaxian](pic/PPO2_Galaxian_v5.gif) |
| Walker2d-v4；状态 (17,)，动作 (6,)，连续 [-1.0, 1.0] | [CQL](https://github.com/scchy/RL/blob/main/src/test/test_cql.py) | ![CQL Walker2d](pic/CQL_Walk2d-v4.gif) |

## 兼容性验证

[历史权重加载与推理测试](https://github.com/scchy/RL/blob/main/tests/test_historical_checkpoints.py)覆盖 MLP、CNN、共享 CNN 及多种 Agent 加载路径。

机器可读的[检查点清单](https://github.com/scchy/RL/blob/main/src/test/checkpoints.json)记录全部 23 组结果的实验入口、网络参数、预处理、种子和权重哈希。目前 19 组权重可用，共校验 32 个文件；CartPole、MountainCar、Acrobot 和 SAC Reacher 的缺失原因已显式记录。清单完整性由 `pytest tests/test_checkpoint_manifest.py` 验证，不代表这些项目已经完成真实环境 rollout。
