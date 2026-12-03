from argparse import Namespace

import gymnasium as gym
import numpy as np
import torch

from RLAlgo.A2C import SEA2CER
from RLAlgo.DDPG import DDPG
from RLAlgo.PPO import PPO
from RLAlgo.PPO2 import PPO2
from RLAlgo.SAC import SAC
from RLAlgo.SoftQ import SQL
from RLAlgo.TD3 import TD3
from RLAlgo.TRPO import TRPO
from RLAlgo.batchRL.cql import CQL_H_SAC


def continuous_samples(batch_size=4, state_dim=3, action_dim=1):
    states = np.linspace(-0.5, 0.5, batch_size * state_dim, dtype=np.float32).reshape(
        batch_size, state_dim
    )
    return [
        (
            states[index],
            np.zeros(action_dim, dtype=np.float32),
            1.0,
            states[index] + 0.1,
            index == batch_size - 1,
        )
        for index in range(batch_size)
    ]


def assert_finite_actor(agent):
    assert all(torch.isfinite(parameter).all() for parameter in agent.actor.parameters())


def test_ddpg_update_and_policy():
    agent = DDPG(3, [8], [8], 1, 1e-3, 1e-3, 0.99, {}, torch.device("cpu"))
    agent.update(continuous_samples())

    assert_finite_actor(agent)
    assert agent.policy(np.zeros(3, dtype=np.float32)).shape == (1,)


def test_td3_delayed_update_and_policy():
    agent = TD3(
        3,
        [8],
        [8],
        1,
        1e-3,
        1e-3,
        0.99,
        {"CNN_env_flag": False, "delay_freq": 1},
        torch.device("cpu"),
    )
    samples = continuous_samples()
    agent.update(samples)
    agent.update(samples)

    assert_finite_actor(agent)
    assert agent.policy(np.zeros(3, dtype=np.float32)).shape == (1,)


def test_sac_and_soft_q_updates():
    samples = continuous_samples()
    sac = SAC(
        3,
        [8],
        [8],
        1,
        1e-3,
        1e-3,
        1e-3,
        0.99,
        {"target_entropy": -1},
        torch.device("cpu"),
    )
    soft_q = SQL(3, [8], [8], 1, 1e-3, 1e-3, 0.99, {}, torch.device("cpu"))

    sac.update(samples)
    soft_q.update(samples)

    assert_finite_actor(sac)
    assert_finite_actor(soft_q)


def test_ppo_update_uses_aligned_advantage_and_log_probabilities():
    agent = PPO(
        3,
        [8],
        [8],
        1,
        1e-3,
        1e-3,
        0.99,
        {
            "lmbda": 0.95,
            "k_epochs": 1,
            "eps": 0.2,
            "sgd_batch_size": 4,
            "minibatch_size": 3,
            "dist_type": "normal",
        },
        torch.device("cpu"),
    )

    assert agent.update(continuous_samples()) is True
    assert_finite_actor(agent)


def test_ppo2_vectorized_update():
    agent = PPO2(
        3,
        [8],
        [8],
        1,
        1e-3,
        1e-3,
        0.99,
        {
            "lmbda": 0.95,
            "k_epochs": 1,
            "eps": 0.2,
            "sgd_batch_size": 2,
            "minibatch_size": 2,
            "dist_type": "normal",
        },
        torch.device("cpu"),
    )
    samples = []
    for sample in continuous_samples():
        state, action, reward, next_state, done = sample
        samples.append(
            (
                state[np.newaxis, :],
                action[np.newaxis, :],
                np.array([reward], dtype=np.float32),
                next_state[np.newaxis, :],
                np.array([done]),
            )
        )

    assert agent.update(samples) is True
    assert_finite_actor(agent)


def test_a2c_update():
    agent = SEA2CER(
        3,
        2,
        [8],
        [8],
        [8],
        1e-3,
        0.99,
        {"k_epochs": 1, "minibatch_size": 4, "max_grad_norm": 1.0},
        torch.device("cpu"),
    )
    samples = [
        ([0.0, 0.0, 0.0], 0, 1.0, [0.1, 0.0, 0.0], False, -0.2, 1.0),
        ([0.1, 0.0, 0.0], 1, 1.0, [0.2, 0.0, 0.0], False, -0.3, 1.5),
        ([0.2, 0.0, 0.0], 0, 1.0, [0.3, 0.0, 0.0], False, -0.1, 1.2),
        ([0.3, 0.0, 0.0], 1, 0.0, [0.4, 0.0, 0.0], True, -0.2, 0.0),
    ]

    agent.update(samples)

    assert all(torch.isfinite(parameter).all() for parameter in agent.actor_critic.parameters())


def test_trpo_update_and_policy():
    cfg = Namespace(
        hidden_dim=8,
        critic_lr=1e-3,
        gamma=0.99,
        kl_constraint=1e-4,
        alpha=0.5,
        device=torch.device("cpu"),
    )
    env = gym.make("CartPole-v1")
    agent = TRPO(cfg, env.observation_space, env.action_space)
    samples = [
        ([0.0, 0.0, 0.0, 0.0], 0, 1.0, [0.1, 0.0, 0.0, 0.0], False),
        ([0.1, 0.0, 0.0, 0.0], 1, 0.0, [0.2, 0.0, 0.0, 0.0], True),
    ]

    agent.update(samples)

    assert_finite_actor(agent)
    assert agent.policy(np.zeros(4, dtype=np.float32)) in (0, 1)
    env.close()


def test_cql_update_with_default_alpha_learning_rate():
    agent = CQL_H_SAC(
        state_dim=3,
        actor_hidden_layers_dim=[8],
        critic_lr=1e-3,
        action_dim=1,
        critic_hidden_layers_dim=[8],
        actor_lr=1e-3,
        gamma=0.99,
        CQL_kwargs={"target_entropy": -1, "num_random": 2},
        device=torch.device("cpu"),
    )
    states, actions, rewards, next_states, dones = zip(*continuous_samples())
    batch = (
        torch.as_tensor(np.stack(states), dtype=torch.float32),
        torch.as_tensor(np.stack(actions), dtype=torch.float32),
        torch.as_tensor(np.stack(rewards), dtype=torch.float32).view(-1, 1),
        torch.as_tensor(np.stack(next_states), dtype=torch.float32),
        torch.as_tensor(np.stack(dones), dtype=torch.float32).view(-1, 1),
    )

    result = agent.update(batch)

    assert np.isfinite(result)
    assert_finite_actor(agent)
