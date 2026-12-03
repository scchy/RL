from pathlib import Path

import numpy as np
import torch

from RLAlgo._base_net import (
    DDPGPolicyNet,
    PPOPolicyBetaNet,
    PPOPolicyCNN,
    QNet,
    SACPolicyNet,
    TD3CNNPolicyNet,
)
from RLAlgo.DQN import DQN
from RLAlgo.PPO2 import PPO2
from RLAlgo.TD3 import TD3
from RLAlgo.batchRL.cql import CQL_H_SAC


CHECKPOINT_ROOT = Path(__file__).parents[1] / "src" / "test" / "test_models"


def load_weights(relative_path):
    return torch.load(CHECKPOINT_ROOT / relative_path, map_location="cpu", weights_only=True)


def assert_finite(values):
    assert np.isfinite(np.asarray(values)).all()


@torch.no_grad()
def test_dqn_lunarlander_mlp_checkpoint_forward():
    network = QNet(8, [128, 64], 4)
    network.load_state_dict(load_weights("dqn_LunarLander-v2_1.ckpt"))

    output = network(torch.zeros(1, 8))

    assert output.shape == (1, 4)
    assert torch.isfinite(output).all()


@torch.no_grad()
def test_ddpg_bipedalwalker_checkpoint_forward():
    network = DDPGPolicyNet(24, [128, 64], 4)
    network.load_state_dict(load_weights("DDPG_BipedalWalker-v3_test_actor-0.ckpt"))

    action = network(torch.zeros(1, 24))

    assert action.shape == (1, 4)
    assert_finite(action.numpy())


def test_td3_inverted_pendulum_agent_load_and_policy():
    agent = TD3(
        4,
        [200, 200],
        [200, 200],
        1,
        1e-4,
        3e-4,
        0.99,
        {"CNN_env_flag": False},
        torch.device("cpu"),
    )
    agent.load_model(CHECKPOINT_ROOT / "TD3_InvertedPendulum-v4_test1.ckpt")
    agent.eval()

    action = agent.policy(np.zeros(4, dtype=np.float32))

    assert action.shape == (1,)
    assert_finite(action)


@torch.no_grad()
def test_sac_pendulum_checkpoint_forward():
    network = SACPolicyNet(3, [128, 64], 1)
    network.load_state_dict(load_weights("SAC_Pendulum-v1.ckpt"))

    action, log_probability = network(torch.zeros(1, 3))

    assert action.shape == (1, 1)
    assert torch.isfinite(action).all()
    assert torch.isfinite(log_probability).all()


@torch.no_grad()
def test_ppo_halfcheetah_checkpoint_forward():
    network = PPOPolicyBetaNet(17, [256, 256], 6)
    network.load_state_dict(load_weights("PPO_HalfCheetah-v4_test1/PPO_actor.ckpt"))

    mean_action = network.mean(torch.zeros(1, 17))

    assert mean_action.shape == (1, 6)
    assert torch.isfinite(mean_action).all()


def test_ppo2_hopper_agent_load_and_policy():
    agent = PPO2(
        11,
        [256, 256, 256],
        [256, 256, 256],
        3,
        1.5e-4,
        5.5e-4,
        0.99,
        {"lmbda": 0.9, "eps": 0.25, "k_epochs": 1, "dist_type": "beta"},
        torch.device("cpu"),
    )
    agent.load_model(CHECKPOINT_ROOT / "PPO2_Hopper-v4_beta")
    agent.eval()

    action = agent.policy(np.zeros(11, dtype=np.float32))

    assert action.reshape(-1).shape == (3,)
    assert_finite(action)


def test_cql_walker_agent_load_and_policy():
    agent = CQL_H_SAC(
        17,
        [256, 256, 256],
        1e-3,
        6,
        [256, 256, 256],
        1e-3,
        0.99,
        {"target_entropy": -6, "bc_flag": True, "norm_obs": True},
        torch.device("cpu"),
        alpha_lr=1e-3,
    )
    agent.load_model(CHECKPOINT_ROOT / "CQL-Walker2d-v4-expert-BC")
    agent.eval()

    action = agent.policy(np.zeros(17, dtype=np.float32))

    assert action.shape == (6,)
    assert_finite(action)


def test_dqn_demonattack_cnn_agent_load_and_policy():
    agent = DQN(84, [200, 200], 6, 1.5e-4, 0.99, dqn_type="DoubleDQN-CNN")
    agent.load_model(CHECKPOINT_ROOT / "dqn_DemonAttack-v5-new_1")
    agent.eval()

    action = agent.policy(np.zeros((4, 84, 84), dtype=np.float32))

    assert action in range(6)


@torch.no_grad()
def test_td3_carracing_cnn_checkpoint_forward():
    network = TD3CNNPolicyNet(84, [128], 3, state_feature_share=True)
    network.load_state_dict(load_weights("TD3_CarRacing-v2_test2-2/TD3_actor.ckpt"))

    action = network(torch.zeros(1, 4, 84, 84))

    assert action.shape == (1, 3)
    assert torch.isfinite(action).all()


@torch.no_grad()
def test_ppo2_airraid_cnn_checkpoint_forward():
    network = PPOPolicyCNN(84, [200], 6, continue_action_flag=False)
    network.load_state_dict(load_weights("PPO2_ALE-AirRaid-v5-2/PPO_actor.ckpt"))

    distribution = network.get_dist(torch.zeros(1, 4, 84, 84))

    assert distribution.logits.shape == (1, 6)
    assert torch.isfinite(distribution.logits).all()


def test_ppo2_breakout_shared_cnn_agent_load_and_policy():
    agent = PPO2(
        84,
        [256],
        [128],
        4,
        1.5e-4,
        1.5e-4,
        0.99,
        {
            "lmbda": 0.95,
            "eps": 0.2,
            "k_epochs": 1,
            "share_cnn_flag": True,
            "grey_flag": True,
            "continue_action_flag": False,
        },
        torch.device("cpu"),
    )
    agent.load_model(CHECKPOINT_ROOT / "PPO2_ALE-Breakout-v5-2")
    agent.eval()

    action = agent.policy(np.zeros((4, 84, 84), dtype=np.float32))

    assert_finite(action)
