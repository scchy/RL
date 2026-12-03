import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Normal

from RLAlgo._base_net import SACPolicyNet, TD3CNNPolicyNet, VANet


def test_dueling_network_centers_advantage_per_state():
    torch.manual_seed(0)
    network = VANet(state_dim=4, hidden_layers_dim=[8, 8], action_dim=3)
    states = torch.randn(5, 4)

    q_values = network(states)
    state_values = network.v_header(
        network.features[1]["linear_active"](
            network.features[1]["linear"](
                network.features[0]["linear_active"](
                    network.features[0]["linear"](states)
                )
            )
        )
    )
    advantages = q_values - state_values

    assert q_values.shape == (5, 3)
    assert torch.allclose(advantages.mean(dim=1), torch.zeros(5), atol=1e-6)


def test_sac_tanh_log_probability_matches_change_of_variables():
    torch.manual_seed(0)
    network = SACPolicyNet(3, [8], 2)
    states = torch.randn(4, 3)
    features = network.get_feature(states)
    distribution = Normal(
        network.fc_mu(features),
        torch.nn.functional.softplus(network.fc_std(features).clip(-100, 650)) + 3e-5,
    )
    torch.manual_seed(7)
    sample = distribution.rsample()
    expected_log_prob = (
        distribution.log_prob(sample) - torch.log(1 - torch.tanh(sample).pow(2) + 1e-7)
    ).sum(dim=1, keepdim=True)

    torch.manual_seed(7)
    actions, log_prob = network(states)

    assert torch.allclose(log_prob, expected_log_prob, atol=1e-5)
    assert torch.all(actions.abs() <= 1)


def test_td3_cnn_uses_environment_action_bounds_without_swapping_them():
    class ActionEnv:
        action_space = gym.spaces.Box(
            low=np.array([-2.0, 0.0], dtype=np.float32),
            high=np.array([2.0, 4.0], dtype=np.float32),
        )

    network = TD3CNNPolicyNet(84, [32], 2, action_bound=ActionEnv())

    assert torch.equal(network.action_low, torch.tensor([-2.0, 0.0]))
    assert torch.equal(network.action_high, torch.tensor([2.0, 4.0]))
