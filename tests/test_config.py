import os

import gymnasium as gym
import pytest
import torch

from RLUtils.config import Config, all_seed


def test_config_infers_spaces_and_copies_network_defaults():
    env = gym.make("CartPole-v1")
    first = Config(env, device="cpu")
    second = Config(env, device="cpu")
    first.hidden_layers_dim.append(32)

    assert first.state_dim == 4
    assert first.action_dim == 2
    assert first.save_path == "runs/latest"
    assert second.hidden_layers_dim == [10, 10]
    assert first.to_dict() is not first.__dict__
    env.close()


def test_config_supports_continuous_action_discretization():
    env = gym.make("Pendulum-v1")
    cfg = Config(env, split_action_flag=True, action_dim=11, device="cpu")

    assert cfg.state_dim == 3
    assert cfg.action_dim == 11
    env.close()


def test_config_rejects_invalid_values():
    env = gym.make("CartPole-v1")
    with pytest.raises(ValueError, match="gamma"):
        Config(env, gamma=1.1, device="cpu")
    with pytest.raises(ValueError, match="hidden_layers_dim"):
        Config(env, hidden_layers_dim=[], device="cpu")
    with pytest.raises(ValueError, match="sample_size"):
        Config(env, off_buffer_size=8, sample_size=16, device="cpu")
    env.close()


def test_all_seed_reproduces_torch_and_numpy_randomness():
    all_seed(123)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] in {":4096:8", ":16:8"}
    torch_value = torch.rand(1)
    import numpy as np

    numpy_value = np.random.rand()
    all_seed(123)

    assert torch.equal(torch.rand(1), torch_value)
    assert np.random.rand() == numpy_value
    with pytest.raises(ValueError, match="seed"):
        all_seed(-1)
