import gymnasium as gym
import pytest
import torch

from RLAlgo.DQN import DQN
from RLAlgo._base_net import VANet
from RLUtils import Config, train_off_policy


def make_agent(**kwargs):
    return DQN(
        state_dim=4,
        hidden_layers_dim=[16, 16],
        action_dim=2,
        learning_rate=1e-3,
        gamma=0.99,
        target_update_freq=1,
        device="cpu",
        **kwargs,
    )


def test_dqn_update_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    agent = make_agent(dqn_type="duelingDQN")
    assert isinstance(agent.q, VANet)
    samples = [
        ([0.0, 0.0, 0.0, 0.0], 0, 1.0, [1.0, 0.0, 0.0, 0.0], False),
        ([1.0, 0.0, 0.0, 0.0], 1, 0.0, [0.0, 1.0, 0.0, 0.0], True),
    ]

    loss = agent.update(samples)
    assert loss >= 0
    agent.save_model(tmp_path)

    restored = make_agent(dqn_type="duelingDQN")
    restored.load_model(tmp_path)
    for expected, actual in zip(agent.q.parameters(), restored.q.parameters()):
        assert torch.equal(expected, actual)


def test_dqn_rejects_invalid_exploration_configuration():
    with pytest.raises(ValueError, match="epsilon_decay_steps"):
        make_agent(epsilon_start=0.9)


def test_cartpole_training_loop_runs_end_to_end():
    env = gym.make("CartPole-v1")
    cfg = Config(
        env,
        device="cpu",
        hidden_layers_dim=[16, 16],
        learning_rate=1e-3,
        num_episode=2,
        max_episode_steps=6,
        off_buffer_size=32,
        off_minimal_size=4,
        sample_size=4,
        test_ep_freq=1000,
    )
    agent = make_agent()

    trained = train_off_policy(env, agent, cfg, test_ep_freq=1000)

    assert trained is agent
    assert agent.count > 1
