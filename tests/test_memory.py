import numpy as np
import pytest

from RLUtils.memory import ReplayBuffer, RolloutReplayBuffer


def test_replay_buffer_capacity_sampling_and_validation():
    buffer = ReplayBuffer(capacity=2)
    buffer.add(0, 0, 0.0, 1, False)
    buffer.add(1, 1, 1.0, 2, False)
    buffer.add(2, 0, 2.0, 3, True)

    assert len(buffer) == 2
    assert buffer.buffer[0][0] == 1
    assert len(buffer.sample(2)) == 2
    with pytest.raises(ValueError, match="cannot sample"):
        buffer.sample(3)
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(0)


def test_replay_buffer_can_store_numpy_transitions():
    buffer = ReplayBuffer(capacity=2, np_save=True)
    buffer.add([0, 1], 1, 2.0, [1, 2], False)

    assert all(isinstance(item, np.ndarray) for item in buffer.buffer[0])


def test_rollout_weights_evict_in_lockstep_with_trajectories():
    buffer = RolloutReplayBuffer(capacity=2, step_chunk_size=4)
    for reward in (1.0, 2.0, 3.0):
        buffer.add_more(reward, 0, reward, reward + 1, True, 0.0)

    assert len(buffer.buffer) == 2
    assert list(buffer.traj_weight) == [2.0, 3.0]
    assert buffer.sample(4)


def test_rollout_computes_discounted_returns_and_stable_probabilities():
    buffer = RolloutReplayBuffer(capacity=2, step_chunk_size=4, gamma=0.9)
    buffer.add_more(0, 0, 1.0, 1, False, 0.0)
    buffer.add_more(1, 0, 2.0, 2, True, 0.0)

    trajectory = buffer.buffer[0]
    assert trajectory[0][-1] == pytest.approx(2.8)
    assert trajectory[1][-1] == pytest.approx(2.0)
    probabilities = buffer.softmax_w([10000.0, 10001.0])
    assert probabilities.sum() == pytest.approx(1.0)
    assert np.isfinite(probabilities).all()
