import random
from collections import deque
from typing import Any, List, Sequence

import numpy as np


class ReplayBuffer:
    """A bounded transition buffer with uniform sampling."""

    def __init__(self, capacity: int, np_save: bool = False) -> None:
        if not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.np_save = np_save

    def add(self, state: Any, action: Any, reward: Any, next_state: Any, done: Any) -> None:
        transition = (state, action, reward, next_state, done)
        if self.np_save:
            transition = tuple(np.array(item) for item in transition)
        self.buffer.append(transition)

    def add_more(self, *args: Any) -> None:
        self.buffer.append(args)

    def clear(self) -> None:
        self.buffer.clear()

    def __len__(self) -> int:
        return len(self.buffer)

    def __iter__(self):
        return iter(self.buffer)

    def sample(self, batch_size: int) -> List[Sequence[Any]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        if batch_size > len(self.buffer):
            raise ValueError(
                f"cannot sample {batch_size} transitions from a buffer of size {len(self.buffer)}"
            )
        return random.sample(self.buffer, batch_size)


class RolloutReplayBuffer(ReplayBuffer):
    """Store trajectory chunks and sample transitions by discounted-return weights."""

    def __init__(
        self,
        capacity: int,
        step_chunk_size: int,
        np_save: bool = False,
        gamma: float = 0.99,
        T: float = 1.2,
        weight_sample: bool = True,
    ) -> None:
        super().__init__(capacity, np_save)
        if step_chunk_size <= 0:
            raise ValueError("step_chunk_size must be greater than 0")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        if T <= 0:
            raise ValueError("T must be greater than 0")
        self.one_traj = []
        self.traj_weight = deque(maxlen=capacity)
        self.step_chunk_size = step_chunk_size
        self.gamma = gamma
        self.T = T
        self.weight_sample = weight_sample

    def add_more(self, *args: Any) -> None:
        self.one_traj.append([*args, 0])
        if len(self.one_traj) == self.step_chunk_size or args[4]:
            self.trajectory_advantage()
            self.buffer.append(self.one_traj)
            self.one_traj = []

    def clear(self) -> None:
        super().clear()
        self.traj_weight.clear()
        self.one_traj = []

    def __len__(self) -> int:
        return sum(len(trajectory) for trajectory in self.buffer)

    def sample(self, batch_size: int, replace: bool = True) -> List[Sequence[Any]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        transitions = []
        weights = []
        for trajectory, weight in zip(self.buffer, self.traj_weight):
            transitions.extend(trajectory)
            weights.extend([weight] * len(trajectory))
        if not transitions:
            raise ValueError("cannot sample from an empty buffer")
        if not replace and batch_size > len(transitions):
            raise ValueError("batch_size exceeds the number of stored transitions")

        probabilities = self.softmax_w(weights)
        indices = np.random.choice(
            len(transitions), size=batch_size, replace=replace, p=probabilities
        )
        return [transitions[index] for index in indices]

    def softmax_w(self, weights: Sequence[float]) -> np.ndarray:
        values = np.asarray(weights, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError("weights must be a non-empty, finite one-dimensional sequence")
        scaled = values / self.T
        exponentials = np.exp(scaled - scaled.max())
        return exponentials / exponentials.sum()

    def trajectory_advantage(self) -> float:
        discounted_return = 0.0
        for transition in reversed(self.one_traj):
            discounted_return = transition[2] + self.gamma * discounted_return * (
                1 - int(transition[4])
            )
            transition[-1] = discounted_return
        self.traj_weight.append(discounted_return if self.weight_sample else 1.0)
        return discounted_return


replayBuffer = ReplayBuffer
rolloutReplayBuffer = RolloutReplayBuffer
