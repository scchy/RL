import copy
import os
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
from torch import nn, optim

from ._base_net import CNNQNet, QNet, VANet


class DQN:
    """Deep Q-Network with optional Double and Dueling variants."""

    def __init__(
        self,
        state_dim: int,
        hidden_layers_dim: List[int],
        action_dim: int,
        learning_rate: float,
        gamma: float,
        epsilon: float = 0.05,
        target_update_freq: int = 1,
        device: Union[str, torch.device] = "cpu",
        dqn_type: str = "DQN",
        epsilon_start: Optional[float] = None,
        epsilon_decay_steps: Optional[int] = None,
    ) -> None:
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")
        if epsilon_start is not None:
            if not 0 <= epsilon_start <= 1:
                raise ValueError("epsilon_start must be between 0 and 1")
            if epsilon_decay_steps is None or epsilon_decay_steps <= 0:
                raise ValueError("epsilon_decay_steps must be positive when epsilon_start is set")
        if target_update_freq <= 0:
            raise ValueError("target_update_freq must be greater than 0")

        self.action_dim = action_dim
        self.device = torch.device(device)
        self.dqn_type = dqn_type
        variant = dqn_type.lower()
        network_cls = QNet
        if "duelingdqn" in variant:
            network_cls = VANet
        elif "cnn" in variant:
            network_cls = CNNQNet
        self.q = network_cls(state_dim, hidden_layers_dim, action_dim).to(self.device)
        self.target_q = copy.deepcopy(self.q).to(self.device)

        self.cost_func = nn.MSELoss()
        self.learning_rate = learning_rate
        self.opt = optim.Adam(self.q.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon
        self.epsilon_decay_steps = epsilon_decay_steps
        self.epsilon_range = epsilon_start - epsilon if epsilon_start is not None else None
        self.target_update_freq = target_update_freq
        self.count = 1
        self.training = True
        self.train()

    def train(self) -> None:
        self.training = True
        self.q.train()
        self.target_q.eval()

    def eval(self) -> None:
        self.training = False
        self.q.eval()
        self.target_q.eval()

    def _epsilon_update(self) -> float:
        progress = min(self.count / self.epsilon_decay_steps, 1.0)
        return self.epsilon_start - progress * self.epsilon_range

    @torch.no_grad()
    def policy(self, state) -> int:
        if self.training and self.epsilon_range is not None:
            self.epsilon = self._epsilon_update()
        if self.training and np.random.random() < self.epsilon:
            return int(np.random.randint(self.action_dim))

        state_tensor = torch.as_tensor(
            np.asarray(state), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        return int(self.q(state_tensor).argmax(dim=1).item())

    def update(self, samples: Sequence[Sequence]) -> float:
        if not samples:
            raise ValueError("samples must not be empty")
        self.count += 1
        states, actions, rewards, next_states, dones = zip(*samples)
        states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.asarray(actions), dtype=torch.long, device=self.device).view(-1, 1)
        rewards = torch.as_tensor(np.asarray(rewards), dtype=torch.float32, device=self.device).view(-1, 1)
        next_states = torch.as_tensor(
            np.asarray(next_states), dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(np.asarray(dones), dtype=torch.float32, device=self.device).view(-1, 1)

        q_sa = self.q(states).gather(1, actions)
        with torch.no_grad():
            target_next_q = self.target_q(next_states)
            if "doubledqn" in self.dqn_type.lower():
                next_actions = self.q(next_states).argmax(dim=1, keepdim=True)
                max_next_q = target_next_q.gather(1, next_actions)
            else:
                max_next_q = target_next_q.max(dim=1, keepdim=True).values
            q_target = rewards + self.gamma * max_next_q * (1 - dones)

        loss = self.cost_func(q_sa, q_target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        if self.count % self.target_update_freq == 0:
            self.target_q.load_state_dict(self.q.state_dict())
        return float(loss.detach().cpu())

    def save_model(self, file_path: Union[str, os.PathLike]) -> None:
        output_dir = Path(file_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = output_dir / "q_net.ckpt"
        temporary = output_dir / ".q_net.ckpt.tmp"
        torch.save(self.q.state_dict(), temporary)
        os.replace(temporary, checkpoint)

    def load_model(self, file_path: Union[str, os.PathLike]) -> None:
        checkpoint = Path(file_path) / "q_net.ckpt"
        state_dict = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.q.load_state_dict(state_dict)
        self.target_q.load_state_dict(state_dict)
        self.q.to(self.device)
        self.target_q.to(self.device)
