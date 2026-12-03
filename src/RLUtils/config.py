import os
import random
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch


def all_seed(seed: int = 6666, deterministic: bool = True) -> int:
    """Seed Python, NumPy and PyTorch and return the seed."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    return seed


class Config:
    """Runtime configuration with the dynamic attributes used by legacy examples."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(
        self,
        env: Any,
        save_path: Union[str, os.PathLike] = "runs/latest",
        split_action_flag: bool = False,
        action_dim: int = 20,
        hidden_layers_dim: Optional[Sequence[int]] = None,
        actor_hidden_layers_dim: Optional[Sequence[int]] = None,
        critic_hidden_layers_dim: Optional[Sequence[int]] = None,
        learning_rate: float = 2e-3,
        actor_lr: float = 3e-5,
        critic_lr: float = 5e-4,
        gamma: float = 0.95,
        epsilon: float = 0.01,
        target_update_freq: int = 3,
        num_episode: int = 100,
        max_episode_rewards: float = 260 * 100000,
        max_episode_steps: int = 260,
        render: bool = False,
        off_buffer_size: int = 2048,
        off_minimal_size: int = 1024,
        sample_size: int = 128,
        seed: int = 42,
        device: Optional[Union[str, torch.device]] = None,
        deterministic: bool = True,
        **kwargs: Any,
    ) -> None:
        self.hidden_layers_dim = (
            list(hidden_layers_dim) if hidden_layers_dim is not None else [10, 10]
        )
        self.actor_hidden_layers_dim = (
            list(actor_hidden_layers_dim) if actor_hidden_layers_dim is not None else [10, 10]
        )
        self.critic_hidden_layers_dim = (
            list(critic_hidden_layers_dim) if critic_hidden_layers_dim is not None else [10, 10]
        )
        self.learning_rate = learning_rate
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.target_update_freq = target_update_freq
        self.num_episode = num_episode
        self.render = render
        self.max_episode_rewards = max_episode_rewards
        self.max_episode_steps = max_episode_steps
        self.off_buffer_size = off_buffer_size
        self.off_minimal_size = (
            off_minimal_size
            if off_minimal_size <= off_buffer_size
            else max(off_buffer_size - 1, 0)
        )
        self.sample_size = sample_size
        self.save_path = os.fspath(save_path)
        self.seed = all_seed(seed, deterministic=deterministic)
        self.device = torch.device(device) if device is not None else self.__class__.device
        self.deterministic = deterministic

        self._validate()
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("device='cuda' was requested, but CUDA is not available")

        env = self._single_env(env)
        observation_shape = env.observation_space.shape
        if not observation_shape:
            raise ValueError("Config requires an observation space with a non-empty shape")
        self.state_dim = observation_shape[-1] if len(observation_shape) == 3 else observation_shape[0]

        self.action_dim = action_dim
        if hasattr(env.action_space, "n"):
            self.action_dim = int(env.action_space.n)
        elif not split_action_flag:
            if not env.action_space.shape:
                raise ValueError("Config requires an action space with a non-empty shape")
            self.action_dim = int(env.action_space.shape[0])

        for key, value in kwargs.items():
            setattr(self, key, value)

    def _validate(self) -> None:
        for name in (
            "hidden_layers_dim",
            "actor_hidden_layers_dim",
            "critic_hidden_layers_dim",
        ):
            layers = getattr(self, name)
            if not layers or any(not isinstance(dim, int) or dim <= 0 for dim in layers):
                raise ValueError(f"{name} must contain positive integers")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")
        for name in (
            "target_update_freq",
            "num_episode",
            "max_episode_steps",
            "off_buffer_size",
            "sample_size",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than 0")
        if self.off_minimal_size < 0:
            raise ValueError("off_minimal_size must be non-negative")
        if self.sample_size > self.off_buffer_size:
            raise ValueError("sample_size cannot exceed off_buffer_size")

    @staticmethod
    def _single_env(env: Any) -> Any:
        if hasattr(env, "num_envs") and hasattr(env, "env_fns"):
            return env.env_fns[0]()
        return env

    def to_dict(self) -> dict:
        """Return a copy suitable for experiment trackers."""
        return dict(self.__dict__)

    @property
    def save_dir(self) -> Path:
        return Path(self.save_path)
