from .config import Config, all_seed
from .memory import ReplayBuffer, RolloutReplayBuffer
from .state_util import (
    Pendulum_dis_to_con,
    gym_env_desc,
    make_atari_env,
    make_env,
    make_envpool_atria,
    save_env,
)
from .trainer import (
    play,
    ppo2_play,
    ppo2_train,
    random_play,
    train_off_policy,
    train_on_policy,
)

def __getattr__(name):
    if name == "spSyncVectorEnv":
        from .env_wrapper import spSyncVectorEnv

        return spSyncVectorEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Config",
    "ReplayBuffer",
    "RolloutReplayBuffer",
    "Pendulum_dis_to_con",
    "all_seed",
    "gym_env_desc",
    "make_atari_env",
    "make_env",
    "make_envpool_atria",
    "play",
    "ppo2_play",
    "ppo2_train",
    "random_play",
    "save_env",
    "spSyncVectorEnv",
    "train_off_policy",
    "train_on_policy",
]
