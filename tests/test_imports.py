import os
import subprocess
import sys
from pathlib import Path


def test_core_imports_do_not_require_optional_packages():
    script = """
import sys
for package in ('matplotlib', 'matplotlib.pyplot', 'torchvision', 'numba', 'envpool', 'pynvml', 'wandb'):
    sys.modules[package] = None
from RLAlgo import A2C, DDPG, DQN, PPO, PPO2, SAC, SoftQ, SoftQNew, TD3, TRPO
from RLAlgo.batchRL.cql import CQL_H_SAC
from RLUtils import Config, ReplayBuffer, train_off_policy
"""
    project_root = Path(__file__).parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root / "src")

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
