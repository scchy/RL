import argparse
from pathlib import Path

import gymnasium as gym

from RLAlgo.DQN import DQN
from RLUtils import Config, play, train_off_policy


def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN on a discrete Gymnasium environment.")
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--buffer-size", type=int, default=10000)
    parser.add_argument("--off-minimal-size", type=int, default=1000)
    parser.add_argument("--sample-size", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/dqn_cartpole"))
    parser.add_argument("--wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    env = gym.make(args.env)
    cfg = Config(
        env,
        save_path=args.output,
        device=args.device,
        seed=args.seed,
        hidden_layers_dim=[128, 128],
        learning_rate=1e-3,
        gamma=0.99,
        epsilon=0.05,
        target_update_freq=10,
        num_episode=args.episodes,
        max_episode_steps=args.max_steps,
        off_buffer_size=args.buffer_size,
        off_minimal_size=args.off_minimal_size,
        sample_size=args.sample_size,
        epsilon_start=1.0,
        epsilon_decay_steps=5000,
    )
    agent = DQN(
        state_dim=cfg.state_dim,
        hidden_layers_dim=cfg.hidden_layers_dim,
        action_dim=cfg.action_dim,
        learning_rate=cfg.learning_rate,
        gamma=cfg.gamma,
        epsilon=cfg.epsilon,
        target_update_freq=cfg.target_update_freq,
        device=cfg.device,
        dqn_type="DoubleDQN",
        epsilon_start=cfg.epsilon_start,
        epsilon_decay_steps=cfg.epsilon_decay_steps,
    )
    train_off_policy(env, agent, cfg, wandb_flag=args.wandb)
    agent.save_model(args.output)

    if args.eval_episodes:
        eval_env = gym.make(args.env)
        try:
            play(
                eval_env,
                agent,
                cfg,
                episode_count=args.eval_episodes,
                render=False,
            )
        finally:
            eval_env.close()


if __name__ == "__main__":
    main()
