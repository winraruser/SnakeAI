from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ppo import PPOAgent, PPOConfig, RolloutBuffer
from snake_env import SnakeEnv
from snake_visualizer import SnakeVisualizer


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO snake agent.")
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--total-steps", type=int, default=300_000)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--render", action="store_true", help="Render training visualizer")
    parser.add_argument("--render-fps", type=int, default=30)
    return parser.parse_args()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    args = parse_args()
    set_seed(args.seed)

    env = SnakeEnv(grid_size=args.grid_size, seed=args.seed)
    cfg = PPOConfig()
    agent = PPOAgent(
        obs_dim=env.observation_dim,
        act_dim=env.ACTION_SPACE,
        config=cfg,
        device=args.device,
    )

    obs = env.reset()
    buffer = RolloutBuffer()
    visualizer = SnakeVisualizer(grid_size=args.grid_size) if args.render else None

    episode_reward = 0.0
    episode_len = 0
    episode_count = 0
    best_length = 0

    updates = args.total_steps // args.rollout_steps
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    loss = 0.0
    try:
        for update_idx in range(1, updates + 1):
            for _ in range(args.rollout_steps):
                action, logp, value = agent.act(obs)
                res = env.step(action)

                buffer.add(obs, action, logp, res.reward, res.done, value)
                obs = res.observation
                episode_reward += res.reward
                episode_len += 1
                global_step += 1

                if visualizer is not None:
                    visualizer.render(
                        snake=env.snake,
                        food=env.food,
                        stats={
                            "update": update_idx,
                            "global_step": global_step,
                            "episode_count": episode_count,
                            "length": len(env.snake),
                            "best_length": best_length,
                            "loss": loss,
                            "episode_reward": episode_reward,
                            "max_cells": env.max_cells,
                        },
                        fps_limit=args.render_fps,
                    )

                if res.done:
                    episode_count += 1
                    best_length = max(best_length, res.info.get("length", 0))
                    obs = env.reset()
                    episode_reward = 0.0
                    episode_len = 0

            with torch.no_grad():
                _, _, next_value = agent.act(obs)

            loss = agent.update(buffer, next_value)
            buffer.clear()

            if update_idx % 5 == 0:
                print(
                    f"update={update_idx}/{updates} "
                    f"steps={global_step} episodes={episode_count} "
                    f"best_len={best_length} loss={loss:.4f}"
                )

            if update_idx % args.save_every == 0:
                ckpt = save_dir / f"ppo_snake_u{update_idx}.pt"
                agent.save(str(ckpt))
                print(f"saved checkpoint: {ckpt}")
    finally:
        if visualizer is not None:
            visualizer.close()

    final_path = save_dir / "ppo_snake_final.pt"
    agent.save(str(final_path))
    print(f"training complete. final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
