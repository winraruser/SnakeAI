# SnakeAI (PPO Trainer + Live Visualizer)

This repository contains the **fundamental PPO learner** for Snake and now includes a simple live training visualizer.

## What is implemented
- A custom Snake environment in `snake_env.py`.
- A PPO implementation (actor-critic, GAE, clipped objective) in `ppo.py`.
- A training entrypoint in `train.py`.
- A live monitor-style visualizer in `snake_visualizer.py`.

The goal condition is included: when the snake fills the full grid, the episode ends with a success reward.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train (headless)
```bash
python train.py --grid-size 10 --total-steps 300000 --rollout-steps 2048
```

## Train with visualizer
```bash
python train.py --grid-size 10 --total-steps 300000 --rollout-steps 2048 --render --render-fps 30
```

The visualizer shows:
- Snake board with animated food pulse and color-gradient snake body
- A side panel for update/step/episode/loss/reward
- Fill-rate progress bars for current and best snake length

Checkpoints are saved in `checkpoints/`.
