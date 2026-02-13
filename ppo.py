from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


def mlp(in_dim: int, out_dim: int, hidden_sizes: List[int], activation=nn.Tanh) -> nn.Sequential:
    layers: List[nn.Module] = []
    prev = in_dim
    for size in hidden_sizes:
        layers.extend([nn.Linear(prev, size), activation()])
        prev = size
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: List[int]):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, hidden_sizes)
        self.critic = mlp(obs_dim, 1, hidden_sizes)

    def step(self, obs: torch.Tensor):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        value = self.critic(obs).squeeze(-1)
        return action, logp, value

    def evaluate_actions(self, obs: torch.Tensor, action: torch.Tensor):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.critic(obs).squeeze(-1)
        return logp, entropy, value


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    lr: float = 3e-4
    train_epochs: int = 10
    minibatch_size: int = 128
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5


class RolloutBuffer:
    def __init__(self):
        self.obs: List[np.ndarray] = []
        self.actions: List[int] = []
        self.logps: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[float] = []
        self.values: List[float] = []

    def add(self, obs, action, logp, reward, done, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.logps.append(logp)
        self.rewards.append(reward)
        self.dones.append(float(done))
        self.values.append(value)

    def clear(self):
        self.__init__()


class PPOAgent:
    def __init__(self, obs_dim: int, act_dim: int, config: PPOConfig, device: str = "cpu"):
        self.config = config
        self.device = torch.device(device)
        self.model = ActorCritic(obs_dim, act_dim, hidden_sizes=[256, 256]).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.lr)

    @torch.no_grad()
    def act(self, obs: np.ndarray):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, logp, value = self.model.step(obs_t)
        return (
            int(action.item()),
            float(logp.item()),
            float(value.item()),
        )

    def _compute_gae(self, rewards, values, dones, next_value):
        adv = np.zeros_like(rewards, dtype=np.float32)
        last_adv = 0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[t]
            next_val = next_value if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + self.config.gamma * next_val * nonterminal - values[t]
            last_adv = delta + self.config.gamma * self.config.gae_lambda * nonterminal * last_adv
            adv[t] = last_adv
        returns = adv + values
        return adv, returns

    def update(self, buffer: RolloutBuffer, next_value: float):
        obs = np.asarray(buffer.obs, dtype=np.float32)
        actions = np.asarray(buffer.actions, dtype=np.int64)
        old_logps = np.asarray(buffer.logps, dtype=np.float32)
        rewards = np.asarray(buffer.rewards, dtype=np.float32)
        dones = np.asarray(buffer.dones, dtype=np.float32)
        values = np.asarray(buffer.values, dtype=np.float32)

        adv, rets = self._compute_gae(rewards, values, dones, next_value)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        old_logps_t = torch.as_tensor(old_logps, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        rets_t = torch.as_tensor(rets, dtype=torch.float32, device=self.device)

        n = obs_t.shape[0]
        idx = np.arange(n)
        losses = []

        for _ in range(self.config.train_epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.config.minibatch_size):
                mb_idx = idx[start : start + self.config.minibatch_size]

                mb_obs = obs_t[mb_idx]
                mb_actions = actions_t[mb_idx]
                mb_old_logps = old_logps_t[mb_idx]
                mb_adv = adv_t[mb_idx]
                mb_rets = rets_t[mb_idx]

                logp, entropy, value = self.model.evaluate_actions(mb_obs, mb_actions)
                ratio = torch.exp(logp - mb_old_logps)

                unclipped = ratio * mb_adv
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_ratio,
                    1.0 + self.config.clip_ratio,
                ) * mb_adv
                actor_loss = -torch.min(unclipped, clipped).mean()

                value_loss = ((mb_rets - value) ** 2).mean()
                entropy_loss = entropy.mean()

                loss = (
                    actor_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                losses.append(float(loss.item()))

        return float(np.mean(losses)) if losses else 0.0

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
