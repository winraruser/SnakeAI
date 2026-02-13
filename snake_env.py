from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Deque, List, Tuple

import numpy as np


Coord = Tuple[int, int]


@dataclass
class StepResult:
    observation: np.ndarray
    reward: float
    done: bool
    info: dict


class SnakeEnv:
    """Minimal snake environment for RL.

    Actions are relative to current heading:
      0 -> keep heading
      1 -> turn left
      2 -> turn right
    """

    ACTION_SPACE = 3

    def __init__(self, grid_size: int = 10, seed: int | None = None):
        self.grid_size = grid_size
        self.max_cells = grid_size * grid_size
        self.max_steps_without_food = self.max_cells * 2
        self.rng = random.Random(seed)

        self.snake: Deque[Coord] = deque()
        self.food: Coord = (0, 0)
        self.direction = 1  # 0 up, 1 right, 2 down, 3 left
        self.steps_without_food = 0
        self.total_steps = 0

        self._dirs = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    @property
    def observation_dim(self) -> int:
        # 3 channels (body/head/food) + 4 heading one-hot + 2 normalized food delta
        return self.grid_size * self.grid_size * 3 + 4 + 2

    def reset(self) -> np.ndarray:
        mid = self.grid_size // 2
        self.snake = deque([(mid, mid - 1), (mid, mid), (mid, mid + 1)])
        self.direction = 3  # moving left at reset
        self.steps_without_food = 0
        self.total_steps = 0
        self._spawn_food()
        return self._get_observation()

    def step(self, action: int) -> StepResult:
        assert action in (0, 1, 2), f"Invalid action {action}"
        self.total_steps += 1
        self.steps_without_food += 1

        if action == 1:
            self.direction = (self.direction - 1) % 4
        elif action == 2:
            self.direction = (self.direction + 1) % 4

        head_r, head_c = self.snake[-1]
        dr, dc = self._dirs[self.direction]
        new_head = (head_r + dr, head_c + dc)

        reward = -0.01
        done = False
        info = {"length": len(self.snake), "filled": False}

        body_without_tail = set(self.snake)
        body_without_tail.discard(self.snake[0])

        if self._is_wall_collision(new_head) or new_head in body_without_tail:
            reward = -1.0
            done = True
            return StepResult(self._get_observation(), reward, done, info)

        prev_distance = self._manhattan_distance((head_r, head_c), self.food)

        self.snake.append(new_head)
        if new_head == self.food:
            reward = 1.0
            self.steps_without_food = 0
            if len(self.snake) == self.max_cells:
                reward = 10.0
                done = True
                info["filled"] = True
            else:
                self._spawn_food()
        else:
            self.snake.popleft()

        if not done:
            # shaping: encourage moving towards food
            new_distance = self._manhattan_distance(self.snake[-1], self.food)
            reward += 0.05 if new_distance < prev_distance else -0.02

            if self.steps_without_food >= self.max_steps_without_food:
                reward = -1.0
                done = True

        info["length"] = len(self.snake)
        return StepResult(self._get_observation(), reward, done, info)

    def _is_wall_collision(self, coord: Coord) -> bool:
        r, c = coord
        return r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size

    def _spawn_food(self) -> None:
        occupied = set(self.snake)
        available: List[Coord] = [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in occupied
        ]
        self.food = self.rng.choice(available)

    def _manhattan_distance(self, a: Coord, b: Coord) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _get_observation(self) -> np.ndarray:
        body = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for r, c in self.snake:
            body[r, c] = 1.0

        head = np.zeros_like(body)
        hr, hc = self.snake[-1]
        head[hr, hc] = 1.0

        food = np.zeros_like(body)
        fr, fc = self.food
        food[fr, fc] = 1.0

        heading = np.zeros(4, dtype=np.float32)
        heading[self.direction] = 1.0

        food_delta = np.array(
            [(fr - hr) / self.grid_size, (fc - hc) / self.grid_size],
            dtype=np.float32,
        )

        flat = np.concatenate(
            [body.flatten(), head.flatten(), food.flatten(), heading, food_delta],
            axis=0,
        )
        return flat.astype(np.float32)
