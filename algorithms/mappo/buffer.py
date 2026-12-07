# -*- coding: utf-8 -*-
"""On-policy rollout buffer for standard MAPPO (scalar reward)."""
from __future__ import annotations

import numpy as np


class RolloutBuffer:
    """Stores one episode of per-decision transitions."""

    def __init__(self, obs_dim: int, state_dim: int, n_agents: int) -> None:
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_agents = int(n_agents)
        self.clear()

    def clear(self) -> None:
        self.obs: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.log_probs: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.dones: list[float] = []

    def add(self, obs: np.ndarray, state: np.ndarray, action: np.ndarray,
            log_prob: np.ndarray, reward: float, done: bool) -> None:
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (self.n_agents, self.obs_dim):
            raise ValueError(f"obs shape {obs.shape} != ({self.n_agents}, {self.obs_dim})")
        self.obs.append(obs)
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32).reshape(self.n_agents, 1))
        self.log_probs.append(np.asarray(log_prob, dtype=np.float32).reshape(self.n_agents))
        self.rewards.append(float(reward))
        self.dones.append(float(bool(done)))

    def __len__(self) -> int:
        return len(self.rewards)

    @property
    def scalar_rewards(self) -> np.ndarray:
        return np.asarray(self.rewards, dtype=np.float64)


__all__ = ["RolloutBuffer"]
