# -*- coding: utf-8 -*-
"""On-policy rollout buffer for CF-MAPPO.

Unlike the legacy design, the two objective channels are stored natively: the
environment returns ``objective_rewards = [energy_raw, soc_raw]`` and the
buffer keeps them as an array.  Nothing is re-derived from string keys.
"""
from __future__ import annotations

import numpy as np


class VectorRolloutBuffer:
    """Fixed-horizon buffer storing per-step vector rewards."""

    def __init__(self, obs_dim: int, state_dim: int, n_agents: int, objective_dim: int = 2):
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_agents = int(n_agents)
        self.objective_dim = int(objective_dim)
        self.clear()

    def clear(self) -> None:
        self.obs: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.log_probs: list[np.ndarray] = []
        self.objective_rewards: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.dones: list[float] = []

    def add(self, obs: np.ndarray, state: np.ndarray, action: np.ndarray,
            log_prob: np.ndarray, objective_rewards: np.ndarray,
            scalar_reward: float, done: bool) -> None:
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (self.n_agents, self.obs_dim):
            raise ValueError(f"obs shape {obs.shape} != ({self.n_agents}, {self.obs_dim})")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,):
            raise ValueError(f"state shape {state.shape} != ({self.state_dim},)")
        action = np.asarray(action, dtype=np.float32).reshape(self.n_agents, 1)
        objective = np.asarray(objective_rewards, dtype=np.float32).reshape(self.objective_dim)
        self.obs.append(obs)
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(np.asarray(log_prob, dtype=np.float32).reshape(self.n_agents))
        self.objective_rewards.append(objective)
        self.rewards.append(float(scalar_reward))
        self.dones.append(float(bool(done)))

    def __len__(self) -> int:
        return len(self.rewards)

    # convenience accessors used by the trainer's logging
    @property
    def scalar_rewards(self) -> np.ndarray:
        return np.asarray(self.rewards, dtype=np.float64)

    @property
    def energy_rewards(self) -> np.ndarray:
        return np.asarray([row[0] for row in self.objective_rewards], dtype=np.float64)

    @property
    def soc_rewards(self) -> np.ndarray:
        return np.asarray([row[1] for row in self.objective_rewards], dtype=np.float64)


__all__ = ["VectorRolloutBuffer"]
