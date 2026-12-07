# -*- coding: utf-8 -*-
"""Algorithm-facing interfaces.

Everything the training loop knows about an algorithm is defined here: the
environment spec it receives, the transition it is fed, and the five lifecycle
calls (``act``, ``on_step``, ``on_episode_end``, ``update``, ``save``/``load``).
Adding a new algorithm therefore means adding one package and one YAML file.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class EnvSpec:
    """Static shape contract of the environment."""

    obs_dim: int
    state_dim: int
    n_agents: int
    action_dim: int
    objective_names: tuple[str, ...] = ("energy", "soc")

    @property
    def objective_dim(self) -> int:
        return len(self.objective_names)


@dataclass
class Transition:
    """One environment decision step."""

    obs: np.ndarray
    state: np.ndarray
    action: np.ndarray
    next_obs: np.ndarray
    next_state: np.ndarray
    scalar_reward: float
    objective_rewards: np.ndarray
    done: bool
    aux: Mapping[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Minimal contract every algorithm must implement.

    The agent owns its own buffer; the trainer never sees it.  ``on_step`` is
    where on-policy and off-policy algorithms diverge, and ``update`` is where
    each algorithm decides when and how to learn.
    """

    name: str = "base"

    def __init__(self, spec: EnvSpec, device: str = "cpu") -> None:
        self.spec = spec
        self.device = device

    # -- acting ------------------------------------------------------
    @abstractmethod
    def act(self, obs: np.ndarray, state: np.ndarray,
            deterministic: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
        """Return one action per agent and optional logging aux."""

    # -- experience --------------------------------------------------
    @abstractmethod
    def on_step(self, transition: Transition) -> dict[str, Any]:
        """Consume one decision step; may accumulate into the internal buffer."""

    @abstractmethod
    def on_episode_end(self) -> dict[str, Any]:
        """Called once per episode after the last transition."""

    # -- learning ----------------------------------------------------
    @abstractmethod
    def update(self) -> dict[str, float]:
        """Run one learning pass over the collected experience."""

    # -- persistence -------------------------------------------------
    @abstractmethod
    def save(self, path: str | Path, extra: Mapping[str, Any] | None = None) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "BaseAgent": ...

    # -- helpers -----------------------------------------------------
    def reset(self) -> None:
        """Optional per-run reset hook (e.g. clear a partial rollout)."""


__all__ = ["BaseAgent", "EnvSpec", "Transition"]
