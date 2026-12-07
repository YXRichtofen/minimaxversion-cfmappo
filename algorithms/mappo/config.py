# -*- coding: utf-8 -*-
"""Standard single-objective CTDE MAPPO (used to prove algorithm decoupling)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MAPPOConfig:
    """Textbook MAPPO hyper-parameters."""

    hidden_dim: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.20
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.50
    update_epochs: int = 8
    mini_batch_size: int = 256
    target_kl: float = 0.03


__all__ = ["MAPPOConfig"]
