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

    # -- optional late-training anneal (disabled by default) ----------
    # Same semantics as CFMAPPOConfig: keep the first half of
    # ``lr_decay_episodes`` at the full lr / entropy coefficient, then ramp
    # linearly to the end values.  ``lr_decay_episodes = 0`` disables it, so
    # the plain MAPPO baseline is unchanged unless a YAML opts in.
    lr_decay_episodes: int = 0
    actor_lr_end_ratio: float = 1.0
    critic_lr_end_ratio: float = 1.0
    entropy_coef_end: float = -1.0  # <0 means "keep entropy_coef constant"

    # -- optional value-target normalization (disabled by default) ------
    # When enabled the critic regresses a normalized value target while GAE
    # still uses raw returns, which decouples the critic loss scale from the
    # physical reward scale.  Off by default so the plain baseline is unchanged.
    use_value_norm: bool = False
    value_norm_decay: float = 0.95


__all__ = ["MAPPOConfig"]
