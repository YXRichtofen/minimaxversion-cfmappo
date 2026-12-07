# -*- coding: utf-8 -*-
"""CF-MAPPO hyper-parameters (algorithm-only; environment settings live in env YAML)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CFMAPPOConfig:
    """Counterfactual multi-objective MAPPO.

    Defaults are the retuned 2026-12 settings plus the counterfactual-head fix
    described in algorithms/cf_mappo/core.py.
    """

    hidden_dim: int = 128
    actor_lr: float = 1.5e-4
    critic_lr: float = 8e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.20
    entropy_coef: float = 0.025
    target_kl: float = 0.025
    max_grad_norm: float = 0.50
    update_epochs: int = 6
    mini_batch_size: int = 256
    objective_weights: tuple[float, float] = (0.65, 0.35)
    baseline_mode: str = "policy_mean"   # "policy_mean" | "fixed"
    baseline_action: float = 0.5
    critic_warmup_updates: int = 5
    adv_std_floor: float = 1e-3
    value_norm_decay: float = 0.95

    # -- counterfactual head ------------------------------------------
    # Lambda of the advantage-head regression target.  0.0 is the one-step TD
    # error r + gamma*V(s') - V(s); with an accurate value head (EV ~ 0.99) and
    # a deterministic environment that equals the on-policy advantage
    # A^pi(s,a) = Q^pi(s,a) - V^pi(s) at the lowest variance, so it is the
    # recommended default.  0.95 matches the actor fallback; 1.0 is Monte-Carlo.
    adv_gae_lambda: float = 0.0
    # How the counterfactual advantage is mixed with the GAE fallback:
    #   "ev"       - per objective, gate = clip(explained_variance, 0, 1)
    #   "disabled" - gate = 0, i.e. pure dual-objective GAE-MAPPO (ablation)
    #   "forced"   - gate = 1, i.e. pure counterfactual credit assignment
    # (do not use bare on/off here: PyYAML parses them as booleans)
    cf_gate_mode: str = "ev"
    # How the per-objective advantages become one PPO advantage:
    #   "per_objective" - z-score each objective, then weight (multi-objective)
    #   "raw_sum"       - sum raw advantages, then z-score once; reproduces the
    #                     MAPPO objective exactly (fair algorithm comparison)
    adv_scaling: str = "per_objective"

    # -- optional late-training anneal (disabled by default) ----------
    lr_decay_episodes: int = 0
    actor_lr_end_ratio: float = 1.0
    entropy_coef_end: float = -1.0  # <0 means "keep entropy_coef constant"


__all__ = ["CFMAPPOConfig"]
