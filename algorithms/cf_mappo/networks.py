# -*- coding: utf-8 -*-
"""Beta-MAPPO actor networks (shared by every algorithm that needs them)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta


class MLP(nn.Module):
    """Linear -> LayerNorm -> Tanh stack with orthogonal initialisation."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        last = in_dim
        for _ in range(max(1, n_layers)):
            layers += [nn.Linear(last, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh()]
            last = hidden_dim
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=1.0)
            nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BetaActor(nn.Module):
    """Bounded continuous actor: one Beta action per ESS in [0, 1].

    The concentration heads use ``softplus + 1.0`` so ``alpha, beta > 1`` and
    the initial policy is smooth instead of pushing actions to the bounds.
    """

    def __init__(self, obs_dim: int, action_dim: int = 1, hidden_dim: int = 128):
        super().__init__()
        self.action_dim = int(action_dim)
        self.backbone = MLP(obs_dim, hidden_dim, hidden_dim, n_layers=2)
        self.alpha_head = nn.Linear(hidden_dim, action_dim)
        self.beta_head = nn.Linear(hidden_dim, action_dim)
        nn.init.orthogonal_(self.alpha_head.weight, gain=0.01)
        nn.init.orthogonal_(self.beta_head.weight, gain=0.01)
        nn.init.constant_(self.alpha_head.bias, 0.0)
        nn.init.constant_(self.beta_head.bias, 0.0)

    def distribution(self, obs: torch.Tensor) -> Beta:
        h = self.backbone(obs)
        alpha = F.softplus(self.alpha_head(h)) + 1.0
        beta = F.softplus(self.beta_head(h)) + 1.0
        return Beta(alpha, beta)

    def forward(self, obs: torch.Tensor, deterministic: bool = False
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.distribution(obs)
        action = dist.mean if deterministic else dist.rsample()
        action = torch.clamp(action, 1e-5, 1.0 - 1e-5)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor
                         ) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.distribution(obs)
        actions = torch.clamp(actions, 1e-5, 1.0 - 1e-5)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class CentralCritic(nn.Module):
    """Centralised state-value function V(s) used by standard MAPPO."""

    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.value = MLP(state_dim, hidden_dim, 1, n_layers=3)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.value(state).squeeze(-1)


__all__ = ["BetaActor", "CentralCritic", "MLP"]
