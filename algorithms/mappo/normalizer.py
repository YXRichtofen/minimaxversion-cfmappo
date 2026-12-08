# -*- coding: utf-8 -*-
"""Scalar running value normalizer for MAPPO (self-contained, no cross-algorithm imports).

Mirrors ``cf_mappo.core.VectorValueNorm`` for a single objective: the critic
regresses the *normalized* value target while GAE still runs on raw returns.
Buffers are part of the module state_dict, so checkpoints carry their own
value scale and normalize/denormalize stay exact inverses.
"""
from __future__ import annotations

import torch
from torch import nn


class ScalarValueNorm(nn.Module):
    """EMA running mean/variance for the scalar value target."""

    def __init__(self, decay: float = 0.95, eps: float = 1e-4, min_std: float = 1e-3):
        super().__init__()
        self.decay = float(decay)
        self.eps = float(eps)
        self.min_std = float(min_std)
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("var", torch.ones(()))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    def update(self, values: torch.Tensor) -> None:
        values = values.reshape(-1)
        if values.numel() == 0:
            return
        with torch.no_grad():
            batch_mean = values.mean()
            batch_var = torch.clamp(values.var(unbiased=False), min=self.min_std ** 2)
            if int(self.count.item()) == 0:
                self.mean.copy_(batch_mean)
                self.var.copy_(batch_var)
            else:
                self.mean.mul_(self.decay).add_(batch_mean, alpha=1.0 - self.decay)
                self.var.mul_(self.decay).add_(batch_var, alpha=1.0 - self.decay)
            self.count.add_(1)

    def std(self) -> torch.Tensor:
        return torch.sqrt(torch.clamp(self.var, min=self.min_std ** 2))

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / (self.std() + self.eps)

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        return values * (self.std() + self.eps) + self.mean


__all__ = ["ScalarValueNorm"]
