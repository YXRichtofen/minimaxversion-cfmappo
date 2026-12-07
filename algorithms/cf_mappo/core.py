"""Self-contained core for counterfactual MAPPO.

Key pieces
----------
* VectorValueNorm: two-channel running mean/var for value targets.
* VectorAdvScale: scale-only running RMS for the advantage head.
* JointObjectiveCritic: centralised critic with
  Q_k(s,a) = stopgrad(V_k(s)) + A_k(s,a).
* compute_vector_gae: vector TD(lambda) advantages and value targets.
* PPO loss / objective-advantage normalization helpers.

Why the advantage head regresses the *absolute* advantage
---------------------------------------------------------
An earlier revision regressed the *centered* head
A_raw(s,a) - A_raw(s,center(s)) against the advantage target while also
penalising A_raw(s,center(s)) -> 0.  Those two requirements conflict:

* the target A(s,a) is almost entirely state-determined (the value head
  reaches EV ~ 0.99), and
* the penalty forces the head to output 0 at the policy-mean action,

so the network would have to be 0 at center(s) and equal a non-zero
state-dependent value at a randomly sampled action -- not representable by a
smooth network.  The head collapsed to A ~ 0 (EV ~ 0.015, normalised MSE
~ 1.0) and every counterfactual advantage degenerated to zero.

No zero-point anchor is needed for correctness.  The counterfactual advantage
is the difference

    A(s,a) - A(s,(a_{-i}, base_i))

which is invariant to any state-dependent offset of A.  The gauge is
therefore free, and the head can fit the target directly.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .networks import MLP


class VectorValueNorm(nn.Module):
    """Running value normalizer for a vector of objectives.

    Buffers are part of the critic state_dict, so training checkpoints carry
    their own value scale.  normalize/denormalize are inverses.
    """

    def __init__(self, dim: int = 2, decay: float = 0.8,
                 eps: float = 1e-4, min_std: float = 1e-3):
        super().__init__()
        self.dim = int(dim)
        self.decay = float(decay)
        self.eps = float(eps)
        self.min_std = float(min_std)
        self.register_buffer("mean", torch.zeros(self.dim))
        self.register_buffer("var", torch.ones(self.dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    def update(self, values: torch.Tensor) -> None:
        if values.ndim != 2 or values.shape[1] != self.dim:
            raise ValueError(f"values must be [B,{self.dim}], got {tuple(values.shape)}")
        with torch.no_grad():
            batch_mean = values.mean(dim=0)
            batch_var = values.var(dim=0, unbiased=False)
            batch_var = torch.clamp(batch_var, min=self.min_std ** 2)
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


class VectorAdvScale(nn.Module):
    """Scale-only running RMS normalizer for the advantage head.

    Does NOT shift the mean: the advantage target is already zero-centred by
    the value baseline, so shifting would reintroduce a bias.
    """

    def __init__(self, dim: int = 2, decay: float = 0.8,
                 eps: float = 1e-4, min_std: float = 1e-3):
        super().__init__()
        self.dim = int(dim)
        self.decay = float(decay)
        self.eps = float(eps)
        self.min_std = float(min_std)
        self.register_buffer("rms", torch.ones(self.dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    def update(self, advantages: torch.Tensor) -> None:
        if advantages.ndim != 2 or advantages.shape[1] != self.dim:
            raise ValueError(f"advantages must be [B,{self.dim}], got {tuple(advantages.shape)}")
        with torch.no_grad():
            batch_rms = torch.sqrt(torch.clamp(
                (advantages ** 2).mean(dim=0), min=self.min_std ** 2))
            if int(self.count.item()) == 0:
                self.rms.copy_(batch_rms)
            else:
                self.rms.mul_(self.decay).add_(batch_rms, alpha=1.0 - self.decay)
            self.count.add_(1)

    def scale(self) -> torch.Tensor:
        return torch.clamp(self.rms, min=self.min_std) + self.eps

    def normalize(self, advantages: torch.Tensor) -> torch.Tensor:
        return advantages / self.scale()

    def denormalize(self, advantages_norm: torch.Tensor) -> torch.Tensor:
        return advantages_norm * self.scale()


class JointObjectiveCritic(nn.Module):
    """Centralised critic with two objective channels.

    value_net receives only the 137-D state; the advantage branch receives the
    state and the flattened joint action.  Both branches regress in O(1)
    normalized coordinates (value_norm / adv_scale) while the public
    value_raw / advantage_raw / forward return raw scale.

    The two branches own disjoint parameters and are trained by separate
    optimizers, so value_parameters / advantage_parameters are provided for
    gradient clipping and optimizer construction.
    """

    def __init__(self, state_dim: int, n_agents: int, action_dim: int = 1,
                 objective_dim: int = 2, hidden_dim: int = 256,
                 value_norm_decay: float = 0.8):
        super().__init__()
        if min(state_dim, n_agents, action_dim, objective_dim, hidden_dim) <= 0:
            raise ValueError("all critic dimensions must be positive")
        self.n_agents = int(n_agents)
        self.action_dim = int(action_dim)
        self.objective_dim = int(objective_dim)
        self.state_dim = int(state_dim)
        action_flat = self.n_agents * self.action_dim
        # LayerNorm + orthogonal init (same building block as the standard
        # MAPPO critic) keeps the value head stable against 137-D state drift.
        self.value_net = MLP(state_dim, hidden_dim, objective_dim, n_layers=3)
        # Separate action embedding: a 3-D joint action must not be drowned by
        # the 137-D state signal.
        act_emb_dim = max(32, hidden_dim // 4)
        self.state_enc = MLP(state_dim, hidden_dim, hidden_dim, n_layers=1)
        self.action_enc = nn.Sequential(
            nn.Linear(action_flat, act_emb_dim),
            nn.Tanh(),
        )
        self.adv_net = MLP(hidden_dim + act_emb_dim, hidden_dim, objective_dim, n_layers=2)
        self.value_norm = VectorValueNorm(objective_dim, decay=value_norm_decay)
        self.adv_scale = VectorAdvScale(objective_dim, decay=value_norm_decay)

    # -- parameter groups ---------------------------------------------
    def value_parameters(self) -> list[nn.Parameter]:
        return list(self.value_net.parameters())

    def advantage_parameters(self) -> list[nn.Parameter]:
        """Every parameter the advantage branch touches.

        The earlier revision clipped only adv_net; gradients reaching
        state_enc / action_enc were therefore unclipped.
        """
        return (list(self.state_enc.parameters())
                + list(self.action_enc.parameters())
                + list(self.adv_net.parameters()))

    # -- value branch -------------------------------------------------
    def value_normalized(self, state: torch.Tensor) -> torch.Tensor:
        return self.value_net(state)

    def value_raw(self, state: torch.Tensor) -> torch.Tensor:
        return self.value_norm.denormalize(self.value_net(state))

    # -- advantage branch ---------------------------------------------
    def advantage_raw_normalized(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        self._check_actions(actions)
        state_feat = self.state_enc(state)
        action_feat = self.action_enc(actions.flatten(start_dim=1))
        return self.adv_net(torch.cat((state_feat, action_feat), dim=-1))

    def advantage_raw(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.adv_scale.denormalize(self.advantage_raw_normalized(state, actions))

    def forward(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Dueling Q: V(s) (detached) plus the advantage branch."""
        self._check_actions(actions)
        return self.value_raw(state).detach() + self.advantage_raw(state, actions)

    def _check_actions(self, actions: torch.Tensor) -> None:
        if actions.ndim != 3:
            raise ValueError("actions must have shape [batch, agents, action_dim]")
        if actions.shape[1:] != (self.n_agents, self.action_dim):
            raise ValueError(
                f"expected actions [batch,{self.n_agents},{self.action_dim}], "
                f"got {tuple(actions.shape)}")

    def counterfactual_advantages(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        baseline_action: torch.Tensor | float,
    ) -> torch.Tensor:
        """Per-agent counterfactual advantage A(s,a) - A(s,(a_{-i}, base_i)).

        baseline_action must not depend on a_i; the policy mean (or a fixed
        constant) satisfies that, so the result is an unbiased COMA-style
        advantage.  Returned shape is [T, N, K].
        """
        self._check_actions(actions)
        batch, n_agents, action_dim = actions.shape
        base = torch.as_tensor(baseline_action, dtype=actions.dtype, device=actions.device)
        per_batch = False
        if base.ndim == 0:
            base = base.expand(n_agents, action_dim)
        elif base.ndim == 1:
            if base.numel() == action_dim:
                base = base.unsqueeze(0).expand(n_agents, -1)
            elif action_dim == 1 and base.numel() == n_agents:
                base = base.unsqueeze(-1)
        elif base.ndim == 3:
            per_batch = True
            if base.shape[0] not in (1, batch) or base.shape[1:] != (n_agents, action_dim):
                raise ValueError("batched baseline_action has an invalid shape")
            if base.shape[0] == 1:
                base = base.expand(batch, -1, -1)
        if not per_batch and base.shape != (n_agents, action_dim):
            raise ValueError(f"baseline_action must broadcast to [{n_agents},{action_dim}]")

        with torch.no_grad():
            actual = self.advantage_raw(state, actions)
            counterfactual = []
            for i in range(n_agents):
                cf_actions = actions.clone()
                if per_batch:
                    cf_actions[:, i, :] = base[:, i, :]
                else:
                    cf_actions[:, i, :] = base[i]
                counterfactual.append(self.advantage_raw(state, cf_actions))
            return actual.unsqueeze(1) - torch.stack(counterfactual, dim=1)


@dataclass(frozen=True)
class AdvantageBatch:
    """Objective-wise and combined advantages for one PPO update."""

    objective: torch.Tensor  # [T, N, K], normalized per objective
    combined: torch.Tensor   # [T, N]
    raw_std: torch.Tensor | None = None
    active: torch.Tensor | None = None


def compute_vector_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.999,
    gae_lambda: float = 0.95,
    last_value: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vector GAE for [T,K] rewards/values.

    Returns (advantages[T,K], value_targets[T,K]).  last_value is V(s_{T+1})
    for a truncated rollout; if omitted, terminal bootstrap is zero.  For a
    complete episode pass zeros (or omit it).

    gae_lambda interpolates the advantage estimator: 0.0 is the one-step TD
    error r + gamma*V(s') - V(s), 0.95 the usual GAE, 1.0 the Monte-Carlo
    advantage G_t - V(s_t).
    """
    if rewards.ndim != 2 or values.ndim != 2 or rewards.shape != values.shape:
        raise ValueError("rewards and values must both be [T,K] with the same shape")
    if dones.ndim != 1 or dones.shape[0] != rewards.shape[0]:
        raise ValueError("dones must be [T]")
    steps, objectives = rewards.shape
    if last_value is None:
        last = torch.zeros(objectives, dtype=rewards.dtype, device=rewards.device)
    else:
        last = torch.as_tensor(last_value, dtype=rewards.dtype, device=rewards.device).reshape(objectives)
    next_values = torch.cat((values[1:], last.unsqueeze(0)), dim=0)
    not_done = 1.0 - dones.to(rewards.dtype)
    deltas = rewards + float(gamma) * next_values * not_done.unsqueeze(-1) - values
    advantages = torch.zeros_like(rewards)
    running = torch.zeros(objectives, dtype=rewards.dtype, device=rewards.device)
    for t in range(steps - 1, -1, -1):
        running = deltas[t] + float(gamma) * float(gae_lambda) * not_done[t] * running
        advantages[t] = running
    return advantages, advantages + values


def discounted_objective_returns(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Monte-Carlo return-to-go, kept for audits/backward comparisons."""
    if rewards.ndim != 2 or dones.ndim != 1 or rewards.shape[0] != dones.shape[0]:
        raise ValueError("expected rewards [T,K] and dones [T]")
    out = torch.zeros_like(rewards)
    running = torch.zeros(rewards.shape[-1], dtype=rewards.dtype, device=rewards.device)
    for t in range(rewards.shape[0] - 1, -1, -1):
        running = rewards[t] + float(gamma) * running * (1.0 - dones[t].to(rewards.dtype))
        out[t] = running
    return out


def normalize_and_combine_advantages(
    objective_advantages: torch.Tensor,
    weights: torch.Tensor | tuple[float, ...] = (0.5, 0.5),
    eps: float = 1e-8,
    std_floor: float = 1e-3,
    scaling: str = "per_objective",
) -> AdvantageBatch:
    """Normalize objectives and scalarize them into one PPO advantage.

    scaling
        "per_objective" (default) standardises each objective channel
        independently and then mixes them with weights.  This is what makes
        CF-MAPPO a genuinely multi-objective learner, but it also means the
        effective objective differs from single-objective MAPPO: measured on
        this environment the raw advantage scales differ by ~47x, so the SOC
        channel is amplified by roughly that factor before weighting.

        "raw_sum" sums the raw objective advantages first and standardises
        once.  Because the environment scalar reward is
        (energy_raw + soc_raw) / reward_scale, this reproduces the MAPPO
        objective exactly and is the correct setting for an apples-to-apples
        algorithm comparison.
    """
    if objective_advantages.ndim != 3:
        raise ValueError("objective_advantages must have shape [T,N,K]")
    if scaling not in ("per_objective", "raw_sum"):
        raise ValueError("scaling must be 'per_objective' or 'raw_sum'")
    raw_std = objective_advantages.std(dim=(0, 1), unbiased=False)

    if scaling == "raw_sum":
        summed = objective_advantages.sum(dim=-1)
        std = summed.std(unbiased=False)
        active = bool((std > float(std_floor)).item())
        combined = ((summed - summed.mean()) / (std + eps)
                    if active else torch.zeros_like(summed))
        flags = torch.tensor([active] * objective_advantages.shape[-1],
                             device=objective_advantages.device)
        return AdvantageBatch(objective=objective_advantages, combined=combined,
                              raw_std=raw_std, active=flags)

    w = torch.as_tensor(weights, dtype=objective_advantages.dtype,
                        device=objective_advantages.device)
    if w.ndim != 1 or w.numel() != objective_advantages.shape[-1]:
        raise ValueError("one scalar weight is required per objective")
    if torch.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("weights must be nonnegative with a positive sum")
    w = w / w.sum()
    active = raw_std > float(std_floor)
    normalized = torch.zeros_like(objective_advantages)
    for k in range(normalized.shape[-1]):
        if not bool(active[k].item()):
            continue
        x = objective_advantages[..., k]
        normalized[..., k] = (x - x.mean()) / (x.std(unbiased=False) + eps)
    combined = torch.sum(normalized * w.view(1, 1, -1), dim=-1)
    return AdvantageBatch(objective=normalized, combined=combined,
                          raw_std=raw_std, active=active)


def clipped_ppo_actor_loss(
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    combined_advantage: torch.Tensor,
    clip_ratio: float = 0.2,
    entropy: torch.Tensor | None = None,
    entropy_coef: float = 0.0,
) -> torch.Tensor:
    if not (new_log_prob.shape == old_log_prob.shape == combined_advantage.shape):
        raise ValueError("log probabilities and advantages must share [batch, agents] shape")
    ratio = torch.exp(new_log_prob - old_log_prob)
    a = combined_advantage.detach()
    unclipped = ratio * a
    clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * a
    loss = -torch.minimum(unclipped, clipped).mean()
    if entropy is not None and entropy_coef:
        loss = loss - float(entropy_coef) * entropy.mean()
    return loss


def explained_variance(predicted: torch.Tensor, target: torch.Tensor,
                       eps: float = 1e-8) -> torch.Tensor:
    if predicted.shape != target.shape:
        raise ValueError("predicted and target must have the same shape")
    variance = torch.var(target, unbiased=False)
    residual = torch.var(target - predicted, unbiased=False)
    return 1.0 - residual / (variance + float(eps))


def critic_regression_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE helper kept for older callers/audits."""
    if predicted.shape != target.shape:
        raise ValueError("predicted and target must have the same shape")
    return nn.functional.mse_loss(predicted, target)


__all__ = [
    "VectorValueNorm", "VectorAdvScale", "JointObjectiveCritic", "AdvantageBatch",
    "compute_vector_gae", "discounted_objective_returns",
    "normalize_and_combine_advantages", "clipped_ppo_actor_loss",
    "explained_variance", "critic_regression_loss",
]
