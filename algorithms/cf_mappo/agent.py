# -*- coding: utf-8 -*-
"""Counterfactual multi-objective MAPPO.

A shared Beta actor proposes one ESS action per agent; a centralised critic
predicts two objective values.  The per-agent advantage is the counterfactual
difference A(s,a) - A(s,(a_{-i}, a_base)), scalarised across objectives and
fed to a clipped PPO update.  The critic is trained in two phases (value
branch, then advantage branch) with separate optimizers.

See algorithms/cf_mappo/core.py for why the advantage branch regresses the
absolute advantage instead of a mean-centred one.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from algorithms.base import BaseAgent, EnvSpec, Transition

from .buffer import VectorRolloutBuffer
from .config import CFMAPPOConfig
from .core import (JointObjectiveCritic, clipped_ppo_actor_loss,
                   compute_vector_gae, explained_variance,
                   normalize_and_combine_advantages)
from .networks import BetaActor


def _ev_mean(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean explained variance across objective columns."""
    return float(np.mean([float(explained_variance(pred[:, k], target[:, k]).item())
                          for k in range(target.shape[-1])]))


class CounterfactualMAPPOAgent(BaseAgent):
    """Two-objective counterfactual-Q actor-critic (on-policy)."""

    name = "cf_mappo"

    def __init__(self, cfg: CFMAPPOConfig, spec: EnvSpec, device: str = "cpu") -> None:
        super().__init__(spec, device)
        if spec.action_dim != 1:
            raise ValueError("cf_mappo supports one continuous action per ESS")
        if spec.objective_dim != 2:
            raise ValueError("cf_mappo requires exactly two objectives")
        self.cfg = cfg
        weights = tuple(float(w) for w in cfg.objective_weights)
        if len(weights) != 2 or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("objective_weights must be two nonnegative values with positive sum")
        self.weights = weights
        if cfg.baseline_mode not in ("policy_mean", "fixed"):
            raise ValueError("baseline_mode must be 'policy_mean' or 'fixed'")
        if not (0.0 <= float(cfg.baseline_action) <= 1.0):
            raise ValueError("baseline_action must be in [0, 1]")
        if cfg.critic_warmup_updates < 0:
            raise ValueError("critic_warmup_updates must be nonnegative")
        if cfg.cf_gate_mode not in ("ev", "disabled", "forced"):
            raise ValueError(
                "cf_gate_mode must be 'ev', 'disabled' or 'forced' "
                "(bare on/off in YAML are parsed as booleans by PyYAML)")
        if cfg.adv_scaling not in ("per_objective", "raw_sum"):
            raise ValueError("adv_scaling must be 'per_objective' or 'raw_sum'")
        if not (0.0 <= float(cfg.adv_gae_lambda) <= 1.0):
            raise ValueError("adv_gae_lambda must lie in [0, 1]")

        self.actor = BetaActor(spec.obs_dim, spec.action_dim, cfg.hidden_dim).to(device)
        self.critic = JointObjectiveCritic(
            spec.state_dim, spec.n_agents, spec.action_dim, objective_dim=2,
            hidden_dim=cfg.hidden_dim * 2, value_norm_decay=cfg.value_norm_decay,
        ).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr, eps=1e-5)
        # Separate optimizers: the two critic branches regress targets at very
        # different scales, so they should not share one Adam state.
        self.value_opt = torch.optim.Adam(self.critic.value_parameters(),
                                          lr=cfg.critic_lr, eps=1e-5)
        self.adv_opt = torch.optim.Adam(self.critic.advantage_parameters(),
                                        lr=cfg.critic_lr, eps=1e-5)
        self.buffer = VectorRolloutBuffer(spec.obs_dim, spec.state_dim, spec.n_agents, 2)
        self._update_count = 0

    # ------------------------------------------------------------------
    def act(self, obs: np.ndarray, state: np.ndarray, deterministic: bool = False
            ) -> tuple[np.ndarray, dict[str, Any]]:
        with torch.no_grad():
            obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
            action, log_prob, entropy = self.actor(obs_t, deterministic=deterministic)
            action = action.squeeze(-1)
        return action.cpu().numpy(), {
            "log_prob": log_prob.cpu().numpy(),
            "entropy": float(entropy.mean().item()),
        }

    def on_step(self, transition: Transition) -> dict[str, Any]:
        self.buffer.add(
            obs=transition.obs, state=transition.state, action=transition.action,
            log_prob=transition.aux["log_prob"],
            objective_rewards=transition.objective_rewards,
            scalar_reward=transition.scalar_reward, done=transition.done,
        )
        return {}

    def on_episode_end(self) -> dict[str, Any]:
        return {}

    # ------------------------------------------------------------------
    def update(self) -> dict[str, float]:
        if len(self.buffer) == 0:
            return {}
        cfg = self.cfg
        self._update_count += 1
        device = self.device
        obs = torch.as_tensor(np.stack(self.buffer.obs), dtype=torch.float32, device=device)
        states = torch.as_tensor(np.stack(self.buffer.states), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.stack(self.buffer.actions), dtype=torch.float32, device=device)
        old_logp = torch.as_tensor(np.stack(self.buffer.log_probs), dtype=torch.float32, device=device)
        rewards = torch.as_tensor(np.stack(self.buffer.objective_rewards), dtype=torch.float32, device=device)
        dones = torch.as_tensor(np.asarray(self.buffer.dones, dtype=np.float32), device=device)
        steps = int(actions.shape[0])
        n_agents = self.spec.n_agents

        warmup = self._update_count <= int(cfg.critic_warmup_updates)
        with torch.no_grad():
            values_before = self.critic.value_raw(states)
        gae_lambda = 1.0 if warmup else float(cfg.gae_lambda)
        gae_before, value_targets = compute_vector_gae(
            rewards, values_before, dones, gamma=float(cfg.gamma), gae_lambda=gae_lambda)
        adv_lambda = float(cfg.adv_gae_lambda)
        if warmup or abs(adv_lambda - gae_lambda) < 1e-9:
            gae_d = gae_before
        else:
            gae_d, _ = compute_vector_gae(
                rewards, values_before, dones, gamma=float(cfg.gamma), gae_lambda=adv_lambda)
        ev_v_before = _ev_mean(values_before, value_targets)
        self.critic.value_norm.update(value_targets.detach())
        targets_norm = self.critic.value_norm.normalize(value_targets)

        # Phase 1: value branch.
        batch_size = max(1, min(int(cfg.mini_batch_size), steps))
        value_losses: list[float] = []
        for _ in range(int(cfg.update_epochs)):
            perm = torch.randperm(steps, device=device)
            for start in range(0, steps, batch_size):
                idx = perm[start:start + batch_size]
                loss = torch.nn.functional.mse_loss(
                    self.critic.value_normalized(states[idx]), targets_norm[idx])
                self.value_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.value_parameters(), cfg.max_grad_norm)
                self.value_opt.step()
                value_losses.append(float(loss.detach().item()))

        # Phase 2: advantage branch, regressed directly on the advantage target.
        #
        # Skipped during warmup, for two reasons:
        #   1. The value branch is still untrained, so a one-step TD target
        #      r + gamma*V(s') - V(s) would be dominated by V differences.
        #   2. Feeding the warmup target into adv_scale.update() inflates the
        #      running RMS: during warmup gae_lambda is 1.0, i.e. a Monte-Carlo
        #      advantage an order of magnitude larger than the one-step TD
        #      error.  With decay 0.95 and one update per episode that takes
        #      ~45 episodes to decay, and meanwhile gae_norm is crushed, which
        #      shrinks the head's effective gradient by 1/scale^2.
        # Leaving adv_scale.count at 0 makes the first real update copy the
        # batch RMS exactly, so the scale is right from the first trained
        # episode on.
        with torch.no_grad():
            values_after = self.critic.value_raw(states)
            ev_v_after = _ev_mean(values_after, value_targets)
            gae_raw = gae_d
        advantage_losses: list[float] = []
        if warmup:
            ev_d_before = float("nan")
        else:
            with torch.no_grad():
                self.critic.adv_scale.update(gae_raw.detach())
                gae_norm = self.critic.adv_scale.normalize(gae_raw)
                d_before = self.critic.advantage_raw(states, actions)
                ev_d_before = _ev_mean(d_before, gae_raw)
            for _ in range(int(cfg.update_epochs)):
                perm = torch.randperm(steps, device=device)
                for start in range(0, steps, batch_size):
                    idx = perm[start:start + batch_size]
                    d_pred = self.critic.advantage_raw_normalized(states[idx], actions[idx])
                    loss = torch.nn.functional.mse_loss(d_pred, gae_norm[idx])
                    self.adv_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic.advantage_parameters(),
                                                   cfg.max_grad_norm)
                    self.adv_opt.step()
                    advantage_losses.append(float(loss.detach().item()))

        # Counterfactual advantages, gated by the advantage-branch EV.  With
        # cf_gate_mode="disabled" this degenerates to a plain dual-objective
        # GAE-MAPPO, which is the ablation that isolates the value of the
        # counterfactual credit assignment.
        if cfg.baseline_mode == "policy_mean":
            with torch.no_grad():
                baseline: Any = self.actor.distribution(
                    obs.reshape(steps * n_agents, -1)).mean.reshape(steps, n_agents, self.spec.action_dim)
        else:
            baseline = float(cfg.baseline_action)

        objective_adv = self.critic.counterfactual_advantages(states, actions, baseline)
        with torch.no_grad():
            d_after = self.critic.advantage_raw(states, actions)
            ev_d_after = _ev_mean(d_after, gae_raw)
            adv_head_abs_mean = float(d_after.abs().mean().item())
            # Action sensitivity, measured BEFORE gating: the gated tensor is a
            # blend with the GAE fallback and would contaminate the ratio.
            # The counterfactual difference D(s,a) - D(s,(a_{-i},base_i)) shares
            # the same state on both sides, so the state-dependent part cancels
            # and its spread is purely the effect of agent i's own action.
            # Ratio near 0 with a high EV means the head is fitting state rather
            # than action; 0.2-0.8 means it learned a real marginal effect.
            cf_adv_std_energy = float(objective_adv[:, :, 0].std(dim=0).mean().item())
            cf_adv_std_soc = float(objective_adv[:, :, 1].std(dim=0).mean().item())
            cf_action_frac_energy = cf_adv_std_energy / (
                float(d_after[:, 0].std(unbiased=False).item()) + 1e-8)
            cf_action_frac_soc = cf_adv_std_soc / (
                float(d_after[:, 1].std(unbiased=False).item()) + 1e-8)
            if cfg.cf_gate_mode == "disabled":
                gates = [0.0] * self.spec.objective_dim
            elif cfg.cf_gate_mode == "forced":
                gates = [1.0] * self.spec.objective_dim
            else:
                gates = []
                for k in range(self.spec.objective_dim):
                    ev_k = float(explained_variance(d_after[:, k], gae_raw[:, k]).item())
                    gates.append(float(np.clip(ev_k, 0.0, 1.0)))
            gate_t = torch.tensor(gates, dtype=objective_adv.dtype, device=device).view(1, 1, -1)
            gae_expanded = gae_before.unsqueeze(1).expand(steps, n_agents, self.spec.objective_dim)
            objective_adv = gate_t * objective_adv + (1.0 - gate_t) * gae_expanded
        batch = normalize_and_combine_advantages(
            objective_adv, weights=torch.tensor(self.weights, device=device),
            std_floor=float(cfg.adv_std_floor), scaling=str(cfg.adv_scaling))

        # Optional late-training anneal: keep the first half at full lr/entropy,
        # then ramp linearly to the configured end values.
        decay_episodes = int(cfg.lr_decay_episodes)
        if decay_episodes > 0:
            half = 0.5 * decay_episodes
            progress_fraction = float(np.clip(
                (self._update_count - half) / max(1.0, decay_episodes - half), 0.0, 1.0))
        else:
            progress_fraction = 0.0
        actor_lr_scale = 1.0 - progress_fraction * (1.0 - float(cfg.actor_lr_end_ratio))
        cur_actor_lr = float(cfg.actor_lr) * actor_lr_scale
        for param_group in self.actor_opt.param_groups:
            param_group["lr"] = cur_actor_lr
        entropy_end = float(cfg.entropy_coef_end)
        cur_entropy_coef = (float(cfg.entropy_coef) if entropy_end < 0.0 else
                            float(cfg.entropy_coef)
                            + progress_fraction * (entropy_end - float(cfg.entropy_coef)))

        # Phase 3: clipped PPO on the shared actor (all agents share one policy).
        obs_flat = obs.reshape(steps * n_agents, -1)
        action_flat = actions.reshape(steps * n_agents, -1)
        old_flat = old_logp.reshape(steps * n_agents)
        adv_flat = batch.combined.reshape(steps * n_agents)
        obj_flat = objective_adv.reshape(steps * n_agents, -1)

        actor_losses: list[float] = []
        entropies: list[float] = []
        kls: list[float] = []
        clip_fracs: list[float] = []
        stopped_early = False
        for _ in range(0 if warmup else int(cfg.update_epochs)):
            perm = torch.randperm(steps * n_agents, device=device)
            for start in range(0, steps * n_agents, batch_size):
                idx = perm[start:start + batch_size]
                new_logp, entropy = self.actor.evaluate_actions(obs_flat[idx], action_flat[idx])
                loss = clipped_ppo_actor_loss(
                    new_logp, old_flat[idx], adv_flat[idx],
                    clip_ratio=float(cfg.clip_ratio), entropy=entropy,
                    entropy_coef=cur_entropy_coef)
                self.actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.actor_opt.step()

                with torch.no_grad():
                    delta = new_logp - old_flat[idx]
                    ratio = torch.exp(delta)
                    kls.append(float((torch.expm1(delta) - delta).mean().item()))
                    clip_fracs.append(float(((ratio - 1.0).abs() > cfg.clip_ratio).float().mean().item()))
                actor_losses.append(float(loss.detach().item()))
                entropies.append(float(entropy.mean().item()))
            if kls and float(np.mean(kls[-5:])) > 1.5 * float(cfg.target_kl):
                stopped_early = True
                break

        stats = {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(value_losses + advantage_losses))
            if (value_losses or advantage_losses) else 0.0,
            "critic_v_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "critic_d_loss": float(np.mean(advantage_losses)) if advantage_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "kl": float(np.mean(kls)) if kls else 0.0,
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "warmup": float(warmup),
            "actor_updates": float(len(actor_losses)),
            "critic_updates": float(len(value_losses) + len(advantage_losses)),
            "kl_early_stop": float(stopped_early),
            "cf_energy_adv": float(obj_flat[:, 0].mean().item()) if steps else 0.0,
            "cf_soc_adv": float(obj_flat[:, 1].mean().item()) if steps else 0.0,
            "cf_gate_energy": float(gates[0]),
            "cf_gate_soc": float(gates[1]),
            "adv_gae_lambda": float(adv_lambda),
            "actor_lr": float(cur_actor_lr),
            "entropy_coef": float(cur_entropy_coef),
            "anneal_progress": float(progress_fraction),
            "adv_std_energy": float(obj_flat[:, 0].std(unbiased=False).item()) if steps else 0.0,
            "adv_std_soc": float(obj_flat[:, 1].std(unbiased=False).item()) if steps else 0.0,
            "objective_corr": (float(torch.corrcoef(obj_flat.T)[0, 1].item())
                               if steps > 1 else 0.0),
            "rollout_steps": float(steps),
            "critic_v_ev_before": float(ev_v_before),
            "critic_v_ev_after": float(ev_v_after),
            "critic_d_ev_before": float(ev_d_before),
            "critic_d_ev_after": float(ev_d_after),
            "adv_head_abs_mean": float(adv_head_abs_mean),
            "cf_adv_std_energy": float(cf_adv_std_energy),
            "cf_adv_std_soc": float(cf_adv_std_soc),
            "cf_action_frac_energy": float(cf_action_frac_energy),
            "cf_action_frac_soc": float(cf_action_frac_soc),
            "adv_active_energy": float(batch.active[0].item()) if batch.active is not None else 0.0,
            "adv_active_soc": float(batch.active[1].item()) if batch.active is not None else 0.0,
            "vnorm_std_energy": float(self.critic.value_norm.std()[0].item()),
            "vnorm_std_soc": float(self.critic.value_norm.std()[1].item()),
            # Logged so the normalised critic_d_loss can be interpreted: with a
            # slow EMA the scale lags the current batch, so a small normalised
            # MSE does not imply a high explained variance.
            "adv_scale_energy": float(self.critic.adv_scale.scale()[0].item()),
            "adv_scale_soc": float(self.critic.adv_scale.scale()[1].item()),
            "reward_energy_mean": float(self.buffer.energy_rewards.mean()),
            "reward_soc_mean": float(self.buffer.soc_rewards.mean()),
            "reward_scalar_mean": float(self.buffer.scalar_rewards.mean()),
        }
        self.buffer.clear()
        return stats

    # ------------------------------------------------------------------
    def save(self, path: str | Path, extra: Mapping[str, Any] | None = None) -> None:
        payload = {
            "algorithm": self.name,
            "config": asdict(self.cfg),
            "spec": asdict(self.spec),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "value_opt": self.value_opt.state_dict(),
            "adv_opt": self.adv_opt.state_dict(),
            "update_count": self._update_count,
            "extra": dict(extra or {}),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "CounterfactualMAPPOAgent":
        payload = torch.load(Path(path), map_location=device)
        if payload.get("algorithm") != cls.name:
            raise ValueError(f"checkpoint algorithm {payload.get('algorithm')!r} != {cls.name!r}")
        cfg = CFMAPPOConfig(**payload["config"])
        spec = EnvSpec(**payload["spec"])
        agent = cls(cfg, spec, device=device)
        agent.actor.load_state_dict(payload["actor"])
        agent.critic.load_state_dict(payload["critic"])
        agent.actor_opt.load_state_dict(payload["actor_opt"])
        if "value_opt" in payload:
            agent.value_opt.load_state_dict(payload["value_opt"])
            agent.adv_opt.load_state_dict(payload["adv_opt"])
        agent._update_count = int(payload.get("update_count", 0))
        return agent


__all__ = ["CounterfactualMAPPOAgent"]
