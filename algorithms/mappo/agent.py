# -*- coding: utf-8 -*-
"""Standard CTDE MAPPO with a shared Beta actor and a centralised V(s)."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from algorithms.base import BaseAgent, EnvSpec, Transition

from .buffer import RolloutBuffer
from .config import MAPPOConfig
from .networks import BetaActor, CentralCritic
from .normalizer import ScalarValueNorm


class MAPPOAgent(BaseAgent):
    """Single-objective MAPPO baseline (consumes ``Transition.scalar_reward``)."""

    name = "mappo"

    def __init__(self, cfg: MAPPOConfig, spec: EnvSpec, device: str = "cpu") -> None:
        super().__init__(spec, device)
        if spec.action_dim != 1:
            raise ValueError("mappo supports one continuous action per ESS")
        self.cfg = cfg
        self.actor = BetaActor(spec.obs_dim, spec.action_dim, cfg.hidden_dim).to(device)
        self.critic = CentralCritic(spec.state_dim, cfg.hidden_dim * 2).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr, eps=1e-5)
        self.buffer = RolloutBuffer(spec.obs_dim, spec.state_dim, spec.n_agents)
        self.value_norm = (ScalarValueNorm(decay=cfg.value_norm_decay)
                          if bool(getattr(cfg, "use_value_norm", False)) else None)
        self._update_count = 0

    # ------------------------------------------------------------------
    def act(self, obs: np.ndarray, state: np.ndarray, deterministic: bool = False
            ) -> tuple[np.ndarray, dict[str, Any]]:
        with torch.no_grad():
            obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
            action, log_prob, entropy = self.actor(obs_t, deterministic=deterministic)
        return action.squeeze(-1).cpu().numpy(), {
            "log_prob": log_prob.cpu().numpy(),
            "entropy": float(entropy.mean().item()),
        }

    def on_step(self, transition: Transition) -> dict[str, Any]:
        self.buffer.add(
            obs=transition.obs, state=transition.state, action=transition.action,
            log_prob=transition.aux["log_prob"], reward=transition.scalar_reward,
            done=transition.done)
        return {}

    def on_episode_end(self) -> dict[str, Any]:
        return {}

    # ------------------------------------------------------------------
    @staticmethod
    def _gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
             gamma: float, gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
        steps = rewards.shape[0]
        next_values = torch.cat((values[1:], torch.zeros(1, device=values.device)), dim=0)
        not_done = 1.0 - dones
        deltas = rewards + gamma * next_values * not_done - values
        advantages = torch.zeros_like(rewards)
        running = torch.zeros((), device=rewards.device)
        for t in range(steps - 1, -1, -1):
            running = deltas[t] + gamma * gae_lambda * not_done[t] * running
            advantages[t] = running
        return advantages, advantages + values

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
        rewards = torch.as_tensor(np.asarray(self.buffer.rewards, dtype=np.float32), device=device)
        dones = torch.as_tensor(np.asarray(self.buffer.dones, dtype=np.float32), device=device)
        steps = int(rewards.shape[0])
        n_agents = self.spec.n_agents

        with torch.no_grad():
            values = self.critic(states)
            if self.value_norm is not None:
                # The critic head lives in normalized coordinates; GAE needs the
                # raw-scale value estimate.
                values = self.value_norm.denormalize(values)
            advantages, returns = self._gae(rewards, values, dones, cfg.gamma, cfg.gae_lambda)
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
            adv_flat = advantages.unsqueeze(-1).expand(steps, n_agents).reshape(-1)

        # Value target: normalized when enabled (critic regresses normalized
        # coordinates), raw otherwise.
        if self.value_norm is not None:
            self.value_norm.update(returns.detach())
            value_targets = self.value_norm.normalize(returns)
        else:
            value_targets = returns

        obs_flat = obs.reshape(steps * n_agents, -1)
        action_flat = actions.reshape(steps * n_agents, -1)
        old_flat = old_logp.reshape(steps * n_agents)
        batch_size = max(1, min(int(cfg.mini_batch_size), steps))

        # Optional late-training anneal (mirrors cf_mappo): keep the first half
        # at the full lr / entropy coefficient, then ramp linearly to the end
        # values.  Disabled when lr_decay_episodes <= 0.
        decay_episodes = int(cfg.lr_decay_episodes)
        if decay_episodes > 0:
            half = 0.5 * decay_episodes
            progress_fraction = float(np.clip(
                (self._update_count - half) / max(1.0, decay_episodes - half), 0.0, 1.0))
        else:
            progress_fraction = 0.0
        cur_actor_lr = float(cfg.actor_lr) * (
            1.0 - progress_fraction * (1.0 - float(cfg.actor_lr_end_ratio)))
        cur_critic_lr = float(cfg.critic_lr) * (
            1.0 - progress_fraction * (1.0 - float(cfg.critic_lr_end_ratio)))
        for param_group in self.actor_opt.param_groups:
            param_group["lr"] = cur_actor_lr
        for param_group in self.critic_opt.param_groups:
            param_group["lr"] = cur_critic_lr
        entropy_end = float(cfg.entropy_coef_end)
        cur_entropy_coef = (float(cfg.entropy_coef) if entropy_end < 0.0 else
                            float(cfg.entropy_coef)
                            + progress_fraction * (entropy_end - float(cfg.entropy_coef)))

        value_losses: list[float] = []
        actor_losses: list[float] = []
        entropies: list[float] = []
        kls: list[float] = []
        clip_fracs: list[float] = []
        stopped_early = False
        for _ in range(int(cfg.update_epochs)):
            perm = torch.randperm(steps, device=device)
            for start in range(0, steps, batch_size):
                idx = perm[start:start + batch_size]
                loss_v = torch.nn.functional.mse_loss(self.critic(states[idx]), value_targets[idx])
                self.critic_opt.zero_grad(set_to_none=True)
                loss_v.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_opt.step()
                value_losses.append(float(loss_v.detach().item()))

            perm = torch.randperm(steps * n_agents, device=device)
            for start in range(0, steps * n_agents, batch_size):
                idx = perm[start:start + batch_size]
                new_logp, entropy = self.actor.evaluate_actions(obs_flat[idx], action_flat[idx])
                delta = new_logp - old_flat[idx]
                ratio = torch.exp(delta)
                unclipped = ratio * adv_flat[idx]
                clipped = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * adv_flat[idx]
                loss_a = (-torch.minimum(unclipped, clipped).mean()
                          - cur_entropy_coef * entropy.mean())
                self.actor_opt.zero_grad(set_to_none=True)
                loss_a.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.actor_opt.step()
                with torch.no_grad():
                    kls.append(float((torch.expm1(delta) - delta).mean().item()))
                    clip_fracs.append(float(((ratio - 1.0).abs() > cfg.clip_ratio).float().mean().item()))
                actor_losses.append(float(loss_a.detach().item()))
                entropies.append(float(entropy.mean().item()))
            if kls and float(np.mean(kls[-5:])) > 1.5 * float(cfg.target_kl):
                stopped_early = True
                break

        stats = {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "kl": float(np.mean(kls)) if kls else 0.0,
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "kl_early_stop": float(stopped_early),
            "actor_lr": float(cur_actor_lr),
            "critic_lr": float(cur_critic_lr),
            "entropy_coef": float(cur_entropy_coef),
            "anneal_progress": float(progress_fraction),
            "value_norm_enabled": float(self.value_norm is not None),
            "vnorm_mean": (float(self.value_norm.mean.item()) if self.value_norm is not None else 0.0),
            "vnorm_std": (float(self.value_norm.std().item()) if self.value_norm is not None else 0.0),
            "rollout_steps": float(steps),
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
            "critic_opt": self.critic_opt.state_dict(),
            "value_norm": (self.value_norm.state_dict() if self.value_norm is not None else None),
            "update_count": self._update_count,
            "extra": dict(extra or {}),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "MAPPOAgent":
        payload = torch.load(Path(path), map_location=device)
        if payload.get("algorithm") != cls.name:
            raise ValueError(f"checkpoint algorithm {payload.get('algorithm')!r} != {cls.name!r}")
        cfg = MAPPOConfig(**payload["config"])
        spec = EnvSpec(**payload["spec"])
        agent = cls(cfg, spec, device=device)
        agent.actor.load_state_dict(payload["actor"])
        agent.critic.load_state_dict(payload["critic"])
        agent.actor_opt.load_state_dict(payload["actor_opt"])
        agent.critic_opt.load_state_dict(payload["critic_opt"])
        if agent.value_norm is not None and payload.get("value_norm"):
            agent.value_norm.load_state_dict(payload["value_norm"])
        agent._update_count = int(payload.get("update_count", 0))
        return agent


__all__ = ["MAPPOAgent"]
