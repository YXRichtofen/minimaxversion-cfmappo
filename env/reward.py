# -*- coding: utf-8 -*-
"""Native two-channel environment reward.

The reward is computed directly from measured outcomes of the executed action:
the critic in CF-MAPPO fits the unscaled ``[energy_raw, soc_raw]`` vector and
the shared scalar used by single-objective algorithms is
``(energy_raw + soc_raw) / reward_scale``.  There is no post-hoc split of a
scalar reward through string-keyed diagnostics.

Channel split (matching the reference configuration):

* energy: band/physical voltage cost, solver failure, brake-resistor energy,
  regenerative capture, local support, duty and the fixed-relative envelope;
* SOC: variance, terminal gap, centre deficit, allocation alignment, SOC
  progress, centre spread, mean-SOC progress, reserve charge credit and the
  mean-reserve floor with an episode-adaptive multiplier.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import RewardConfig


@dataclass
class StepMeasurement:
    """Everything the reward needs from one physical step."""

    voltages_v: np.ndarray            # substation voltages after the action
    pre_action_voltages_v: np.ndarray  # no-storage voltage at the same instant
    reference_voltages_v: np.ndarray   # fixed-threshold reference, same instant
    soc_before: np.ndarray
    soc_after: np.ndarray
    executed_power_w: np.ndarray
    brake_power_w: float
    reference_brake_power_w: float
    capture_power_w: float
    traction_power_w: float
    total_rating_w: float
    dt: float
    valid: bool
    residual_w: float
    terminal: bool
    initial_mean_soc: float


@dataclass
class RewardBreakdown:
    """Reward channels plus per-term diagnostics."""

    energy_raw: float
    soc_raw: float
    scalar_reward: float
    diagnostics: dict[str, float] = field(default_factory=dict)


@dataclass
class RewardState:
    """Episode-adaptive state.

    ``reserve_lambda`` is intentionally *not* reset per episode: the legacy
    design updates it once at the terminal step and carries it across
    episodes so a persistently violated reserve floor becomes gradually more
    expensive.  ``brake_gap_j`` is the signed cumulative braking-resistor
    energy gap used by the potential-shaping term.
    """

    reserve_lambda: float = 1.0
    brake_gap_j: float = 0.0

    def reset(self) -> None:
        # New episode: reset only the potential state, keep the multiplier.
        self.brake_gap_j = 0.0


class RewardFunction:
    """Stateless term maths + a small mutable episode state."""

    def __init__(self, cfg: RewardConfig) -> None:
        self.cfg = cfg
        self.state = RewardState()

    def reset(self) -> None:
        self.state.reset()

    # ------------------------------------------------------------------
    def __call__(self, m: StepMeasurement, update_lambda: bool = True) -> RewardBreakdown:
        cfg = self.cfg
        v = np.asarray(m.voltages_v, dtype=float).reshape(-1)
        v_pre = np.asarray(m.pre_action_voltages_v, dtype=float).reshape(-1)
        v_ref = np.asarray(m.reference_voltages_v, dtype=float).reshape(-1)
        before = np.asarray(m.soc_before, dtype=float).reshape(-1)
        after = np.asarray(m.soc_after, dtype=float).reshape(-1)
        power = np.asarray(m.executed_power_w, dtype=float).reshape(-1)
        rating = max(float(m.total_rating_w), 1.0)
        station_rating = rating / max(len(v), 1)
        valid = bool(m.valid)

        diag: dict[str, float] = {}

        # ---------------- energy channel ----------------
        cap = float(cfg.excess_cap_v)
        if valid:
            low_excess = np.minimum(np.maximum(cfg.band_low_v - v, 0.0), cap)
            high_excess = np.minimum(np.maximum(v - cfg.band_high_v, 0.0), cap)
            band_cost = float(np.mean((low_excess / 50.0) ** 2
                                      + cfg.high_band_relief * (high_excess / 50.0) ** 2))
            worst_band = float(np.max(low_excess + high_excess) / 50.0)
            physical_excess = np.minimum(
                np.maximum(cfg.physical_low_v - v, 0.0) + np.maximum(v - cfg.physical_high_v, 0.0), cap)
            physical_cost = float(np.mean((physical_excess / 50.0) ** 2))
            physical_event = float(np.any(physical_excess > 0.0))
            failure_cost = 0.0
        else:
            band_cost = worst_band = physical_cost = physical_event = 0.0
            failure_cost = 1.0 + (float(np.clip(abs(m.residual_w) / cfg.residual_scale_w, 0.0, 10.0))
                                  if np.isfinite(m.residual_w) else 10.0)

        brake_cost = max(float(m.brake_power_w), 0.0) / rating
        discharge_cost = max(float(np.sum(np.maximum(-power, 0.0))), 0.0) / rating
        capture_cost = (float(np.clip(max(float(m.capture_power_w), 0.0) / rating, 0.0, 1.0))
                        if valid else 0.0)

        support_cost = 0.0
        duty_cost = 0.0
        if valid and power.size == v.size and v_pre.size == v.size:
            local_need = np.clip((cfg.band_low_v - v_pre) / cfg.support_scale_v, 0.0, 1.0)
            support_cost = float(np.mean(
                np.clip(np.maximum(-power, 0.0) / station_rating, 0.0, 1.0) * local_need))
            midpoint = 0.5 * (cfg.band_low_v + cfg.band_high_v)
            need_discharge = np.clip((midpoint - v_pre) / cfg.duty_scale_v, 0.0, 1.0)
            need_charge = np.clip((v_pre - midpoint) / cfg.duty_scale_v, 0.0, 1.0)
            dis_share = np.clip(np.maximum(-power, 0.0) / station_rating, 0.0, 1.0)
            ch_share = np.clip(np.maximum(power, 0.0) / station_rating, 0.0, 1.0)
            duty_cost = float(np.mean(dis_share * need_discharge + ch_share * need_charge))

        envelope_cost = 0.0
        envelope_worst = 0.0
        if valid and v_ref.size == v.size and np.all(np.isfinite(v_ref)):
            # Same-time fixed-relative envelope (legacy semantics): only
            # stations where the *fixed* reference is outside the nominal
            # deadband define a target, and the tolerated gap is
            # ``envelope_margin_v``.  The cost uses sum + worst, not mean.
            nominal = float(cfg.envelope_nominal_v)
            deadband = float(cfg.envelope_deadband_v)
            tolerance = float(cfg.envelope_margin_v)
            low = v_ref < nominal - deadband
            high = v_ref > nominal + deadband
            deficit = np.where(low, np.maximum(v_ref - tolerance - v, 0.0), 0.0)
            excess = np.where(high, np.maximum(v - v_ref - tolerance, 0.0), 0.0)
            violation = deficit + excess
            envelope_cost = float(violation.sum()) / cfg.envelope_scale_v
            envelope_worst = float(violation.max()) / cfg.envelope_scale_v

        # Cumulative brake-gap potential shaping (legacy): the state is the
        # signed MAPPO-minus-fixed braking-resistor energy, the potential is
        # ``-gain * max(gap, 0) / (rating * dt)``, and the step reward is its
        # change.  The episode sum therefore telescopes to a non-positive
        # final potential and can never pay for excess brake energy.
        previous_gap_j = float(self.state.brake_gap_j)
        current_gap_j = previous_gap_j + (float(m.brake_power_w)
                                          - float(m.reference_brake_power_w)) * m.dt
        scale_j = max(rating * m.dt, 1.0)
        previous_potential = -cfg.cumulative_brake_gap_potential_gain * max(previous_gap_j, 0.0) / scale_j
        current_potential = -cfg.cumulative_brake_gap_potential_gain * max(current_gap_j, 0.0) / scale_j
        brake_gap_term = current_potential - previous_potential
        self.state.brake_gap_j = current_gap_j
        brake_gap_w = float(m.reference_brake_power_w) - float(m.brake_power_w)

        energy_raw = (
            -cfg.band_gain * band_cost
            - cfg.worst_band_gain * worst_band
            - cfg.physical_gain * physical_cost
            - cfg.physical_event_gain * physical_event
            - cfg.solver_failure_gain * failure_cost
            - cfg.brake_gain * brake_cost
            - cfg.discharge_gain * discharge_cost
            + cfg.capture_gain * capture_cost
            + cfg.support_gain * support_cost
            + cfg.duty_gain * duty_cost
            - cfg.relative_envelope_weight * (cfg.envelope_gain * envelope_cost
                                              + cfg.envelope_worst_gain * envelope_worst)
        )

        # ---------------- SOC channel ----------------
        before_var = float(np.var(before)) if before.size else 0.0
        after_var = float(np.var(after)) if after.size else 0.0
        pair_before = float(np.sum((before[:, None] - before[None, :]) ** 2) / 2.0) if before.size else 0.0
        pair_after = float(np.sum((after[:, None] - after[None, :]) ** 2) / 2.0) if after.size else 0.0
        soc_progress = float(np.clip((pair_before - pair_after) / cfg.soc_progress_scale, -2.0, 2.0)) if valid else 0.0
        mean_progress = float(np.clip((np.mean(after) - np.mean(before)) / cfg.mean_soc_scale, -2.0, 2.0)) if valid else 0.0

        variance_cost = after_var / cfg.soc_variance_scale
        terminal_gap_cost = (float(np.ptp(after) / cfg.terminal_gap_scale) if m.terminal else 0.0)

        center = float(m.initial_mean_soc)
        center_deficit = max(center - float(np.mean(after)), 0.0)
        center_deficit_cost = center_deficit ** 2 / cfg.center_deficit_scale
        terminal_center_deficit_cost = center_deficit_cost if m.terminal else 0.0

        spread_before = float(np.mean((before - center) ** 2)) if before.size else 0.0
        spread_after = float(np.mean((after - center) ** 2)) if after.size else 0.0
        spread_progress = (float(np.clip((spread_before - spread_after) / cfg.center_spread_scale, -2.0, 2.0))
                           if valid else 0.0)

        deviations = (np.clip((before - float(np.mean(before))) / cfg.allocation_soc_scale, -1.0, 1.0)
                      if before.size else np.zeros(0))
        discharge_allocation = 0.0
        charge_allocation = 0.0
        if valid and power.size == before.size and before.size:
            dis_w = np.maximum(-power, 0.0)
            ch_w = np.maximum(power, 0.0)
            dis_shares = dis_w / max(float(dis_w.sum()), 0.1 * station_rating)
            ch_shares = ch_w / max(float(ch_w.sum()), 0.1 * station_rating)
            if cfg.discharge_allocation_gain > 0 and m.traction_power_w > 0:
                discharge_allocation = -float(np.mean(np.maximum(-deviations, 0.0) * dis_shares))
            if cfg.charge_allocation_gain > 0 and m.capture_power_w > 0:
                certified = float(np.clip(
                    m.capture_power_w / max(float(np.sum(ch_w)), 1.0), 0.0, 1.0))
                charge_allocation = -certified * float(np.mean(np.maximum(deviations, 0.0) * ch_shares))

        reserve_charge = 0.0
        if valid and power.size == after.size and after.size:
            deficit_soc = max(cfg.reserve_charge_floor_soc - float(np.mean(after)), 0.0)
            severity = float(np.clip(deficit_soc / cfg.reserve_charge_scale_soc, 0.0, 1.0))
            charge_share = float(np.clip(float(np.sum(np.maximum(power, 0.0))) / rating, 0.0, 1.0))
            reserve_charge = severity * charge_share

        mean_after = float(np.mean(after))
        reserve_deficit = max(cfg.mean_reserve_floor - mean_after, 0.0)
        # Soft saturation (legacy v223/v240 process term): ratio / (1 + ratio).
        reserve_ratio = reserve_deficit / cfg.mean_reserve_scale
        reserve_process = reserve_ratio / (1.0 + reserve_ratio)
        reserve_terminal = (min(reserve_deficit / cfg.mean_reserve_terminal_scale,
                                cfg.mean_reserve_terminal_cap) if m.terminal else 0.0)
        lam = float(self.state.reserve_lambda)

        soc_raw = (
            -cfg.soc_variance_gain * variance_cost
            - cfg.terminal_gap_gain * terminal_gap_cost
            - cfg.center_deficit_gain * center_deficit_cost
            - cfg.terminal_center_deficit_gain * terminal_center_deficit_cost
            + cfg.discharge_allocation_gain * discharge_allocation
            + cfg.charge_allocation_gain * charge_allocation
            + cfg.soc_progress_gain * soc_progress
            + cfg.center_spread_gain * spread_progress
            + cfg.mean_soc_gain * mean_progress
            + cfg.reserve_charge_gain * reserve_charge
            - lam * (cfg.mean_reserve_process_gain * reserve_process
                     + cfg.mean_reserve_terminal_gain * reserve_terminal)
            + brake_gap_term
        )

        # The multiplier is updated once per episode (terminal step) and then
        # persists into the next episode.  Validation rollouts pass
        # ``update_lambda=False`` so evaluation never changes training state.
        if m.terminal and update_lambda:
            self.state.reserve_lambda = (
                min(lam * cfg.adaptive_reserve_grow, cfg.adaptive_reserve_cap)
                if mean_after < cfg.mean_reserve_floor
                else max(lam * cfg.adaptive_reserve_decay, 1.0))

        scalar = (energy_raw + soc_raw) / cfg.reward_scale
        diag.update({
            "energy_raw": float(energy_raw),
            "soc_raw": float(soc_raw),
            "scalar_reward": float(scalar),
            "band_cost": band_cost,
            "worst_band_cost": worst_band,
            "physical_cost": physical_cost,
            "physical_event": physical_event,
            "solver_failure_cost": failure_cost,
            "brake_cost": brake_cost,
            "discharge_cost": discharge_cost,
            "capture_cost": capture_cost,
            "support_cost": support_cost,
            "duty_cost": duty_cost,
            "envelope_cost": envelope_cost,
            "envelope_worst": envelope_worst,
            "soc_variance_cost": variance_cost,
            "terminal_gap_cost": terminal_gap_cost,
            "center_deficit_cost": center_deficit_cost,
            "terminal_center_deficit_cost": terminal_center_deficit_cost,
            "discharge_allocation": discharge_allocation,
            "charge_allocation": charge_allocation,
            "soc_progress": soc_progress,
            "center_spread_progress": spread_progress,
            "mean_soc_progress": mean_progress,
            "reserve_charge": reserve_charge,
            "reserve_process": reserve_process,
            "reserve_terminal": reserve_terminal,
            "reserve_lambda": lam,
            "reserve_deficit_soc": reserve_deficit,
            "brake_gap_w": brake_gap_w,
            "brake_gap_j": self.state.brake_gap_j,
            "brake_gap_potential_kwh": self.state.brake_gap_j / 3.6e6,
            "valid": float(valid),
            "soc_mean": mean_after,
            "soc_gap": float(np.ptp(after)) if after.size else 0.0,
            "soc_std": float(np.std(after)) if after.size else 0.0,
            "v_min": float(np.min(v)) if v.size else 0.0,
            "v_max": float(np.max(v)) if v.size else 0.0,
        })
        return RewardBreakdown(float(energy_raw), float(soc_raw), float(scalar), diag)


__all__ = ["RewardBreakdown", "RewardFunction", "RewardState", "StepMeasurement"]
