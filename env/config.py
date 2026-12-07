# -*- coding: utf-8 -*-
"""Typed environment configuration.

Everything the environment needs is described by dataclasses so that:

* ``configs/env/default.yaml`` is the single shared source of physical,
  controller and reward settings (fair comparison across algorithms);
* an algorithm YAML can never leak simulator/reward settings;
* unknown or historical keys are rejected instead of silently ignored.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Type

import yaml


class ConfigError(ValueError):
    """Raised when a YAML config contains unknown or invalid settings."""


@dataclass(frozen=True)
class SimRunConfig:
    """Simulation window and decision cadence."""

    total_time_s: float = 1280.0
    decision_interval_s: float = 1.0
    initial_soc: tuple[float, ...] = (0.8, 0.6, 0.4)
    seed: int = 101
    validation_episodes: int = 1


@dataclass(frozen=True)
class DirectControlConfig:
    """Learned direct-power decoder, guard rails and reserve anchor."""

    baseline_action: float = 0.5
    ramp_ratio_per_s: float = 1.0       # p.u. of rated power per second
    low_voltage_guard_v: float = 1500.0  # no charging at/below this voltage
    high_voltage_guard_v: float = 1700.0  # no discharging at/above this voltage
    charge_safety_floor_v: float = 1540.0  # converter charge floor (power flow)
    discharge_safety_ceiling_v: float = 1800.0  # converter discharge ceiling
    reserve_floor_soc: float = 0.52
    reserve_max_drop: float = 0.06
    reserve_release_start_v: float = 1530.0
    reserve_release_full_v: float = 1460.0
    emergency_debt: float = 0.21


@dataclass(frozen=True)
class FixedThresholdControlConfig:
    """Fixed-threshold reference controller (the comparison baseline)."""

    charge_start_v: float = 1660.0
    charge_full_v: float = 1708.0
    discharge_start_v: float = 1540.0
    discharge_full_v: float = 1490.0
    power_limit_ratio: float = 1.0


@dataclass(frozen=True)
class RewardConfig:
    """Native two-channel reward.

    ``scalar_reward = (energy_raw + soc_raw) / reward_scale``; the critic in
    CF-MAPPO fits the unscaled ``[energy_raw, soc_raw]`` vector.
    """

    reward_scale: float = 20.0

    # energy / voltage channel
    band_low_v: float = 1540.0
    band_high_v: float = 1660.0
    band_gain: float = 12.0
    high_band_relief: float = 1.0
    excess_cap_v: float = 250.0
    worst_band_gain: float = 3.0
    physical_low_v: float = 1400.0
    physical_high_v: float = 1800.0
    physical_gain: float = 20.0
    physical_event_gain: float = 20.0
    solver_failure_gain: float = 12.0
    residual_scale_w: float = 1.0e5
    brake_gain: float = 6.0
    discharge_gain: float = 0.0
    capture_gain: float = 12.0
    support_gain: float = 3.0
    support_scale_v: float = 20.0
    duty_gain: float = 1.5
    duty_scale_v: float = 60.0
    relative_envelope_weight: float = 0.25
    envelope_nominal_v: float = 1600.0
    envelope_gain: float = 3.0
    envelope_worst_gain: float = 1.0
    envelope_margin_v: float = 5.0
    envelope_scale_v: float = 10.0
    envelope_deadband_v: float = 5.0

    # SOC channel
    soc_variance_gain: float = 0.12
    soc_variance_scale: float = 0.01
    terminal_gap_gain: float = 8.0
    terminal_gap_scale: float = 0.1
    center_deficit_gain: float = 0.03
    center_deficit_scale: float = 0.01
    terminal_center_deficit_gain: float = 6.0
    discharge_allocation_gain: float = 1.5
    charge_allocation_gain: float = 1.0
    allocation_soc_scale: float = 0.2
    soc_progress_gain: float = 1.0
    soc_progress_scale: float = 0.01
    center_spread_gain: float = 1.5
    center_spread_scale: float = 0.01
    mean_soc_gain: float = 0.1
    mean_soc_scale: float = 0.001
    reserve_charge_gain: float = 4.0
    reserve_charge_floor_soc: float = 0.52
    reserve_charge_scale_soc: float = 0.05
    mean_reserve_floor: float = 0.40
    mean_reserve_process_gain: float = 3.0
    mean_reserve_terminal_gain: float = 6.0
    mean_reserve_scale: float = 0.03
    mean_reserve_terminal_scale: float = 0.05
    mean_reserve_terminal_cap: float = 3.0
    adaptive_reserve_grow: float = 1.2
    adaptive_reserve_decay: float = 0.85
    adaptive_reserve_cap: float = 4.0
    cumulative_brake_gap_potential_gain: float = 2.0


@dataclass(frozen=True)
class EnvConfig:
    """Full environment specification."""

    scenario: str = ""
    simulator: SimRunConfig = field(default_factory=SimRunConfig)
    controller_mode: str = "direct"  # direct | threshold
    direct: DirectControlConfig = field(default_factory=DirectControlConfig)
    threshold: FixedThresholdControlConfig = field(default_factory=FixedThresholdControlConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    # observation / state scaling
    rated_voltage_v: float = 1600.0
    stable_band_percent: float = 3.0
    voltage_min_v: float = 1400.0
    voltage_max_v: float = 1800.0
    power_limit_ratio: float = 1.0
    preview_radius_m: float = 3000.0
    brake_preview_horizon_s: float = 2.0
    regen_forecast_horizons_s: tuple[float, ...] = (1.0, 3.0, 5.0)

    # regenerative-source gate: by default an ESS may charge only from
    # verified train regeneration; setting allow_grid_charge=True disables the
    # gate and grid_charge_audit=True keeps the counterfactual audit.
    allow_grid_charge: bool = False
    grid_charge_audit: bool = False
    grid_charge_tolerance_w: float = 100.0
    grid_charge_rel_tolerance: float = 0.001
    regen_gate_iterations: int = 0
    coordinate_gate_iterations: int = 5
    local_regen_radius_m: float = 2200.0

    # Ground overvoltage protection device (OVPD): one shunt sink per
    # substation node, open below ovpd_turn_on_v and reaching
    # ovpd_rated_power_w at ovpd_ceiling_v.  Without it the finite onboard
    # brake resistor is the only overvoltage sink and the surplus
    # regenerative power has nowhere to go.
    ovpd_enabled: bool = True
    ovpd_rated_power_w: float = 4.0e6
    ovpd_turn_on_v: float = 1800.0
    ovpd_ceiling_v: float = 2200.0


def _coerce(example: Any, value: Any, path: str) -> Any:
    """Coerce a YAML scalar/list using the dataclass default as the type tag."""
    try:
        if isinstance(example, tuple):
            return tuple(float(v) for v in value)
        if isinstance(example, bool):
            return bool(value)
        if isinstance(example, int):
            return int(value)
        if isinstance(example, float):
            return float(value)
        return str(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid value for {path}: {value!r} ({exc})") from exc


def _load_section(cls: Type, data: dict[str, Any], path: str) -> Any:
    """Build frozen dataclass ``cls`` from ``data``, rejecting unknown keys."""
    if not isinstance(data, dict):
        raise ConfigError(f"section {path!r} must be a mapping")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f"unknown key(s) in {path}: {unknown}; allowed: {sorted(known)}")
    values = {f.name: getattr(cls(), f.name) for f in fields(cls)}
    for key, value in data.items():
        values[key] = _coerce(values[key], value, f"{path}.{key}")
    return cls(**values)


def load_env_config(path: str | Path) -> EnvConfig:
    """Load and strictly validate an environment YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError("env config root must be a mapping")
    scenario = raw.pop("scenario", "")
    if not scenario:
        raise ConfigError("env config must define 'scenario'")
    sections = {
        "simulator": SimRunConfig,
        "direct": DirectControlConfig,
        "threshold": FixedThresholdControlConfig,
        "reward": RewardConfig,
    }
    values: dict[str, Any] = {"scenario": str(scenario)}
    known = {f.name: f for f in fields(EnvConfig)}
    for key, value in raw.items():
        if key in sections:
            values[key] = _load_section(sections[key], value, key)
        elif key in known and not isinstance(value, dict):
            values[key] = _coerce(getattr(EnvConfig(), key), value, key)
        else:
            raise ConfigError(f"unknown key {key!r}")
    cfg = EnvConfig(**values)
    if cfg.controller_mode not in {"direct", "threshold"}:
        raise ConfigError("controller_mode must be 'direct' or 'threshold'")
    if len(cfg.simulator.initial_soc) == 0:
        raise ConfigError("simulator.initial_soc must not be empty")
    return cfg


def describe(cfg: EnvConfig) -> dict[str, Any]:
    """JSON-friendly description used in run metadata."""
    return {
        "scenario": cfg.scenario,
        "controller_mode": cfg.controller_mode,
        "simulator": {f.name: getattr(cfg.simulator, f.name) for f in fields(cfg.simulator)},
        "reward_scale": cfg.reward.reward_scale,
        "objective_names": ("energy", "soc"),
    }


__all__ = [
    "ConfigError",
    "DirectControlConfig",
    "EnvConfig",
    "FixedThresholdControlConfig",
    "RewardConfig",
    "SimRunConfig",
    "describe",
    "load_env_config",
]
