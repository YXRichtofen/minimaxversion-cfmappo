# -*- coding: utf-8 -*-
"""ESS controllers.

The controller owns the action -> converter-power decoder.  It is independent
of any learning algorithm: an algorithm only produces actions, and the
controller turns them into physically feasible network-power commands.

* :class:`DirectESSController`  — learned direct power (default, ``direct``)
* :class:`FixedThresholdController` — the voltage-threshold baseline

Both implement :class:`ControllerProtocol` and are selected by
``controller_mode`` in ``configs/env/default.yaml``.
"""
from __future__ import annotations

from typing import Any, List, Protocol, runtime_checkable

import numpy as np

from .config import DirectControlConfig, FixedThresholdControlConfig


@runtime_checkable
class ControllerProtocol(Protocol):
    """Contract required by :class:`env.power_network.EnvPowerNetworkAdapter`."""

    last_metrics: dict[str, float]

    def reset(self) -> None: ...

    def set_action(self, action: np.ndarray) -> None: ...

    def update(self, current_time: float, storage_units: List[Any], state: dict[str, Any]) -> None: ...


class DirectESSController:
    """Decode a normalised action into a signed ESS power request.

    ``action`` in ``[0, 1]``; ``0.5`` means idle, above 0.5 charges and below
    0.5 discharges.  The decoder applies, in order: rated-power scaling, the
    no-train idle gate, local voltage guards, the reserve anchor, the converter
    ramp limit and the storage energy limits.
    """

    def __init__(self, cfg: DirectControlConfig, *, rated_voltage_v: float,
                 power_limit_ratio: float = 1.0, allow_grid_charge: bool = False,
                 grid_charge_audit: bool = False, grid_tolerance_w: float = 100.0,
                 grid_rel_tolerance: float = 0.001, regen_gate_iterations: int = 0,
                 coordinate_gate_iterations: int = 5,
                 coordinate_gate_radius_m: float = 2200.0) -> None:
        self.cfg = cfg
        self.rated_voltage_v = float(rated_voltage_v)
        self.power_limit_ratio = float(power_limit_ratio)
        self.allow_grid_charge = bool(allow_grid_charge)
        self.grid_charge_audit = bool(grid_charge_audit)
        self.grid_tolerance_w = float(grid_tolerance_w)
        self.grid_rel_tolerance = float(grid_rel_tolerance)
        self.regen_gate_iterations = int(regen_gate_iterations)
        self.coordinate_gate_iterations = int(coordinate_gate_iterations)
        self.coordinate_gate_radius_m = float(coordinate_gate_radius_m)
        self.action = np.zeros(0, dtype=float)
        self.prev_command = np.zeros(0, dtype=float)
        self.last_metrics: dict[str, float] = {}
        self.active_train_count = 0
        self._n = 0
        self._anchor_reference_soc = float("nan")

    def reset(self, n_agents: int | None = None) -> None:
        if n_agents is not None:
            self._n = int(n_agents)
        n = self._n
        self.action = np.full(n, self.cfg.baseline_action, dtype=float)
        self.prev_command = np.zeros(n, dtype=float)
        self.last_metrics = {}
        self.active_train_count = 0
        self._anchor_reference_soc = float("nan")

    def set_action(self, action: np.ndarray) -> None:
        arr = np.asarray(action, dtype=float).reshape(-1)
        self.action = np.clip(arr, 0.0, 1.0)

    def _energy_at_soc(self, unit: Any, soc: float) -> float:
        return float(np.clip(soc, 0.0, 1.0) * float(unit.energy_max_j))

    def update(self, current_time: float, storage_units: List[Any], state: dict[str, Any]) -> None:
        if not storage_units:
            return
        n = len(storage_units)
        if self.action.size != n:
            self.action = np.full(n, self.cfg.baseline_action, dtype=float)
            self.prev_command = np.zeros(n, dtype=float)
        dt = max(float(state.get("dt", 1.0) or 1.0), 1e-9)
        self.active_train_count = len(state.get("active_trains", []))
        last = state.get("last_power_flow") or {}
        storage_voltages = np.asarray(last.get("storage_voltages", []), dtype=float)
        rated = np.asarray([float(unit.rated_power) for unit in storage_units], dtype=float)

        raw = np.clip(2.0 * self.action - 1.0, -1.0, 1.0)      # + charge / - discharge
        target = raw * rated * self.power_limit_ratio

        for i, unit in enumerate(storage_units):
            v_local = float(storage_voltages[i]) if i < storage_voltages.size else self.rated_voltage_v
            if not np.isfinite(v_local):
                v_local = self.rated_voltage_v
            power = float(target[i])

            # No online train: the ESS has nothing to serve at this instant.
            if self.active_train_count == 0:
                power = 0.0

            # Local extreme-voltage guard.
            if power > 0.0 and v_local <= self.cfg.low_voltage_guard_v:
                power = 0.0
            if power < 0.0 and v_local >= self.cfg.high_voltage_guard_v:
                power = 0.0

            # Reserve anchor (legacy v277): floor = max(declared floor,
            # episode-start capacity-weighted mean SOC - allowed drop).  The
            # emergency debt is released linearly as local voltage collapses.
            if not np.isfinite(self._anchor_reference_soc):
                weights = np.asarray([max(float(u.energy_max_j), 1.0) for u in storage_units],
                                     dtype=float)
                soc_now = np.asarray([float(u.soc) for u in storage_units], dtype=float)
                self._anchor_reference_soc = float(np.average(soc_now, weights=weights))
            anchor_soc = max(float(self.cfg.reserve_floor_soc),
                             self._anchor_reference_soc - float(self.cfg.reserve_max_drop))
            release = float(np.clip(
                (self.cfg.reserve_release_start_v - v_local)
                / max(self.cfg.reserve_release_start_v - self.cfg.reserve_release_full_v, 1.0),
                0.0, 1.0))
            allowed_floor = max(0.0, anchor_soc - self.cfg.emergency_debt * release)
            if power < 0.0:
                available_j = float(unit.energy_j) - self._energy_at_soc(unit, allowed_floor)
                max_discharge_w = max(0.0, available_j) * float(unit.eta_dis) / dt
                power = max(power, -max_discharge_w)

            # Converter ramp limit (p.u. of rated power per second).
            max_delta = float(rated[i]) * float(self.cfg.ramp_ratio_per_s) * dt
            prev = float(self.prev_command[i]) if self.prev_command.size == n else 0.0
            power = float(np.clip(power, prev - max_delta, prev + max_delta))

            # Converter rating and energy headroom (idempotent), then the
            # SOC taper exactly once.  The taper must not be re-applied by the
            # later energy-limit passes in the power network, or it compounds.
            power = float(unit.apply_soc_taper(unit._limit_by_energy(power, dt)))
            self.prev_command[i] = power

            # Switch the solver from its threshold rule to this command and
            # keep only the hard safety bounds in its voltage limiter.
            unit.direct_power_w = power
            unit.converter_continuous_mode = True
            unit.converter_charge_floor_v = float(max(self.cfg.charge_safety_floor_v, 0.0))
            unit.converter_discharge_ceiling_v = float(self.cfg.discharge_safety_ceiling_v)
            # Regenerative-source gate: by default only verified train
            # regeneration may charge; allow_grid_charge disables that gate.
            unit.regen_only_charge_gate = not self.allow_grid_charge
            unit.grid_charge_audit = self.grid_charge_audit
            unit.grid_charge_tolerance_w = self.grid_tolerance_w
            unit.grid_charge_rel_tolerance = self.grid_rel_tolerance
            unit.regen_gate_iterations = self.regen_gate_iterations
            unit.coordinate_gate_iterations = self.coordinate_gate_iterations
            unit.coordinate_gate_radius_m = self.coordinate_gate_radius_m

        self.last_metrics = {
            "active_train_count": float(self.active_train_count),
            "action_mean": float(np.mean(self.action)),
            "command_mean_w": float(np.mean(self.prev_command)) if n else 0.0,
        }

    def command_power(self) -> np.ndarray:
        return np.asarray(self.prev_command, dtype=float).copy()


class FixedThresholdController:
    """Voltage-threshold baseline: charge high, discharge low.

    The actual power is computed by ``WaysideSupercapacitor.compute_network_power``
    from the thresholds installed here, exactly like the original reference.
    """

    def __init__(self, cfg: FixedThresholdControlConfig) -> None:
        self.cfg = cfg
        self.last_metrics: dict[str, float] = {}

    def reset(self) -> None:
        self.last_metrics = {}

    def set_action(self, action: np.ndarray) -> None:  # pragma: no cover - unused
        return None

    def update(self, current_time: float, storage_units: List[Any], state: dict[str, Any]) -> None:
        for unit in storage_units:
            unit.direct_power_w = None
            unit.charge_start_voltage = float(self.cfg.charge_start_v)
            unit.charge_full_voltage = float(self.cfg.charge_full_v)
            unit.discharge_start_voltage = float(self.cfg.discharge_start_v)
            unit.discharge_full_voltage = float(self.cfg.discharge_full_v)
            original = float(getattr(unit, "_original_rated_power", unit.rated_power))
            unit._original_rated_power = original
            unit.rated_power = original * float(self.cfg.power_limit_ratio)
        self.last_metrics = {}


def build_controller(cfg: Any, *, rated_voltage_v: float, power_limit_ratio: float) -> ControllerProtocol:
    """Factory used by :class:`env.metro_env.MetroESSEnv`."""
    mode = str(getattr(cfg, "controller_mode", "direct"))
    if mode == "direct":
        return DirectESSController(
            cfg.direct, rated_voltage_v=rated_voltage_v,
            power_limit_ratio=power_limit_ratio,
            allow_grid_charge=bool(getattr(cfg, "allow_grid_charge", False)),
            grid_charge_audit=bool(getattr(cfg, "grid_charge_audit", False)),
            grid_tolerance_w=float(getattr(cfg, "grid_charge_tolerance_w", 100.0)),
            grid_rel_tolerance=float(getattr(cfg, "grid_charge_rel_tolerance", 0.001)),
            regen_gate_iterations=int(getattr(cfg, "regen_gate_iterations", 0)),
            coordinate_gate_iterations=int(getattr(cfg, "coordinate_gate_iterations", 5)),
            coordinate_gate_radius_m=float(getattr(cfg, "local_regen_radius_m", 2200.0)),
        )
    if mode == "threshold":
        return FixedThresholdController(cfg.threshold)
    raise ValueError(f"unknown controller_mode: {mode!r}")


__all__ = [
    "ControllerProtocol",
    "DirectESSController",
    "FixedThresholdController",
    "build_controller",
]
