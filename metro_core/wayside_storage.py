# -*- coding: utf-8 -*-
"""Wayside supercapacitor energy-storage model for the DC traction network."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class WaysideSupercapacitor:
    """Threshold-controlled wayside supercapacitor system.

    Sign convention for ``network_power``:
        * positive: storage absorbs power from the DC traction network and charges;
        * negative: storage injects power into the DC traction network and discharges.

    The internal energy is represented by ``E = 0.5*C*Uc²`` and ``SOC = E/Emax``.
    The model enforces converter power rating, SOC limits and charge/discharge
    efficiency in every time step.
    """

    ess_id: int
    position: float
    cfg: object
    node_id: str | None = None

    name: str = field(init=False)
    rated_power: float = field(init=False)
    capacitance: float = field(init=False)
    cap_voltage_max: float = field(init=False)
    soc_min: float = field(init=False)
    soc_max: float = field(init=False)
    eta_ch: float = field(init=False)
    eta_dis: float = field(init=False)
    charge_start_voltage: float = field(init=False)
    charge_full_voltage: float = field(init=False)
    discharge_start_voltage: float = field(init=False)
    discharge_full_voltage: float = field(init=False)

    soc: float = field(init=False)
    cap_voltage: float = field(init=False)
    energy_j: float = field(init=False)
    energy_max_j: float = field(init=False)
    network_power: float = 0.0
    terminal_voltage: float = float("nan")

    time_history: List[float] = field(default_factory=list)
    voltage_history: List[float] = field(default_factory=list)
    power_history: List[float] = field(default_factory=list)
    soc_history: List[float] = field(default_factory=list)
    energy_kwh_history: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.name = f"SC_{self.ess_id}"
        self.position = float(self.position)
        self.rated_power = float(self.cfg.ESS_RATED_POWER)
        self.capacitance = float(self.cfg.ESS_CAPACITANCE)
        self.cap_voltage_max = float(self.cfg.ESS_MAX_CAP_VOLTAGE)
        self.soc_min = float(self.cfg.ESS_SOC_MIN)
        self.soc_max = float(self.cfg.ESS_SOC_MAX)
        self.eta_ch = float(self.cfg.ESS_CHARGE_EFFICIENCY)
        self.eta_dis = float(self.cfg.ESS_DISCHARGE_EFFICIENCY)
        self.charge_start_voltage = float(self.cfg.ESS_CHARGE_START_VOLTAGE)
        self.charge_full_voltage = float(self.cfg.ESS_CHARGE_FULL_VOLTAGE)
        self.discharge_start_voltage = float(self.cfg.ESS_DISCHARGE_START_VOLTAGE)
        self.discharge_full_voltage = float(self.cfg.ESS_DISCHARGE_FULL_VOLTAGE)

        self.energy_max_j = 0.5 * self.capacitance * self.cap_voltage_max ** 2
        self.soc = float(self.cfg.ESS_SOC_INIT)
        self.energy_j = self._energy_from_soc(self.soc)
        self.cap_voltage = self._cap_voltage_from_energy(self.energy_j)

    @property
    def energy_kwh(self) -> float:
        return self.energy_j / 3.6e6

    def reset(self) -> None:
        self.soc = float(self.cfg.ESS_SOC_INIT)
        self.energy_j = self._energy_from_soc(self.soc)
        self.cap_voltage = self._cap_voltage_from_energy(self.energy_j)
        self.network_power = 0.0
        self.terminal_voltage = float("nan")
        self.time_history.clear()
        self.voltage_history.clear()
        self.power_history.clear()
        self.soc_history.clear()
        self.energy_kwh_history.clear()

    def compute_network_power(self, terminal_voltage: float, dt: float) -> float:
        """Return feasible converter power for the current network voltage."""
        v = float(terminal_voltage)
        dt = max(float(dt), 1e-9)

        target_power = 0.0
        if v >= self.charge_start_voltage and self.soc < self.soc_max:
            span = max(self.charge_full_voltage - self.charge_start_voltage, 1e-9)
            ratio = np.clip((v - self.charge_start_voltage) / span, 0.0, 1.0)
            target_power = self.rated_power * ratio
        elif v <= self.discharge_start_voltage and self.soc > self.soc_min:
            span = max(self.discharge_start_voltage - self.discharge_full_voltage, 1e-9)
            ratio = np.clip((self.discharge_start_voltage - v) / span, 0.0, 1.0)
            target_power = -self.rated_power * ratio

        return float(self.apply_soc_taper(self._limit_by_energy(target_power, dt)))

    def update_state(self, terminal_voltage: float, network_power: float, dt: float, current_time: float) -> None:
        """Apply a time-step energy update and append histories."""
        p = float(self._limit_by_energy(network_power, max(float(dt), 1e-9)))
        if p >= 0.0:
            self.energy_j += p * float(dt) * self.eta_ch
        else:
            self.energy_j += p * float(dt) / self.eta_dis

        self.energy_j = float(np.clip(self.energy_j, self._energy_from_soc(self.soc_min), self._energy_from_soc(self.soc_max)))
        self.soc = float(np.clip(self.energy_j / self.energy_max_j, 0.0, 1.0))
        self.cap_voltage = self._cap_voltage_from_energy(self.energy_j)
        self.network_power = p
        self.terminal_voltage = float(terminal_voltage)

        self.time_history.append(float(current_time))
        self.voltage_history.append(float(terminal_voltage))
        self.power_history.append(p)
        self.soc_history.append(self.soc)
        self.energy_kwh_history.append(self.energy_kwh)

    def _limit_by_energy(self, target_power: float, dt: float) -> float:
        """Clamp a power request to what the stored energy allows in one step.

        This method is deliberately **idempotent**.  It is called several times
        per physical step (command formation, the pre-flow energy limit and
        :meth:`update_state`) as an invariant check, and every call must return
        the same value for the same input.  Only the rating clip and the energy
        headroom are applied here.

        The SOC taper is command shaping, not an energy limit, so it lives in
        :meth:`apply_soc_taper` and must be applied exactly once per step.
        Folding it into this method made the repeated calls compound
        multiplicatively (taper^k), so the power flow solved with t^3*p while
        the ESS integrated t^4*p.
        """
        p = float(np.clip(target_power, -self.rated_power, self.rated_power))
        e_min = self._energy_from_soc(self.soc_min)
        e_max = self._energy_from_soc(self.soc_max)

        if p > 0.0:
            # Energy added to capacitor = P_network * eta_ch * dt.
            max_charge_power = max(0.0, (e_max - self.energy_j) / (self.eta_ch * dt))
            p = min(p, max_charge_power)
        elif p < 0.0:
            # Energy removed from capacitor = P_network / eta_dis * dt, where P is negative.
            max_discharge_power = max(0.0, (self.energy_j - e_min) * self.eta_dis / dt)
            p = max(p, -max_discharge_power)
        return float(p)

    def apply_soc_taper(self, power: float) -> float:
        """Scale a command down near the SOC limits to avoid chattering.

        Call this exactly once per physical step, where the converter command
        is formed.  It is intentionally separate from :meth:`_limit_by_energy`
        because that method runs repeatedly as an invariant check and must stay
        idempotent.
        """
        p = float(power)
        if p > 0.0:
            soc_margin = max(0.0, self.soc_max - self.soc)
            p *= float(np.clip(soc_margin / 0.03, 0.0, 1.0))
        elif p < 0.0:
            soc_margin = max(0.0, self.soc - self.soc_min)
            p *= float(np.clip(soc_margin / 0.03, 0.0, 1.0))
        return float(p)

    def _energy_from_soc(self, soc: float) -> float:
        return float(np.clip(soc, 0.0, 1.0) * self.energy_max_j)

    def _cap_voltage_from_energy(self, energy_j: float) -> float:
        return float(np.sqrt(max(0.0, 2.0 * energy_j / self.capacitance)))
