# -*- coding: utf-8 -*-
"""
config.py

Clean configuration for the urban rail train + DC traction power model with
wayside supercapacitor energy storage.  No reinforcement-learning or legacy
experiment switches are kept in this project.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # ------------------------------------------------------------------
    # 1. Simulation controls
    # ------------------------------------------------------------------
    TOTAL_TIME: float = 1000.0        # s
    DT: float = 1.0                   # s
    POWER_MODE: str = "DISTRIBUTED_DC_WITH_WAYSIDE_SC"

    # ------------------------------------------------------------------
    # 2. Line and timetable
    # ------------------------------------------------------------------
    STATION_DISTANCES: List[float] = field(default_factory=lambda: [3000.0, 2200.0, 1800.0, 2500.0, 3500.0])
    HEADWAY_SCHEDULE: List[List[float]] = field(default_factory=lambda: [[0.0, 2400.0, 180.0]])
    SUBSTATION_POSITIONS: List[float] = field(default_factory=lambda: [0.0, 3000.0, 6000.0, 9000.0, 13000.0])

    DEPARTURE_MODE: str = "AUTO"
    UP_TRAIN_COUNT: int = 1
    UP_FIRST_START: float = 10.0
    UP_HEADWAY: float = 150.0
    DOWN_TRAIN_COUNT: int = 0
    DOWN_FIRST_START: float = 100.0
    DOWN_HEADWAY: float = 150.0
    UP_DEPARTURE_LIST: List[float] = field(default_factory=list)
    DOWN_DEPARTURE_LIST: List[float] = field(default_factory=list)

    # ------------------------------------------------------------------
    # 3. Train dynamics
    # ------------------------------------------------------------------
    TRAIN_MASS: float = 200_000.0     # kg
    MAX_SPEED: float = 22.22          # m/s, about 80 km/h
    DWELL_TIME: float = 30.0          # s
    MAX_TRAC_ACC: float = 0.8         # m/s², traction effort acceleration
    MAX_SERV_DEC: float = -1.0        # m/s², service braking effort acceleration
    MIN_SAFETY_MARGIN: float = 150.0  # m

    DAVIS_A: float = 0.015            # m/s² equivalent rolling resistance
    DAVIS_B: float = 0.0005
    DAVIS_C: float = 0.000015
    ETA_TRACTION: float = 0.88
    ETA_REGEN: float = 0.85
    AUXILIARY_POWER: float = 80_000.0 # W

    # ------------------------------------------------------------------
    # 4. DC traction power system
    # ------------------------------------------------------------------
    V_SUB_NO_LOAD: float = 1600.0     # V
    R_SUB_INTERNAL: float = 0.15      # ohm, rectifier/substation internal resistance
    R_LINE_UNIT: float = 0.025e-3     # ohm/m, rail + conductor equivalent resistance

    # Onboard braking chopper: remaining regenerated energy that cannot be
    # absorbed by trains or wayside storage is burned locally by the vehicle.
    V_MAX_LIMIT: float = 1800.0       # V
    BRAKE_CHOPPER_TOL: float = 0.5    # V
    BRAKE_RESISTOR_OHM: float = 1.2   # ohm, used for reporting equivalent current

    # Numerical controls for the DC power-flow solver.
    POWERFLOW_MAX_ITER: int = 80
    POWERFLOW_TOL: float = 1e-5
    POWERFLOW_DAMPING: float = 0.55
    POWERFLOW_GROUND_CONDUCTANCE: float = 1e-7
    POWERFLOW_MIN_VOLTAGE_FOR_POWER: float = 500.0
    POWERFLOW_MIN_VOLTAGE: float = 100.0
    POWERFLOW_MAX_VOLTAGE: float = 2200.0
    CHOPPER_MAX_ITER: int = 10
    CHOPPER_BISECTION_ITER: int = 28

    # ------------------------------------------------------------------
    # 5. Wayside supercapacitor energy storage system
    # ------------------------------------------------------------------
    ESS_ENABLED: bool = True
    ESS_POSITIONS: List[float] = field(default_factory=lambda: [3000.0, 9000.0])
    ESS_RATED_POWER: float = 1.5e6       # W, per unit converter rating
    ESS_CAPACITANCE: float = 300.0       # F, equivalent DC-link capacitance
    ESS_MAX_CAP_VOLTAGE: float = 600.0   # V, internal capacitor maximum voltage
    ESS_SOC_MIN: float = 0.20
    ESS_SOC_MAX: float = 0.95
    ESS_SOC_INIT: float = 0.50
    ESS_CHARGE_EFFICIENCY: float = 0.95
    ESS_DISCHARGE_EFFICIENCY: float = 0.95

    # Voltage-threshold control.  Storage charges at high traction-network
    # voltage and discharges at low traction-network voltage.  Between the two
    # thresholds it stays idle.
    ESS_CHARGE_START_VOLTAGE: float = 1600.0
    ESS_CHARGE_FULL_VOLTAGE: float = 1700.0
    ESS_DISCHARGE_START_VOLTAGE: float = 1550.0
    ESS_DISCHARGE_FULL_VOLTAGE: float = 1450.0
    ESS_POWER_DAMPING: float = 0.70
    ESS_OUTER_ITER: int = 12
    ESS_POWER_TOL: float = 100.0         # W

    def __post_init__(self) -> None:
        self._validate()
        if self.DEPARTURE_MODE.upper() == "AUTO":
            if not self.UP_DEPARTURE_LIST:
                self.UP_DEPARTURE_LIST = [self.UP_FIRST_START + i * self.UP_HEADWAY for i in range(self.UP_TRAIN_COUNT)]
            if not self.DOWN_DEPARTURE_LIST:
                self.DOWN_DEPARTURE_LIST = [self.DOWN_FIRST_START + i * self.DOWN_HEADWAY for i in range(self.DOWN_TRAIN_COUNT)]

        # Backward-compatible alias used by some older analysis scripts.
        self.V_SUB_NOMINAL = self.V_SUB_NO_LOAD

    def _validate(self) -> None:
        if self.DT <= 0:
            raise ValueError("DT must be positive.")
        if self.TOTAL_TIME <= 0:
            raise ValueError("TOTAL_TIME must be positive.")
        if any(d <= 0 for d in self.STATION_DISTANCES):
            raise ValueError("Every station spacing must be positive.")
        if self.TRAIN_MASS <= 0:
            raise ValueError("TRAIN_MASS must be positive.")
        if self.MAX_SPEED <= 0:
            raise ValueError("MAX_SPEED must be positive.")
        if self.MAX_TRAC_ACC <= 0:
            raise ValueError("MAX_TRAC_ACC must be positive.")
        if self.MAX_SERV_DEC >= 0:
            raise ValueError("MAX_SERV_DEC must be negative.")
        if not (0 < self.ETA_TRACTION <= 1.0):
            raise ValueError("ETA_TRACTION must be within (0, 1].")
        if not (0 < self.ETA_REGEN <= 1.0):
            raise ValueError("ETA_REGEN must be within (0, 1].")
        if self.R_SUB_INTERNAL <= 0 or self.R_LINE_UNIT <= 0:
            raise ValueError("Electrical resistances must be positive.")
        if self.V_MAX_LIMIT <= self.V_SUB_NO_LOAD:
            raise ValueError("V_MAX_LIMIT should be higher than V_SUB_NO_LOAD.")

        if self.ESS_ENABLED:
            if self.ESS_RATED_POWER <= 0:
                raise ValueError("ESS_RATED_POWER must be positive.")
            if self.ESS_CAPACITANCE <= 0 or self.ESS_MAX_CAP_VOLTAGE <= 0:
                raise ValueError("ESS capacitance and voltage must be positive.")
            if not (0.0 <= self.ESS_SOC_MIN < self.ESS_SOC_INIT < self.ESS_SOC_MAX <= 1.0):
                raise ValueError("ESS SOC limits must satisfy SOC_MIN < SOC_INIT < SOC_MAX.")
            if not (0.0 < self.ESS_CHARGE_EFFICIENCY <= 1.0 and 0.0 < self.ESS_DISCHARGE_EFFICIENCY <= 1.0):
                raise ValueError("ESS efficiencies must be within (0, 1].")
            if self.ESS_CHARGE_FULL_VOLTAGE <= self.ESS_CHARGE_START_VOLTAGE:
                raise ValueError("ESS_CHARGE_FULL_VOLTAGE must exceed ESS_CHARGE_START_VOLTAGE.")
            if self.ESS_DISCHARGE_FULL_VOLTAGE >= self.ESS_DISCHARGE_START_VOLTAGE:
                raise ValueError("ESS_DISCHARGE_FULL_VOLTAGE must be below ESS_DISCHARGE_START_VOLTAGE.")
