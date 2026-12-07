# -*- coding: utf-8 -*-
"""Train state container for the clean urban rail simulator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Train:
    train_id: int
    direction: int              # +1 upbound, -1 downbound
    start_pos: float
    next_station_idx: int

    pos: float = field(init=False)
    vel: float = 0.0            # m/s
    acc: float = 0.0            # actual acceleration after resistance, m/s²
    control_acc: float = 0.0    # traction/braking effort acceleration, m/s²
    status: str = "Running"     # Running, Dwelling, Terminated
    dwell_timer: float = 0.0
    current_phase: str = "Traction"

    # Electrical powers. Positive means drawing power from the traction network;
    # negative means injecting regenerated power into the traction network.
    mechanical_power: float = 0.0
    traction_electric_power: float = 0.0
    auxiliary_power: float = 0.0
    power_electric: float = 0.0
    grid_power_after_chopper: float = 0.0
    brake_resistor_power: float = 0.0
    pantograph_voltage: float = float("nan")

    pos_history: List[float] = field(default_factory=list)
    vel_history: List[float] = field(default_factory=list)
    acc_history: List[float] = field(default_factory=list)
    control_acc_history: List[float] = field(default_factory=list)
    power_history: List[float] = field(default_factory=list)
    grid_power_history: List[float] = field(default_factory=list)
    brake_resistor_power_history: List[float] = field(default_factory=list)
    voltage_history: List[float] = field(default_factory=list)
    time_history: List[float] = field(default_factory=list)
    phase_history: List[str] = field(default_factory=list)
    status_history: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.pos = float(self.start_pos)
        self.dir = int(self.direction)  # backward-compatible alias
        direction_name = "Up" if self.direction == 1 else "Down"
        self.name = f"{direction_name}_{self.train_id}"
        self.id = self.train_id        # backward-compatible alias

    def record_state(self, current_time: float) -> None:
        self.time_history.append(float(current_time))
        self.pos_history.append(float(self.pos))
        self.vel_history.append(float(self.vel))
        self.acc_history.append(float(self.acc))
        self.control_acc_history.append(float(self.control_acc))
        self.power_history.append(float(self.power_electric))
        self.grid_power_history.append(float(self.grid_power_after_chopper))
        self.brake_resistor_power_history.append(float(self.brake_resistor_power))
        self.voltage_history.append(float(self.pantograph_voltage))
        self.phase_history.append(str(self.current_phase))
        self.status_history.append(str(self.status))
