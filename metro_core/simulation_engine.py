# -*- coding: utf-8 -*-
"""
metro_core.simulation_engine

核心仿真引擎。这里只做基础物理耦合：列车运行、直流牵引供电、车载制动电阻、
地面超级电容储能。它可以接收一个外部 controller，但不包含任何具体算法。

约定：
- 新参数场景放到 configs/；
- 新控制策略放到 env/controller.py；
- 新算法放到 algorithms/<name>/；
- 运行入口是项目根目录的 train.py。
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Protocol, Any

import numpy as np

from .config import Config
from .electrical_components import Branch, Node, Substation, TrainElectricalLoad
from .metro_line import MetroLine
from .metro_simulator import MetroSimulator
from .power_network import PowerNetwork
from .wayside_storage import WaysideSupercapacitor


class StorageControllerProtocol(Protocol):
    """外部储能控制器接口。

    控制器可以在每个仿真步更新储能单元的阈值，但不得直接修改核心潮流算法。
    """
    def update(self, current_time: float, storage_units: List[WaysideSupercapacitor], state: dict[str, Any]) -> None:
        ...


class PowerNetworkAdapter:
    """将移动列车和固定地面储能映射为动态节点牵引供电网络。"""

    def __init__(self, cfg: Config, line_obj: MetroLine, storage_controller: StorageControllerProtocol | None = None):
        self.cfg = cfg
        self.line = line_obj
        self.storage_controller = storage_controller
        raw_subs = np.asarray(cfg.SUBSTATION_POSITIONS, dtype=float)
        self.substation_positions = np.asarray(
            sorted(float(x) for x in raw_subs if 0.0 <= x <= self.line.line_length),
            dtype=float,
        )
        if len(self.substation_positions) == 0:
            raise ValueError("线路范围内至少需要一座牵引变电所。")

        self.storage_units: List[WaysideSupercapacitor] = self._create_storage_units()
        self.storage_positions = np.asarray([unit.position for unit in self.storage_units], dtype=float)

        self.time_history: List[float] = []
        self.sub_voltages_history = {i: [] for i in range(len(self.substation_positions))}
        self.sub_currents_history = {i: [] for i in range(len(self.substation_positions))}
        self.sub_powers_history = {i: [] for i in range(len(self.substation_positions))}
        self.line_loss_history: List[float] = []
        self.power_balance_error_history: List[float] = []
        self.storage_power_history = {i: [] for i in range(len(self.storage_units))}
        self.storage_soc_history = {i: [] for i in range(len(self.storage_units))}
        self.storage_voltage_history = {i: [] for i in range(len(self.storage_units))}
        self.last_result = None

    def _create_storage_units(self) -> List[WaysideSupercapacitor]:
        if not getattr(self.cfg, "ESS_ENABLED", False):
            return []
        units: List[WaysideSupercapacitor] = []
        for idx, pos in enumerate(getattr(self.cfg, "ESS_POSITIONS", []), start=1):
            pos = float(pos)
            if 0.0 <= pos <= self.line.line_length:
                units.append(WaysideSupercapacitor(idx, pos, self.cfg))
        return units

    def get_resistance_deceleration(self, vel: float) -> float:
        vel = max(0.0, float(vel))
        return self.cfg.DAVIS_A + self.cfg.DAVIS_B * vel + self.cfg.DAVIS_C * vel ** 2

    def calculate_train_power(self, train) -> float:
        train.auxiliary_power = self.cfg.AUXILIARY_POWER if train.status in {"Running", "Dwelling"} else 0.0
        train.mechanical_power = self.cfg.TRAIN_MASS * train.control_acc * train.vel

        if train.status == "Terminated":
            train.traction_electric_power = 0.0
            train.power_electric = 0.0
        elif train.status == "Dwelling":
            train.traction_electric_power = 0.0
            train.power_electric = train.auxiliary_power
        elif train.control_acc > 0.0:
            train.traction_electric_power = train.mechanical_power / self.cfg.ETA_TRACTION
            train.power_electric = train.traction_electric_power + train.auxiliary_power
        elif train.control_acc < 0.0:
            train.traction_electric_power = train.mechanical_power * self.cfg.ETA_REGEN
            train.power_electric = train.traction_electric_power + train.auxiliary_power
        else:
            train.traction_electric_power = 0.0
            train.power_electric = train.auxiliary_power

        return float(train.power_electric)

    def solve_grid_power(self, active_trains, dt: float):
        active_trains = list(active_trains)
        current_time = self.time_history[-1] + dt if self.time_history else dt

        if self.storage_controller is not None and self.storage_units:
            controller_state = {
                "active_trains": active_trains,
                "last_power_flow": self.last_result,
                "substation_positions": self.substation_positions.copy(),
                "line_length": self.line.line_length,
            }
            self.storage_controller.update(float(current_time), self.storage_units, controller_state)

        if len(active_trains) == 0 and len(self.storage_units) == 0:
            self.last_result = self._empty_result()
            self._record_empty_step(dt)
            return 0.0, 0.0, np.array([]), np.array([]), [], []

        train_positions = np.array([float(t.pos) for t in active_trains], dtype=float) if active_trains else np.zeros(0)
        all_coords = self._merge_coordinates(train_positions)
        node_map = {float(pos): f"N_{i}" for i, pos in enumerate(all_coords)}

        nodes = [Node(id=f"N_{i}", position=float(pos)) for i, pos in enumerate(all_coords)]
        branches = self._build_branches(all_coords)
        substations = [
            Substation(
                node_id=node_map[float(pos)],
                v_no_load=self.cfg.V_SUB_NO_LOAD,
                internal_resistance=self.cfg.R_SUB_INTERNAL,
                position=float(pos),
            )
            for pos in self.substation_positions
        ]

        electrical_trains = []
        for train in active_trains:
            pos_key = float(np.round(train.pos, decimals=6))
            electrical_trains.append(
                TrainElectricalLoad(
                    node_id=node_map[pos_key],
                    power_demand=float(train.power_electric),
                    train_name=train.name,
                    position=float(train.pos),
                )
            )

        for unit in self.storage_units:
            unit.node_id = node_map[float(np.round(unit.position, decimals=6))]

        net = PowerNetwork(self.cfg, nodes, branches, electrical_trains, substations, storage_units=self.storage_units)
        result = net.solve_grid_power(dt=dt, current_time=current_time)
        self.last_result = result

        sub_indices = [net.node_index_map[sub.node_id] for sub in substations]
        train_indices = [net.node_index_map[train.node_id] for train in electrical_trains]

        self._record_step(dt, result, sub_indices)
        grid_power = float(np.sum(result["substation_powers"]))
        wasted_power = float(result["wasted_power_instant"])
        return grid_power, wasted_power, result["node_voltages"], all_coords, sub_indices, train_indices

    def _merge_coordinates(self, train_positions: np.ndarray) -> np.ndarray:
        parts = [self.substation_positions]
        if len(self.storage_positions):
            parts.append(self.storage_positions)
        if len(train_positions):
            parts.append(train_positions)
        coords = np.concatenate(parts)
        coords = np.asarray([float(np.clip(x, 0.0, self.line.line_length)) for x in coords], dtype=float)
        coords = np.unique(np.round(coords, decimals=6))
        return coords

    def _build_branches(self, all_coords: np.ndarray) -> List[Branch]:
        branches: List[Branch] = []
        for i in range(len(all_coords) - 1):
            distance = float(all_coords[i + 1] - all_coords[i])
            if distance > 1e-6:
                branches.append(
                    Branch(
                        from_node=f"N_{i}",
                        to_node=f"N_{i + 1}",
                        resistance=max(distance * self.cfg.R_LINE_UNIT, 1e-9),
                    )
                )
        return branches

    def _record_step(self, dt: float, result: dict, sub_indices: List[int]) -> None:
        current_time = self.time_history[-1] + dt if self.time_history else dt
        self.time_history.append(float(current_time))
        voltages = result["node_voltages"]
        for sub_idx, node_idx in enumerate(sub_indices):
            self.sub_voltages_history[sub_idx].append(float(voltages[node_idx]))
            self.sub_currents_history[sub_idx].append(float(result["substation_currents"][sub_idx]))
            self.sub_powers_history[sub_idx].append(float(result["substation_powers"][sub_idx]))
        self.line_loss_history.append(float(result.get("line_loss", 0.0)))
        self.power_balance_error_history.append(float(result.get("power_balance_error", 0.0)))
        self._record_storage_step(result)

    def _record_storage_step(self, result: dict) -> None:
        powers = result.get("storage_powers", np.zeros(len(self.storage_units)))
        soc = result.get("storage_soc", np.zeros(len(self.storage_units)))
        volts = result.get("storage_voltages", np.zeros(len(self.storage_units)))
        for idx in range(len(self.storage_units)):
            self.storage_power_history[idx].append(float(powers[idx]))
            self.storage_soc_history[idx].append(float(soc[idx]))
            self.storage_voltage_history[idx].append(float(volts[idx]))

    def _record_empty_step(self, dt: float) -> None:
        current_time = self.time_history[-1] + dt if self.time_history else dt
        self.time_history.append(float(current_time))
        for sub_idx in range(len(self.substation_positions)):
            self.sub_voltages_history[sub_idx].append(float(self.cfg.V_SUB_NO_LOAD))
            self.sub_currents_history[sub_idx].append(0.0)
            self.sub_powers_history[sub_idx].append(0.0)
        self.line_loss_history.append(0.0)
        self.power_balance_error_history.append(0.0)
        for idx in range(len(self.storage_units)):
            self.storage_power_history[idx].append(0.0)
            self.storage_soc_history[idx].append(float(self.storage_units[idx].soc))
            self.storage_voltage_history[idx].append(float(self.cfg.V_SUB_NO_LOAD))

    def _empty_result(self) -> dict:
        return {
            "node_voltages": np.array([]),
            "train_voltages": np.array([]),
            "storage_voltages": np.array([]),
            "substation_powers": np.zeros(len(self.substation_positions)),
            "substation_currents": np.zeros(len(self.substation_positions)),
            "train_raw_powers": np.array([]),
            "train_grid_powers": np.array([]),
            "brake_resistor_powers": np.array([]),
            "storage_powers": np.zeros(len(self.storage_units)),
            "storage_soc": np.array([unit.soc for unit in self.storage_units]),
            "storage_energy_kwh": np.array([unit.energy_kwh for unit in self.storage_units]),
            "wasted_power_instant": 0.0,
            "line_loss": 0.0,
            "power_balance_error": 0.0,
        }


def refresh_departures(cfg: Config) -> None:
    if str(cfg.DEPARTURE_MODE).upper() == "AUTO":
        cfg.UP_DEPARTURE_LIST = [cfg.UP_FIRST_START + i * cfg.UP_HEADWAY for i in range(cfg.UP_TRAIN_COUNT)]
        cfg.DOWN_DEPARTURE_LIST = [cfg.DOWN_FIRST_START + i * cfg.DOWN_HEADWAY for i in range(cfg.DOWN_TRAIN_COUNT)]


def run_simulation(
    cfg: Config | None = None,
    storage_controller: StorageControllerProtocol | None = None,
) -> dict:
    """运行基础仿真并返回结果字典，不做 CSV 导出、不做出图。"""
    cfg = Config() if cfg is None else cfg
    refresh_departures(cfg)
    cfg._validate()

    line = MetroLine(cfg)
    power = PowerNetworkAdapter(cfg, line, storage_controller=storage_controller)
    sim = MetroSimulator(cfg, line, power)

    steps = int(round(cfg.TOTAL_TIME / cfg.DT))
    time_axis = np.arange(1, steps + 1, dtype=float) * cfg.DT

    grid_power_history = np.zeros(steps, dtype=float)
    wasted_power_history = np.zeros(steps, dtype=float)
    line_loss_history = np.zeros(steps, dtype=float)
    max_voltage_history = np.zeros(steps, dtype=float)
    min_voltage_history = np.zeros(steps, dtype=float)
    n_storage = len(power.storage_units)
    storage_power_history = np.zeros((steps, n_storage), dtype=float)
    storage_soc_history = np.zeros((steps, n_storage), dtype=float)

    for k, current_time in enumerate(time_axis):
        grid_p, waste_p, voltages, _, _, _ = sim.step(float(current_time))
        last = power.last_result or {}
        grid_power_history[k] = grid_p
        wasted_power_history[k] = waste_p
        line_loss_history[k] = float(last.get("line_loss", 0.0))
        if n_storage:
            storage_power_history[k, :] = np.asarray(last.get("storage_powers", np.zeros(n_storage)), dtype=float)
            storage_soc_history[k, :] = np.asarray(last.get("storage_soc", np.zeros(n_storage)), dtype=float)
        if len(voltages) > 0:
            max_voltage_history[k] = float(np.max(voltages))
            min_voltage_history[k] = float(np.min(voltages))
        else:
            max_voltage_history[k] = cfg.V_SUB_NO_LOAD
            min_voltage_history[k] = cfg.V_SUB_NO_LOAD

    cumulative_grid_kwh = float(np.sum(grid_power_history) * cfg.DT / 3.6e6)
    cumulative_waste_kwh = float(np.sum(wasted_power_history) * cfg.DT / 3.6e6)
    cumulative_line_loss_kwh = float(np.sum(line_loss_history) * cfg.DT / 3.6e6)
    cumulative_ess_charge_kwh = float(np.sum(np.maximum(storage_power_history, 0.0)) * cfg.DT / 3.6e6)
    cumulative_ess_discharge_kwh = float(np.sum(np.maximum(-storage_power_history, 0.0)) * cfg.DT / 3.6e6)

    return {
        "cfg": cfg,
        "line": line,
        "sim": sim,
        "power": power,
        "time": time_axis,
        "grid_power_history": grid_power_history,
        "wasted_power_history": wasted_power_history,
        "line_loss_history": line_loss_history,
        "storage_power_history": storage_power_history,
        "storage_soc_history": storage_soc_history,
        "max_voltage_history": max_voltage_history,
        "min_voltage_history": min_voltage_history,
        "cumulative_grid_kwh": cumulative_grid_kwh,
        "cumulative_waste_kwh": cumulative_waste_kwh,
        "cumulative_line_loss_kwh": cumulative_line_loss_kwh,
        "cumulative_ess_charge_kwh": cumulative_ess_charge_kwh,
        "cumulative_ess_discharge_kwh": cumulative_ess_discharge_kwh,
        "final_ess_soc": storage_soc_history[-1, :].copy() if n_storage and len(storage_soc_history) else np.zeros(0),
        "max_grid_power_mw": float(np.max(grid_power_history) / 1e6) if len(grid_power_history) else 0.0,
        "max_waste_power_mw": float(np.max(wasted_power_history) / 1e6) if len(wasted_power_history) else 0.0,
        "max_ess_charge_mw": float(np.max(np.maximum(storage_power_history, 0.0)) / 1e6) if n_storage else 0.0,
        "max_ess_discharge_mw": float(np.max(np.maximum(-storage_power_history, 0.0)) / 1e6) if n_storage else 0.0,
        "max_voltage_v": float(np.max(max_voltage_history)) if len(max_voltage_history) else cfg.V_SUB_NO_LOAD,
        "min_voltage_v": float(np.min(min_voltage_history)) if len(min_voltage_history) else cfg.V_SUB_NO_LOAD,
    }


def print_summary(result: dict) -> None:
    print("=" * 80)
    print("城轨列车 + 直流牵引供电 + 地面超级电容储能仿真完成")
    print("=" * 80)
    print(f"仿真时间           : {result['time'][-1]:.1f} s")
    print(f"线路长度           : {result['line'].line_length:.1f} m")
    print(f"总牵引变电所供电量 : {result['cumulative_grid_kwh']:.3f} kWh")
    print(f"总车载制动电阻耗能 : {result['cumulative_waste_kwh']:.3f} kWh")
    print(f"总线路损耗         : {result['cumulative_line_loss_kwh']:.3f} kWh")
    print(f"储能充电能量       : {result['cumulative_ess_charge_kwh']:.3f} kWh")
    print(f"储能放电能量       : {result['cumulative_ess_discharge_kwh']:.3f} kWh")
    if len(result["final_ess_soc"]):
        soc_text = ", ".join(f"储能{i + 1}={soc:.3f}" for i, soc in enumerate(result["final_ess_soc"]))
        print(f"储能最终 SOC       : {soc_text}")
    print(f"最大变电所功率     : {result['max_grid_power_mw']:.3f} MW")
    print(f"最大制动电阻功率   : {result['max_waste_power_mw']:.3f} MW")
    print(f"最大储能充电功率   : {result['max_ess_charge_mw']:.3f} MW")
    print(f"最大储能放电功率   : {result['max_ess_discharge_mw']:.3f} MW")
    print(f"节点电压范围       : {result['min_voltage_v']:.2f} V ~ {result['max_voltage_v']:.2f} V")
    print("=" * 80)
