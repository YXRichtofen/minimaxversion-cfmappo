# -*- coding: utf-8 -*-
"""
power_network.py

Distributed DC traction power-flow model with onboard braking chopper and
wayside supercapacitor energy storage.

Sign convention
---------------
Train power:
    positive -> train draws power from the traction network;
    negative -> train regenerates power into the traction network.

Wayside storage network power:
    positive -> storage absorbs power from the traction network and charges;
    negative -> storage injects power into the traction network and discharges.

The onboard braking chopper is kept as the final local limiter after traction
loads and wayside storage have had a chance to absorb regenerated energy.  For
every regenerative train, the solver guarantees:
    raw_train_power <= train_grid_power <= 0
    brake_resistor_power = train_grid_power - raw_train_power
    0 <= brake_resistor_power <= -raw_train_power
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class PowerFlowResult:
    voltages: np.ndarray
    substation_source_powers: np.ndarray
    substation_network_powers: np.ndarray
    substation_currents: np.ndarray
    substation_internal_losses: np.ndarray
    line_loss: float
    converged: bool
    iterations: int


class PowerNetwork:
    """Distributed DC traction network with diode rectifier substations."""

    def __init__(self, cfg, nodes, branches, trains, substations, storage_units=None):
        self.cfg = cfg
        self.nodes = list(nodes)
        self.branches = list(branches)
        self.trains = list(trains)
        self.substations = list(substations)
        self.storage_units = list(storage_units or [])

        self.num_nodes = len(self.nodes)
        if self.num_nodes == 0:
            raise ValueError("PowerNetwork needs at least one node.")

        self.node_index_map = {node.id: idx for idx, node in enumerate(self.nodes)}
        if len(self.node_index_map) != self.num_nodes:
            raise ValueError("Node IDs must be unique.")

        self.train_node_indices = [self.node_index_map[t.node_id] for t in self.trains]
        self.storage_node_indices = [self.node_index_map[s.node_id] for s in self.storage_units]
        self.substation_node_indices = [self.node_index_map[s.node_id] for s in self.substations]
        self.Y_line = self._build_line_admittance()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def solve_grid_power(self, dt: float = 1.0, current_time: float | None = None) -> dict:
        dt = float(dt)
        raw_train_powers = np.array([float(t.power_demand) for t in self.trains], dtype=float)
        train_grid_powers = raw_train_powers.copy()
        storage_powers = np.zeros(len(self.storage_units), dtype=float)

        if len(self.trains) == 0 and len(self.storage_units) == 0:
            base = self._solve_power_flow(np.zeros(0), np.zeros(0))
            return self._make_result_dict(base, raw_train_powers, train_grid_powers, storage_powers, np.zeros(0), dt)

        # Sequential but voltage-consistent dispatch for one time step.  Storage
        # first reacts to the voltage that would appear without storage, then its
        # command is reduced by bisection if the final voltage would cross back
        # through the activation threshold.  The train chopper is the last resort
        # for regenerated energy that storage and other trains cannot absorb.
        if len(self.storage_units):
            for _ in range(3):
                no_storage_flow = self._solve_power_flow(train_grid_powers, np.zeros(len(self.storage_units)))
                target_storage = self._calculate_storage_control_powers(no_storage_flow.voltages, dt)
                storage_powers = self._limit_storage_powers_by_voltage(train_grid_powers, target_storage)
                new_train_grid = self._dispatch_regenerative_power(raw_train_powers, storage_powers)
                train_change = float(np.max(np.abs(new_train_grid - train_grid_powers))) if len(new_train_grid) else 0.0
                if train_change <= 100.0:
                    train_grid_powers = new_train_grid
                    break
                train_grid_powers = new_train_grid
        else:
            train_grid_powers = self._dispatch_regenerative_power(raw_train_powers, storage_powers)

        # Final consistency pass: if the chopper dispatch changed train injection,
        # a storage command that was reasonable before chopper action may no longer
        # be reasonable at the storage node.  Reduce it and let choppers re-dispatch.
        if len(self.storage_units):
            for _ in range(2):
                limited_storage = self._limit_storage_powers_by_voltage(train_grid_powers, storage_powers)
                new_train_grid = self._dispatch_regenerative_power(raw_train_powers, limited_storage)
                storage_change = float(np.max(np.abs(limited_storage - storage_powers))) if len(limited_storage) else 0.0
                train_change = float(np.max(np.abs(new_train_grid - train_grid_powers))) if len(new_train_grid) else 0.0
                storage_powers = limited_storage
                train_grid_powers = new_train_grid
                if max(storage_change, train_change) <= 100.0:
                    break

            # The power-flow, braking dispatch and storage energy integration
            # must describe the same physical ESS power.  ``update_state``
            # applies an energy/SOC limit, but doing that only after the final
            # solve formerly allowed an ESS at its SOC boundary to provide
            # fictitious support in the network.  Apply the identical limit
            # before the final dispatch and flow calculation.
            storage_powers = self._limit_storage_powers_by_energy(storage_powers, dt)
            train_grid_powers = self._dispatch_regenerative_power(raw_train_powers, storage_powers)

        final_flow = self._solve_power_flow(train_grid_powers, storage_powers)

        brake_resistor_powers = np.zeros_like(raw_train_powers)
        regen_mask = raw_train_powers < 0.0
        brake_resistor_powers[regen_mask] = np.maximum(
            0.0,
            train_grid_powers[regen_mask] - raw_train_powers[regen_mask],
        )

        self._update_storage_states(final_flow.voltages, storage_powers, dt, current_time)
        return self._make_result_dict(final_flow, raw_train_powers, train_grid_powers, storage_powers, brake_resistor_powers, dt)

    # ------------------------------------------------------------------
    # Storage control
    # ------------------------------------------------------------------
    def _calculate_storage_control_powers(self, voltages: np.ndarray, dt: float) -> np.ndarray:
        powers = np.zeros(len(self.storage_units), dtype=float)
        for i, storage in enumerate(self.storage_units):
            node_idx = self.storage_node_indices[i]
            powers[i] = float(storage.compute_network_power(float(voltages[node_idx]), dt))
        return powers

    def _limit_storage_powers_by_energy(self, target_storage: np.ndarray, dt: float) -> np.ndarray:
        """Return per-ESS powers feasible for the current SOC and time step.

        This check intentionally happens before the final grid solve as well as
        in ``WaysideSupercapacitor.update_state``.  The repeated check is an
        invariant: the network must never solve with a power that the ESS does
        not actually integrate into its stored energy.
        """
        powers = np.asarray(target_storage, dtype=float).copy()
        if len(powers) != len(self.storage_units):
            raise ValueError("storage power length mismatch for energy limit")
        step = max(float(dt), 1e-9)
        for index, storage in enumerate(self.storage_units):
            powers[index] = float(storage._limit_by_energy(float(powers[index]), step))
        return powers

    def _limit_storage_powers_by_voltage(self, train_grid_powers: np.ndarray, target_storage: np.ndarray) -> np.ndarray:
        """Reduce storage command so the final voltage is consistent with thresholds.

        A charging command is allowed only while the final storage-node voltage
        stays at or above the charge-start threshold.  A discharging command is
        allowed only while the final storage-node voltage stays at or below the
        discharge-start threshold.  This prevents the storage from creating an
        artificial load after it has already removed the overvoltage, and it
        prevents over-support during low-voltage traction periods.
        """
        powers = np.asarray(target_storage, dtype=float).copy()
        if len(powers) == 0:
            return powers

        n_iter = 18
        for idx, unit in enumerate(self.storage_units):
            target = float(powers[idx])
            if abs(target) <= 1e-6:
                continue
            node_idx = self.storage_node_indices[idx]

            if target > 0.0:
                threshold = float(unit.charge_start_voltage)
                test = powers.copy()
                test[idx] = target
                if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) >= threshold:
                    continue

                test[idx] = 0.0
                if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) < threshold:
                    powers[idx] = 0.0
                    continue

                low, high = 0.0, target
                for _ in range(n_iter):
                    mid = 0.5 * (low + high)
                    test[idx] = mid
                    v_mid = float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx])
                    if v_mid >= threshold:
                        low = mid
                    else:
                        high = mid
                powers[idx] = low

            elif target < 0.0:
                threshold = float(unit.discharge_start_voltage)
                test = powers.copy()
                test[idx] = target
                if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) <= threshold:
                    continue

                test[idx] = 0.0
                if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) > threshold:
                    powers[idx] = 0.0
                    continue

                low, high = target, 0.0
                for _ in range(n_iter):
                    mid = 0.5 * (low + high)
                    test[idx] = mid
                    v_mid = float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx])
                    if v_mid <= threshold:
                        high = mid
                    else:
                        low = mid
                powers[idx] = high

        return powers

    def _update_storage_states(self, voltages: np.ndarray, storage_powers: np.ndarray, dt: float, current_time: float | None) -> None:
        t = 0.0 if current_time is None else float(current_time)
        for i, storage in enumerate(self.storage_units):
            node_idx = self.storage_node_indices[i]
            storage.update_state(
                terminal_voltage=float(voltages[node_idx]),
                network_power=float(storage_powers[i]),
                dt=dt,
                current_time=t,
            )

    # ------------------------------------------------------------------
    # Regenerative-braking dispatch
    # ------------------------------------------------------------------
    def _dispatch_regenerative_power(self, raw_train_powers: np.ndarray, storage_powers: np.ndarray) -> np.ndarray:
        """Limit regenerative injection so pantograph voltage stays below V_MAX_LIMIT.

        Wayside storage powers are treated as fixed during this train-dispatch
        subproblem.  This means regenerated energy is first absorbed by other
        traction trains and storage.  Only surplus energy is burned by onboard
        braking resistors.
        """
        p_grid = raw_train_powers.copy()
        regen_indices = np.where(raw_train_powers < 0.0)[0]
        if len(regen_indices) == 0:
            return p_grid

        voltage_limit = float(self.cfg.V_MAX_LIMIT)
        tol = float(getattr(self.cfg, "BRAKE_CHOPPER_TOL", 0.5))
        max_outer = int(getattr(self.cfg, "CHOPPER_MAX_ITER", 10))

        for _ in range(max_outer):
            flow = self._solve_power_flow(p_grid, storage_powers)
            changed = False

            for train_idx in regen_indices:
                node_idx = self.train_node_indices[train_idx]
                v_now = float(flow.voltages[node_idx])
                raw = float(raw_train_powers[train_idx])

                if v_now > voltage_limit + tol:
                    new_p = self._find_safe_regen_power(
                        train_idx=train_idx,
                        base_powers=p_grid,
                        storage_powers=storage_powers,
                        raw_power=raw,
                        voltage_limit=voltage_limit,
                    )
                    if abs(new_p - p_grid[train_idx]) > 1e-3:
                        p_grid[train_idx] = new_p
                        changed = True

                elif p_grid[train_idx] > raw + 1e-3 and v_now < voltage_limit - 2.0 * tol:
                    # Try to recover more regenerated energy if the storage/line has capacity.
                    candidate = p_grid.copy()
                    candidate[train_idx] = raw
                    test_flow = self._solve_power_flow(candidate, storage_powers)
                    if float(test_flow.voltages[node_idx]) <= voltage_limit + tol:
                        p_grid[train_idx] = raw
                        changed = True
                    else:
                        new_p = self._find_safe_regen_power(
                            train_idx=train_idx,
                            base_powers=p_grid,
                            storage_powers=storage_powers,
                            raw_power=raw,
                            voltage_limit=voltage_limit,
                        )
                        if abs(new_p - p_grid[train_idx]) > 1e-3:
                            p_grid[train_idx] = new_p
                            changed = True

            if not changed:
                break

        return p_grid

    def _find_safe_regen_power(
        self,
        train_idx: int,
        base_powers: np.ndarray,
        storage_powers: np.ndarray,
        raw_power: float,
        voltage_limit: float,
    ) -> float:
        """Return the most negative safe grid power for one regenerative train."""
        node_idx = self.train_node_indices[train_idx]
        tol = float(getattr(self.cfg, "BRAKE_CHOPPER_TOL", 0.5))
        n_iter = int(getattr(self.cfg, "CHOPPER_BISECTION_ITER", 28))

        low = float(raw_power)   # more negative, more network injection
        high = 0.0               # no net regenerative injection

        p_test = base_powers.copy()
        p_test[train_idx] = high
        if self._solve_power_flow(p_test, storage_powers).voltages[node_idx] > voltage_limit + tol:
            return high

        p_test[train_idx] = low
        if self._solve_power_flow(p_test, storage_powers).voltages[node_idx] <= voltage_limit + tol:
            return low

        for _ in range(n_iter):
            mid = 0.5 * (low + high)
            p_test[train_idx] = mid
            v_mid = float(self._solve_power_flow(p_test, storage_powers).voltages[node_idx])
            if v_mid > voltage_limit + tol:
                low = mid
            else:
                high = mid

        return high

    # ------------------------------------------------------------------
    # Fixed-point DC power-flow solve for dispatched powers
    # ------------------------------------------------------------------
    def _solve_power_flow(self, train_grid_powers: Sequence[float], storage_powers: Sequence[float]) -> PowerFlowResult:
        train_grid_powers = np.asarray(train_grid_powers, dtype=float)
        storage_powers = np.asarray(storage_powers, dtype=float)
        if len(train_grid_powers) != len(self.trains):
            raise ValueError("train_grid_powers length mismatch.")
        if len(storage_powers) != len(self.storage_units):
            raise ValueError("storage_powers length mismatch.")

        v0 = self._initial_voltage_guess()
        max_iter = int(getattr(self.cfg, "POWERFLOW_MAX_ITER", 80))
        tol = float(getattr(self.cfg, "POWERFLOW_TOL", 1e-5))
        damping = float(getattr(self.cfg, "POWERFLOW_DAMPING", 0.55))
        g_ground = float(getattr(self.cfg, "POWERFLOW_GROUND_CONDUCTANCE", 1e-7))
        v_min_power = float(getattr(self.cfg, "POWERFLOW_MIN_VOLTAGE_FOR_POWER", 500.0))
        v_min = float(getattr(self.cfg, "POWERFLOW_MIN_VOLTAGE", 100.0))
        v_max = float(getattr(self.cfg, "POWERFLOW_MAX_VOLTAGE", 2200.0))

        V = np.full(self.num_nodes, v0, dtype=float)
        converged = False
        last_iter = 0

        for iteration in range(1, max_iter + 1):
            last_iter = iteration
            Y = self.Y_line.copy()
            I = np.zeros(self.num_nodes, dtype=float)
            Y += np.eye(self.num_nodes) * g_ground

            self._stamp_substations(Y, I, V)
            self._stamp_constant_powers(I, V, train_grid_powers, self.train_node_indices, v_min_power)
            self._stamp_constant_powers(I, V, storage_powers, self.storage_node_indices, v_min_power)

            try:
                V_solved = np.linalg.solve(Y, I)
            except np.linalg.LinAlgError:
                V_solved = np.linalg.lstsq(Y, I, rcond=None)[0]

            V_solved = np.clip(V_solved, v_min, v_max)
            V_next = (1.0 - damping) * V + damping * V_solved

            if np.max(np.abs(V_next - V)) <= tol:
                V = V_next
                converged = True
                break
            V = V_next

        sub_source_p, sub_network_p, sub_currents, sub_internal_losses = self._calculate_substation_outputs(V)
        line_loss = self._calculate_line_loss(V)
        return PowerFlowResult(
            voltages=V,
            substation_source_powers=sub_source_p,
            substation_network_powers=sub_network_p,
            substation_currents=sub_currents,
            substation_internal_losses=sub_internal_losses,
            line_loss=line_loss,
            converged=converged,
            iterations=last_iter,
        )

    def _stamp_substations(self, Y: np.ndarray, I: np.ndarray, V_old: np.ndarray) -> None:
        """Stamp unidirectional substations as diode-controlled Thevenin sources."""
        for sub_idx, sub in enumerate(self.substations):
            node_idx = self.substation_node_indices[sub_idx]
            v_no_load = float(sub.v_no_load)
            resistance = float(sub.internal_resistance)
            if resistance <= 0:
                raise ValueError("Substation internal resistance must be positive.")

            # Diode rectifier approximation: when node voltage is above no-load
            # voltage, the substation does not absorb regenerated energy.
            if V_old[node_idx] <= v_no_load + 1e-6:
                g = 1.0 / resistance
                Y[node_idx, node_idx] += g
                I[node_idx] += g * v_no_load

    def _stamp_constant_powers(
        self,
        I: np.ndarray,
        V_old: np.ndarray,
        powers: np.ndarray,
        node_indices: Sequence[int],
        v_min_power: float,
    ) -> None:
        for p, node_idx in zip(powers, node_indices):
            if abs(float(p)) <= 1e-9:
                continue
            v_safe = max(abs(float(V_old[node_idx])), v_min_power)
            # Positive p is a load -> negative current injection.
            # Negative p is source injection -> positive current injection.
            I[node_idx] -= float(p) / v_safe

    # ------------------------------------------------------------------
    # Matrix construction and reporting helpers
    # ------------------------------------------------------------------
    def _build_line_admittance(self) -> np.ndarray:
        Y = np.zeros((self.num_nodes, self.num_nodes), dtype=float)
        for branch in self.branches:
            if branch.resistance <= 0:
                raise ValueError("Branch resistance must be positive.")
            i = self.node_index_map[branch.from_node]
            j = self.node_index_map[branch.to_node]
            g = 1.0 / float(branch.resistance)
            Y[i, i] += g
            Y[j, j] += g
            Y[i, j] -= g
            Y[j, i] -= g
        return Y

    def _initial_voltage_guess(self) -> float:
        if self.substations:
            return float(np.mean([s.v_no_load for s in self.substations]))
        return float(getattr(self.cfg, "V_SUB_NO_LOAD", 1600.0))

    def _calculate_substation_outputs(self, V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.substations)
        source_p = np.zeros(n, dtype=float)
        network_p = np.zeros(n, dtype=float)
        currents = np.zeros(n, dtype=float)
        internal_losses = np.zeros(n, dtype=float)

        for sub_idx, sub in enumerate(self.substations):
            node_idx = self.substation_node_indices[sub_idx]
            v_node = float(V[node_idx])
            current = max(0.0, (float(sub.v_no_load) - v_node) / float(sub.internal_resistance))
            currents[sub_idx] = current
            source_p[sub_idx] = float(sub.v_no_load) * current
            network_p[sub_idx] = v_node * current
            internal_losses[sub_idx] = (current ** 2) * float(sub.internal_resistance)

        return source_p, network_p, currents, internal_losses

    def _calculate_line_loss(self, V: np.ndarray) -> float:
        loss = 0.0
        for branch in self.branches:
            i = self.node_index_map[branch.from_node]
            j = self.node_index_map[branch.to_node]
            dv = float(V[i] - V[j])
            loss += (dv * dv) / float(branch.resistance)
        return float(loss)

    def _make_result_dict(
        self,
        flow: PowerFlowResult,
        raw_train_powers: np.ndarray,
        train_grid_powers: np.ndarray,
        storage_powers: np.ndarray,
        brake_resistor_powers: np.ndarray,
        dt: float,
    ) -> dict:
        brake_currents = brake_resistor_powers / max(float(self.cfg.V_MAX_LIMIT), 1.0) if len(brake_resistor_powers) else np.zeros(0)
        total_waste = float(np.sum(brake_resistor_powers))

        train_voltages = np.array([flow.voltages[idx] for idx in self.train_node_indices], dtype=float)
        storage_voltages = np.array([flow.voltages[idx] for idx in self.storage_node_indices], dtype=float)
        storage_soc = np.array([float(s.soc) for s in self.storage_units], dtype=float)
        storage_energy_kwh = np.array([float(s.energy_kwh) for s in self.storage_units], dtype=float)

        # Network-side balance: substations + source injections from storage/trains
        # supply loads and line losses.  Positive train/storage powers are loads,
        # negative powers are injections.  Rearranged as below for a small residual.
        balance_error = float(
            np.sum(flow.substation_network_powers) - (np.sum(train_grid_powers) + np.sum(storage_powers) + flow.line_loss)
        )

        return {
            "node_voltages": flow.voltages,
            "train_voltages": train_voltages,
            "storage_voltages": storage_voltages,
            "substation_powers": flow.substation_source_powers,
            "substation_network_powers": flow.substation_network_powers,
            "substation_currents": flow.substation_currents,
            "substation_internal_losses": flow.substation_internal_losses,
            "train_powers": raw_train_powers,
            "train_raw_powers": raw_train_powers,
            "train_grid_powers": train_grid_powers,
            "brake_resistor_powers": brake_resistor_powers,
            "brake_resistor_currents": brake_currents,
            "storage_powers": storage_powers,
            "storage_soc": storage_soc,
            "storage_energy_kwh": storage_energy_kwh,
            "storage_charge_power": np.maximum(storage_powers, 0.0),
            "storage_discharge_power": np.maximum(-storage_powers, 0.0),
            "wasted_power_instant": total_waste,
            "wasted_energy_step": total_waste * float(dt) / 3.6e6,
            "line_loss": flow.line_loss,
            "power_balance_error": balance_error,
            "converged": flow.converged,
            "iterations": flow.iterations,
        }
