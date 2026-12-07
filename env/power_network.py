# -*- coding: utf-8 -*-
"""Enhanced DC traction power-flow solver used by the environment layer.

``PowerNetwork`` keeps the V25.31 physics behaviour: finite brake-resistor
power cap, node KCL/voltage-bound checks, the regenerative-source audit and
continuous-mode converter limits.  ``EnvPowerNetworkAdapter`` couples it to the
unmodified :mod:`metro_core` simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from metro_core.electrical_components import Node, Substation, TrainElectricalLoad
from metro_core.simulation_engine import PowerNetworkAdapter

try:  # optional JIT acceleration; pure-Python fallback keeps behaviour identical
    from numba import njit

    _NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without numba
    _NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


@njit(cache=True)
def _thomas_solve(diag, off, rhs, out):
    """Solve a symmetric tridiagonal system with the Thomas algorithm."""
    n = diag.size
    c = np.empty(n, dtype=np.float64)
    d = np.empty(n, dtype=np.float64)
    d[0] = rhs[0] / diag[0]
    if n > 1:
        c[0] = off[0] / diag[0]
    for i in range(1, n):
        m = diag[i] - off[i - 1] * c[i - 1]
        if i < n - 1:
            c[i] = off[i] / m
        d[i] = (rhs[i] - off[i - 1] * d[i - 1]) / m
    out[n - 1] = d[n - 1]
    for i in range(n - 2, -1, -1):
        out[i] = d[i] - c[i] * out[i + 1]


@njit(cache=True)
def _fixed_point_kernel(diag_base, off_diag, sub_idx, sub_v0, sub_g,
                        train_idx, train_p, ess_idx, ess_p,
                        v0, v_min_power, v_min, v_max, tol, damping, max_iter):
    """1600 V cold-start fixed point; returns (voltages, iterations, converged)."""
    n = diag_base.size
    voltages = np.full(n, v0, dtype=np.float64)
    diag = np.empty(n, dtype=np.float64)
    rhs = np.empty(n, dtype=np.float64)
    solved = np.empty(n, dtype=np.float64)
    converged = False
    last_iter = 0
    for iteration in range(1, max_iter + 1):
        last_iter = iteration
        for i in range(n):
            diag[i] = diag_base[i]
            rhs[i] = 0.0
        for k in range(sub_idx.size):
            node = sub_idx[k]
            if voltages[node] <= sub_v0[k] + 1e-6:
                diag[node] += sub_g[k]
                rhs[node] += sub_g[k] * sub_v0[k]
        for k in range(train_idx.size):
            power = train_p[k]
            if abs(power) > 1e-9:
                v_abs = abs(voltages[train_idx[k]])
                if v_abs < v_min_power:
                    v_abs = v_min_power
                rhs[train_idx[k]] -= power / v_abs
        for k in range(ess_idx.size):
            power = ess_p[k]
            if abs(power) > 1e-9:
                v_abs = abs(voltages[ess_idx[k]])
                if v_abs < v_min_power:
                    v_abs = v_min_power
                rhs[ess_idx[k]] -= power / v_abs
        _thomas_solve(diag, off_diag, rhs, solved)
        max_diff = 0.0
        for i in range(n):
            value = solved[i]
            if value < v_min:
                value = v_min
            elif value > v_max:
                value = v_max
            next_value = (1.0 - damping) * voltages[i] + damping * value
            diff = abs(next_value - voltages[i])
            if diff > max_diff:
                max_diff = diff
            voltages[i] = next_value
        if max_diff <= tol:
            converged = True
            break
    return voltages, last_iter, converged


@njit(cache=True)
def _solve_and_post_kernel(diag_base, off_diag, sub_idx, sub_v0, sub_g,
                           ovpd_idx, ovpd_v_on, ovpd_g,
                           train_idx, train_p, ess_idx, ess_p,
                           branch_i, branch_j, branch_g,
                           v0, v_min_power, v_min, v_max, tol, damping, max_iter,
                           abs_tol_w, rel_tol):
    """Cold-start fixed point plus substation/line-loss/KCL post-processing."""
    n = diag_base.size
    voltages = np.full(n, v0, dtype=np.float64)
    diag = np.empty(n, dtype=np.float64)
    rhs = np.empty(n, dtype=np.float64)
    solved = np.empty(n, dtype=np.float64)
    iteration_converged = False
    last_iter = 0
    for iteration in range(1, max_iter + 1):
        last_iter = iteration
        for i in range(n):
            diag[i] = diag_base[i]
            rhs[i] = 0.0
        for k in range(sub_idx.size):
            node = sub_idx[k]
            if voltages[node] <= sub_v0[k] + 1e-6:
                diag[node] += sub_g[k]
                rhs[node] += sub_g[k] * sub_v0[k]
        for k in range(ovpd_idx.size):
            node = ovpd_idx[k]
            if voltages[node] > ovpd_v_on[k] + 1e-6:
                diag[node] += ovpd_g[k]
                rhs[node] += ovpd_g[k] * ovpd_v_on[k]
        for k in range(train_idx.size):
            power = train_p[k]
            if abs(power) > 1e-9:
                v_abs = abs(voltages[train_idx[k]])
                if v_abs < v_min_power:
                    v_abs = v_min_power
                rhs[train_idx[k]] -= power / v_abs
        for k in range(ess_idx.size):
            power = ess_p[k]
            if abs(power) > 1e-9:
                v_abs = abs(voltages[ess_idx[k]])
                if v_abs < v_min_power:
                    v_abs = v_min_power
                rhs[ess_idx[k]] -= power / v_abs
        _thomas_solve(diag, off_diag, rhs, solved)
        max_diff = 0.0
        for i in range(n):
            value = solved[i]
            if value < v_min:
                value = v_min
            elif value > v_max:
                value = v_max
            next_value = (1.0 - damping) * voltages[i] + damping * value
            diff = abs(next_value - voltages[i])
            if diff > max_diff:
                max_diff = diff
            voltages[i] = next_value
        if max_diff <= tol:
            iteration_converged = True
            break

    m = sub_idx.size
    source_p = np.zeros(m, dtype=np.float64)
    network_p = np.zeros(m, dtype=np.float64)
    currents = np.zeros(m, dtype=np.float64)
    losses = np.zeros(m, dtype=np.float64)
    for k in range(m):
        node = sub_idx[k]
        current = (sub_v0[k] - voltages[node]) * sub_g[k]
        if current < 0.0:
            current = 0.0
        currents[k] = current
        source_p[k] = sub_v0[k] * current
        network_p[k] = voltages[node] * current
        losses[k] = current * current / sub_g[k]

    ovpd_count = ovpd_idx.size
    ovpd_i = np.zeros(ovpd_count, dtype=np.float64)
    ovpd_p = np.zeros(ovpd_count, dtype=np.float64)
    for k in range(ovpd_count):
        node = ovpd_idx[k]
        if voltages[node] > ovpd_v_on[k] + 1e-6:
            current = (voltages[node] - ovpd_v_on[k]) * ovpd_g[k]
            ovpd_i[k] = current
            ovpd_p[k] = voltages[node] * current

    line_loss = 0.0
    for k in range(branch_i.size):
        dv = voltages[branch_i[k]] - voltages[branch_j[k]]
        line_loss += dv * dv * branch_g[k]

    residual_a = np.empty(n, dtype=np.float64)
    for i in range(n):
        value = diag_base[i] * voltages[i]
        if i > 0:
            value += off_diag[i - 1] * voltages[i - 1]
        if i < n - 1:
            value += off_diag[i] * voltages[i + 1]
        residual_a[i] = value
    scale = np.zeros(n, dtype=np.float64)
    for k in range(m):
        node = sub_idx[k]
        residual_a[node] -= currents[k]
        scale[node] += abs(currents[k] * voltages[node])
    for k in range(ovpd_count):
        node = ovpd_idx[k]
        residual_a[node] += ovpd_i[k]
        scale[node] += abs(ovpd_i[k] * voltages[node])
    for k in range(train_idx.size):
        node = train_idx[k]
        power = train_p[k]
        v_abs = abs(voltages[node])
        if v_abs < v_min_power:
            v_abs = v_min_power
        residual_a[node] += power / v_abs
        scale[node] += abs(power)
    for k in range(ess_idx.size):
        node = ess_idx[k]
        power = ess_p[k]
        v_abs = abs(voltages[node])
        if v_abs < v_min_power:
            v_abs = v_min_power
        residual_a[node] += power / v_abs
        scale[node] += abs(power)

    residual_max = 0.0
    margin_max = -1e18
    node_scale_sum = 0.0
    for i in range(n):
        residual_w = abs(voltages[i] * residual_a[i])
        if residual_w > residual_max:
            residual_max = residual_w
        margin = residual_w - rel_tol * scale[i]
        if margin > margin_max:
            margin_max = margin
        node_scale_sum += scale[i]

    balance = 0.0
    for k in range(m):
        balance += network_p[k]
    for k in range(train_idx.size):
        balance -= train_p[k]
    for k in range(ess_idx.size):
        balance -= ess_p[k]
    balance -= line_loss
    for k in range(ovpd_count):
        balance -= ovpd_p[k]

    bound_active = False
    for i in range(n):
        if voltages[i] <= v_min + max(tol, 1e-4) or voltages[i] >= v_max - max(tol, 1e-4):
            bound_active = True
            break

    return (voltages, last_iter, iteration_converged, source_p, network_p, currents, losses,
            line_loss, residual_max, margin_max, balance, node_scale_sum, bound_active, ovpd_p)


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
    power_residual_max_w: float = float("inf")
    voltage_bound_active: bool = False
    iteration_converged: bool = False
    ovpd_powers: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))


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
        # JIT tables: Y_line is symmetric tridiagonal (nodes sorted by chain
        # position) and every stamp only touches the diagonal or RHS.
        ground = float(getattr(self.cfg, "POWERFLOW_GROUND_CONDUCTANCE", 1e-7))
        self._diag_base = np.diag(self.Y_line).astype(np.float64).copy()
        self._diag_base += ground
        self._off_diag = np.zeros(max(self.num_nodes - 1, 0), dtype=np.float64)
        for branch in self.branches:
            i = self.node_index_map[branch.from_node]
            j = self.node_index_map[branch.to_node]
            self._off_diag[min(i, j)] = -1.0 / float(branch.resistance)
        self._train_idx = np.asarray(self.train_node_indices, dtype=np.int64)
        self._ess_idx = np.asarray(self.storage_node_indices, dtype=np.int64)
        self._branch_i = np.asarray([self.node_index_map[b.from_node] for b in self.branches],
                                    dtype=np.int64)
        self._branch_j = np.asarray([self.node_index_map[b.to_node] for b in self.branches],
                                    dtype=np.int64)
        self._branch_g = np.asarray([1.0 / float(b.resistance) for b in self.branches], dtype=np.float64)
        # Vectorised stamping tables (indices are unique per category).
        self._sub_idx = np.asarray(self.substation_node_indices, dtype=np.int64)
        self._sub_v0 = np.asarray([float(s.v_no_load) for s in self.substations], dtype=float)
        self._sub_g = np.asarray([1.0 / max(float(s.internal_resistance), 1e-12)
                                  for s in self.substations], dtype=float)

        # Ground overvoltage protection devices (OVPD).  One per substation
        # node: a shunt sink that stays open below ``OVPD_TURN_ON_V`` and, above
        # it, regulates the node towards that voltage.  Without it the only
        # overvoltage sink is the onboard brake resistor, whose finite cap
        # (V_MAX_LIMIT^2 / BRAKE_RESISTOR_OHM) can be smaller than the available
        # regenerative power; the surplus then had nowhere to go and the solver
        # pinned the node at the numerical POWERFLOW_MAX_VOLTAGE clamp, leaving
        # a megawatt-scale KCL violation that was scored as an energy penalty.
        # The conductance is sized so the device absorbs exactly its rated power
        # at ``OVPD_CEILING_V``, giving a smooth monotone V-P characteristic.
        ovpd_enabled = bool(getattr(self.cfg, "OVPD_ENABLED", True))
        ovpd_rated_w = float(getattr(self.cfg, "OVPD_RATED_POWER_W", 4.0e6))
        ovpd_v_on = float(getattr(self.cfg, "OVPD_TURN_ON_V",
                                  getattr(self.cfg, "V_MAX_LIMIT", 1800.0)))
        ovpd_v_ceiling = float(getattr(self.cfg, "OVPD_CEILING_V",
                                       getattr(self.cfg, "POWERFLOW_MAX_VOLTAGE", 2200.0)))
        if (ovpd_enabled and self.substations and ovpd_rated_w > 0.0
                and ovpd_v_ceiling > ovpd_v_on + 1e-9):
            ovpd_g_value = ovpd_rated_w / (ovpd_v_ceiling * (ovpd_v_ceiling - ovpd_v_on))
            self._ovpd_idx = np.asarray(self.substation_node_indices, dtype=np.int64)
            self._ovpd_v_on = np.full(len(self.substation_node_indices), ovpd_v_on, dtype=float)
            self._ovpd_g = np.full(len(self.substation_node_indices), ovpd_g_value, dtype=float)
        else:
            self._ovpd_idx = np.zeros(0, dtype=np.int64)
            self._ovpd_v_on = np.zeros(0, dtype=float)
            self._ovpd_g = np.zeros(0, dtype=float)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def solve_grid_power(self, dt: float = 1.0, current_time: float | None = None) -> dict:
        dt = float(dt)
        raw_train_powers = np.array([float(t.power_demand) for t in self.trains], dtype=float)
        train_grid_powers = raw_train_powers.copy()
        storage_powers = np.zeros(len(self.storage_units), dtype=float)
        # This audit is populated by the V25 regenerative-source gate below.
        # Keeping it on the network result makes the energy source test
        # inspectable without changing the learned action itself.
        self._v226_regen_source_audit = self._empty_regen_source_audit()

        if len(self.trains) == 0 and len(self.storage_units) == 0:
            base = self._solve_power_flow(np.zeros(0), np.zeros(0))
            return self._make_result_dict(base, raw_train_powers, train_grid_powers, storage_powers, np.zeros(0), dt)

        # Sequential but voltage-consistent dispatch for one time step.  Storage
        # first reacts to the voltage that would appear without storage, then its
        # command is reduced by bisection if the final voltage would cross back
        # through the activation threshold.  The train chopper is the last resort
        # for regenerated energy that storage and other trains cannot absorb.
        direct_mode = bool(self.storage_units) and all(
            getattr(unit, "direct_power_w", None) is not None for unit in self.storage_units)
        if direct_mode:
            # A learned direct command is independent of the no-storage
            # voltage, so the three no-storage solves of the threshold
            # fixed point are unnecessary.  Start from the raw injection and
            # let the voltage limiter and chopper dispatch settle.
            storage_powers = np.asarray(
                [float(unit.direct_power_w) for unit in self.storage_units], dtype=float)
            for _ in range(2):
                limited_storage = self._limit_storage_powers_by_voltage(train_grid_powers, storage_powers)
                new_train_grid = self._dispatch_regenerative_power(raw_train_powers, limited_storage)
                storage_change = float(np.max(np.abs(limited_storage - storage_powers))) if len(limited_storage) else 0.0
                train_change = float(np.max(np.abs(new_train_grid - train_grid_powers))) if len(new_train_grid) else 0.0
                storage_powers = limited_storage
                train_grid_powers = new_train_grid
                if max(storage_change, train_change) <= 100.0:
                    break
        elif len(self.storage_units):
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

            # Apply the counterfactual source test once to the converged
            # voltage-limited MAPPO request.  Repeating the expensive
            # no-storage solve inside every fixed-point iteration adds no
            # safety, because this operation only reduces charging power.
            # ``_limit_storage_powers_by_voltage`` protects the converter from
            # voltage-inconsistent commands, but a final energy-limit check is
            # still required here.  In particular, an ESS can reach its SOC
            # boundary after the earlier fixed-point passes.  Previously the
            # final power-flow used the pre-limit value while ``update_state``
            # silently reduced the value used for SOC integration.  That made
            # the network receive fictitious ESS support and caused the plotted
            # adapter history to disagree with the actual physical-step trace.
            # First apply it before the counterfactual regenerative-source test:
            # the test itself must also see the power that can physically be
            # delivered.  Apply it again after that test as a defensive
            # invariant if a future source-gate implementation modifies power.
            storage_powers = self._limit_storage_powers_by_energy(storage_powers, dt)
            storage_powers = self._limit_storage_charging_to_regen(raw_train_powers, storage_powers)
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
            direct = getattr(storage, "direct_power_w", None)
            if direct is None:
                powers[i] = float(storage.compute_network_power(float(voltages[node_idx]), dt))
            else:
                # Learned direct action already expressed as a network power
                # command (+ charge / - discharge); physical limits (rating,
                # SOC, converter) are still enforced downstream by
                # _limit_storage_powers_by_energy and _limit_storage_powers_by_voltage.
                powers[i] = float(direct)
        # The V18 fixed comparator must not use a hidden ESS-to-ESS energy path.
        # A mixed vector would charge at one storage node and discharge at
        # another in the same second, transferring energy through the traction
        # network.  Retain only the direction with the greater normalized local
        # threshold request, matching V18's single-direction physical rule.
        if len(powers) and all(bool(getattr(unit, "no_exchange_fixed_threshold", False)) for unit in self.storage_units):
            charge = float(np.sum(np.maximum(powers, 0.0)))
            discharge = float(np.sum(np.maximum(-powers, 0.0)))
            if charge > 1e-9 and discharge > 1e-9:
                if charge >= discharge:
                    powers[powers < 0.0] = 0.0
                else:
                    powers[powers > 0.0] = 0.0
        return powers

    def _limit_storage_powers_by_energy(self, target_storage: np.ndarray, dt: float) -> np.ndarray:
        """Return the actually feasible ESS powers for this physical step.

        This must run before the final grid solve, rather than only inside
        ``WaysideSupercapacitor.update_state``.  Otherwise the power-flow and
        the stored energy can describe two different ESS actions at an SOC
        boundary.
        """
        powers = np.asarray(target_storage, dtype=float).copy()
        if len(powers) != len(self.storage_units):
            raise ValueError("storage power length mismatch for energy limit")
        step = max(float(dt), 1e-9)
        for index, storage in enumerate(self.storage_units):
            powers[index] = float(storage._limit_by_energy(float(powers[index]), step))
        return powers

    # ------------------------------------------------------------------
    # V25 regenerative-source charging gate
    # ------------------------------------------------------------------
    def _empty_regen_source_audit(self) -> dict[str, float]:
        result = {
            "v226_regen_source_gate_active": 0.0,
            "v226_requested_charge_w": 0.0,
            "v226_executed_charge_w": 0.0,
            "v226_source_clipped_charge_w": 0.0,
            "v226_baseline_grid_w": 0.0,
            "v226_final_grid_w": 0.0,
            "v226_grid_assisted_charge_w": 0.0,
            "v226_baseline_brake_w": 0.0,
            "v226_brake_reduction_w": 0.0,
            "v226_charge_scale": 1.0,
            "v226_baseline_excess_v": 0.0,
            "v226_chopper_saturated": 0.0,
            "grid_charge_rel_tolerance": float(getattr(
                self.storage_units[0], "grid_charge_rel_tolerance", 0.001))
                if self.storage_units else 0.001,
            "v226_reject_grid": 0.0,
            "v226_reject_brake": 0.0,
            "v226_full_reject": 0.0,
            "v226_partial_clip": 0.0,
            "v232_uniform_executed_charge_w": 0.0,
            "v232_coordinate_recovered_charge_w": 0.0,
            "coordinate_gate_iterations": float(getattr(
                self.storage_units[0], "coordinate_gate_iterations", 5))
                if self.storage_units else 5.0,
            "v237_balance_source_gate_active": 0.0,
            "v237_balance_charge_allowance_w": 0.0,
            "v237_balance_transfer_w": 0.0,
            "v237_balance_grid_loss_w": 0.0,
            "v237_balance_grid_loss_ratio": 0.0,
        }
        for index in range(len(self.storage_units)):
            result[f"v232_ess{index + 1}_source_clipped_w"] = 0.0
        return result

    @staticmethod
    def _total_brake_power(raw_train_powers: np.ndarray, train_grid_powers: np.ndarray) -> float:
        regen = raw_train_powers < 0.0
        return float(np.sum(np.maximum(train_grid_powers[regen] - raw_train_powers[regen], 0.0)))

    def _evaluate_regen_source_candidate(
        self,
        raw_train_powers: np.ndarray,
        storage_powers: np.ndarray,
    ) -> tuple[np.ndarray, PowerFlowResult, float, float]:
        """Return train dispatch, flow, grid import and brake dissipation."""
        train_grid = self._dispatch_regenerative_power(raw_train_powers, storage_powers)
        flow = self._solve_power_flow(train_grid, storage_powers)
        grid = float(np.sum(flow.substation_source_powers))
        brake = self._total_brake_power(raw_train_powers, train_grid)
        return train_grid, flow, grid, brake

    def _limit_storage_charging_to_regen(
        self,
        raw_train_powers: np.ndarray,
        target_storage: np.ndarray,
    ) -> np.ndarray:
        """Keep learned ESS charging on verified braking energy only.

        The policy still chooses the common charge task and the ESS shares.  We
        only scale its *positive* storage-power vector if a counterfactual
        no-ESS power-flow solve proves that the proposed charge would increase
        traction-substation import or consume more than the reduction in
        braking-resistor dissipation.  This is an electrical source constraint,
        not a fixed-voltage or fixed-threshold control law.

        Two sources of "verified regeneration" are accepted.  The original test
        only accepted charge backed by a reduction in braking-resistor
        dissipation.  That measure goes blind during hard braking, because the
        onboard chopper is already saturated at its V_MAX_LIMIT²/R cap: charging
        no longer reduces resistor dissipation, it reduces the regenerative
        overvoltage instead.  The gate therefore also accepts charge whenever the
        no-charge baseline is already in regenerative overvoltage (any node above
        V_MAX_LIMIT), which is exactly the chopper-saturated hard-braking regime.
        The grid-import check is kept for both proofs and uses a small relative
        tolerance so a marginal substation re-engagement (a few hundred W out of
        MW) at the 1600-V transition does not reject an otherwise regenerative
        charge.
        """
        powers = np.asarray(target_storage, dtype=float).copy()
        if len(powers) == 0:
            return powers
        gate_enabled = bool(getattr(self.storage_units[0], "regen_only_charge_gate", False))
        requested_charge = float(np.sum(np.maximum(powers, 0.0)))
        if (not gate_enabled) or requested_charge <= 1e-6:
            self._v226_regen_source_audit = self._empty_regen_source_audit()
            self._v226_regen_source_audit["v226_requested_charge_w"] = requested_charge
            self._v226_regen_source_audit["v226_executed_charge_w"] = requested_charge
            # V25.25 audit-only branch: the source gate is off and charge is
            # executed unchecked, but the caller asked for the no-ESS
            # counterfactual so the grid/regenerative split of the executed
            # charge is still reported.  The measurement never clips anything:
            # grid_increase is the extra substation import the charge causes,
            # and any brake reduction is certified regenerative capture.
            if requested_charge > 1e-6 and bool(getattr(
                    self.storage_units[0], "grid_charge_audit", False)):
                discharge = np.minimum(powers, 0.0)
                _, _, baseline_grid, baseline_brake = self._evaluate_regen_source_candidate(
                    raw_train_powers, discharge)
                _, _, final_grid, final_brake = self._evaluate_regen_source_candidate(
                    raw_train_powers, powers)
                grid_increase = max(0.0, final_grid - baseline_grid)
                brake_reduction = max(0.0, baseline_brake - final_brake)
                self._v226_regen_source_audit.update({
                    "v226_regen_source_gate_active": 0.0,
                    "v226_baseline_grid_w": baseline_grid,
                    "v226_final_grid_w": final_grid,
                    "v226_grid_assisted_charge_w": grid_increase,
                    "v226_baseline_brake_w": baseline_brake,
                    "v226_brake_reduction_w": brake_reduction,
                    "v226_charge_scale": 1.0,
                })
            return powers

        tolerance = max(float(getattr(self.storage_units[0], "grid_charge_tolerance_w", 100.0)), 0.0)
        # R4 keeps the exact global source proof, with a 0.1% numerical
        # allowance so nonlinear solver noise does not discard useful capture.
        # It is scaled by executed charge, so mostly clipped requests do not
        # receive a disproportionately large grid allowance.
        rel_tolerance = max(float(getattr(self.storage_units[0], "grid_charge_rel_tolerance", 0.001)), 0.0)
        # Zero is deliberately the default: the conservative first-scale plus
        # its exact source check needs only two extra power-flow solves.  A
        # positive value asks for optional bisection to recover a little more
        # verified regeneration, at a substantial runtime cost.
        iterations = int(max(0, getattr(self.storage_units[0], "regen_gate_iterations", 0)))
        discharge = np.minimum(powers, 0.0)
        charge = np.maximum(powers, 0.0)
        balance_gate = bool(getattr(self.storage_units[0], "v237_balance_gate_active", False))
        balance_allowance = np.asarray([
            max(float(getattr(unit, "v237_balance_charge_allowance_w", 0.0)), 0.0)
            for unit in self.storage_units
        ], dtype=float)
        balance_discharge_allowance = np.asarray([
            max(float(getattr(unit, "v237_balance_discharge_allowance_w", 0.0)), 0.0)
            for unit in self.storage_units
        ], dtype=float)
        balance_allowance_w = float(np.sum(np.minimum(charge, balance_allowance))) if balance_gate else 0.0
        balance_loss_ratio = max(float(getattr(
            self.storage_units[0], "v237_balance_grid_loss_ratio", 0.0)), 0.0)
        balance_discharge_allowance_w = float(np.sum(np.minimum(
            np.maximum(-powers,0.0),balance_discharge_allowance))) if balance_gate else 0.0

        # A deadband transfer must be clipped as one indivisible charge/
        # discharge pair.  The normal regenerative gate below holds discharge
        # fixed while searching charge, which is correct for train braking but
        # would leave a donor discharging alone if a balancing receiver were
        # voltage-clipped.  Handle the pure R6-D residual here and scale both
        # sides by the same alpha.
        if balance_gate and balance_allowance_w>1e-6 and balance_discharge_allowance_w>1e-6:
            pair_request=min(requested_charge,float(np.sum(np.maximum(-powers,0.0))),
                             balance_allowance_w,balance_discharge_allowance_w)
            paired=np.zeros_like(powers)
            charge_sum=float(np.sum(charge)); discharge_sum=float(np.sum(np.maximum(-powers,0.0)))
            paired+=charge*(pair_request/max(charge_sum,1e-9))
            paired-=np.maximum(-powers,0.0)*(pair_request/max(discharge_sum,1e-9))
            _, _, zero_grid, zero_brake=self._evaluate_regen_source_candidate(raw_train_powers,np.zeros_like(powers))
            balance_low=float(getattr(self.storage_units[0],"v237_balance_deadband_low_v",-np.inf))
            balance_high=float(getattr(self.storage_units[0],"v237_balance_deadband_high_v",np.inf))

            def balance_trial(alpha: float) -> tuple[np.ndarray,float,float,float,bool]:
                candidate=float(alpha)*paired
                _,flow,grid,brake=self._evaluate_regen_source_candidate(raw_train_powers,candidate)
                loss=max(0.0,grid-zero_grid)
                local_v=np.asarray(flow.voltages,dtype=float)[np.asarray(self.storage_node_indices,dtype=int)]
                voltage_ok=bool(np.all((local_v>=balance_low)&(local_v<=balance_high)))
                transfer=float(alpha)*pair_request
                ok=bool(voltage_ok and loss<=tolerance+balance_loss_ratio*transfer+1e-6)
                return candidate,grid,brake,loss,ok

            requested_candidate,requested_grid,requested_brake,requested_loss,requested_ok=balance_trial(1.0)
            candidate=requested_candidate; final_grid=requested_grid; final_brake=requested_brake; grid_loss=requested_loss
            alpha=1.0
            if not requested_ok:
                low_alpha,high_alpha=0.0,1.0
                candidate,final_grid,final_brake,grid_loss,_=balance_trial(0.0)
                for _ in range(max(iterations,3)):
                    mid=.5*(low_alpha+high_alpha)
                    tested,grid,brake,loss,ok=balance_trial(mid)
                    if ok:
                        low_alpha=mid; candidate,final_grid,final_brake,grid_loss=tested,grid,brake,loss
                    else:
                        high_alpha=mid
                alpha=low_alpha
            executed_charge=float(np.sum(np.maximum(candidate,0.0)))
            transfer=min(executed_charge,float(np.sum(np.maximum(-candidate,0.0))))
            self._v226_regen_source_audit={
                "v226_regen_source_gate_active":1.0,
                "v226_requested_charge_w":requested_charge,
                "v226_executed_charge_w":executed_charge,
                "v226_source_clipped_charge_w":max(0.0,requested_charge-executed_charge),
                "v226_baseline_grid_w":zero_grid,
                "v226_final_grid_w":final_grid,
                "v226_grid_assisted_charge_w":0.0,
                "v226_baseline_brake_w":zero_brake,
                "v226_brake_reduction_w":max(0.0,zero_brake-final_brake),
                "v226_charge_scale":executed_charge/max(requested_charge,1e-9),
                "v226_baseline_excess_v":0.0,
                "v226_chopper_saturated":0.0,
                "grid_charge_rel_tolerance":rel_tolerance,
                "v226_reject_grid":float(requested_loss>tolerance+balance_loss_ratio*pair_request+1e-6),
                "v226_reject_brake":0.0,
                "v226_full_reject":float(requested_charge>1e3 and executed_charge<=.01*requested_charge),
                "v226_partial_clip":float(requested_charge>1e3 and .01*requested_charge<executed_charge<.99*requested_charge),
                "v232_uniform_executed_charge_w":executed_charge,
                "v232_coordinate_recovered_charge_w":0.0,
                "coordinate_gate_iterations":0.0,
                "v237_balance_source_gate_active":1.0,
                "v237_balance_charge_allowance_w":balance_allowance_w,
                "v237_balance_transfer_w":transfer,
                "v237_balance_grid_loss_w":grid_loss if transfer>1e-6 else 0.0,
                "v237_balance_grid_loss_ratio":grid_loss/max(transfer,1.0),
            }
            for index in range(len(charge)):
                self._v226_regen_source_audit[f"v232_ess{index+1}_source_clipped_w"]=max(
                    0.0,float(charge[index])-max(float(candidate[index]),0.0))
            return candidate
        # Hold every simultaneous learned discharge fixed in the reference
        # case and remove *only* the positive charge component.  Comparing
        # against a zero-ESS case would let a discharging ESS mask the grid
        # import of another ESS that is charging, which is not an acceptable
        # proof that the charge came from train regeneration.
        _, baseline_flow, baseline_grid, baseline_brake = self._evaluate_regen_source_candidate(raw_train_powers, discharge)
        # Active balancing is certified against the same operating point with
        # all ESS powers removed.  Comparing with the discharge-only baseline
        # would incorrectly label the receiver's entire charge as grid energy,
        # even though the donor ESS is the source.  Only the small incremental
        # network loss may be supplied by substations.
        if balance_gate:
            _, _, balance_baseline_grid, _ = self._evaluate_regen_source_candidate(
                raw_train_powers, np.zeros_like(powers))
        else:
            balance_baseline_grid = baseline_grid
        # Regenerative overvoltage: when the no-charge baseline already has any
        # node above V_MAX_LIMIT, the braking chopper is saturated and every
        # absorbed watt is surplus that would otherwise push the network over
        # the voltage limit.  This surplus is invisible to the brake-reduction
        # measure below (the chopper stays at its cap), so it must be recognised
        # explicitly or the gate rejects ALL charging during hard braking.
        voltage_limit = float(self.cfg.V_MAX_LIMIT)
        baseline_excess = float(np.sum(np.maximum(baseline_flow.voltages - voltage_limit, 0.0)))
        chopper_saturated = baseline_excess > 1e-6
        # During chopper-saturated braking the absorbable regenerative surplus
        # exceeds what baseline_brake measures (the chopper stays at its cap),
        # so a large MAPPO request must be scaled to the grid re-engagement
        # boundary instead of all-or-nothing rejected.  Guarantee a small
        # bisection in this regime regardless of the configured iterations.
        if chopper_saturated:
            iterations = max(iterations, 3)

        def evaluate_candidate(candidate: np.ndarray) -> tuple[np.ndarray, float, float, float, bool]:
            candidate = np.asarray(candidate, dtype=float)
            _, flow, grid, brake = self._evaluate_regen_source_candidate(raw_train_powers, candidate)
            actual_charge = float(np.sum(np.maximum(candidate, 0.0)))
            grid_increase = max(0.0, grid - baseline_grid)
            brake_reduction = max(0.0, baseline_brake - brake)
            # A relative grid allowance, when explicitly enabled, scales with the
            # actually executed charge so a mostly-clipped request cannot earn a
            # proportionally large grid allowance.
            grid_tolerance = max(tolerance, rel_tolerance * actual_charge)
            # Charging is regenerative-backed if it either reduces braking
            # resistor dissipation (normal surplus) or the baseline is already
            # in chopper-saturated regenerative overvoltage (hard braking),
            # where any absorbed watt consumes regen that would otherwise be
            # wasted as overvoltage.
            backed = bool((actual_charge <= brake_reduction + tolerance + 1e-6) or chopper_saturated)
            transfer_source = min(
                actual_charge,
                float(np.sum(np.maximum(-candidate, 0.0))),
                balance_allowance_w,
            ) if balance_gate else 0.0
            balance_grid_loss = max(0.0, grid - balance_baseline_grid)
            balance_low = float(getattr(self.storage_units[0], "v237_balance_deadband_low_v", -np.inf))
            balance_high = float(getattr(self.storage_units[0], "v237_balance_deadband_high_v", np.inf))
            balance_v = np.asarray(flow.voltages,dtype=float)[np.asarray(self.storage_node_indices,dtype=int)]
            balance_voltage_ok = bool(np.all((balance_v>=balance_low)&(balance_v<=balance_high)))
            balance_feasible = bool(
                transfer_source > 1e-6
                and actual_charge <= transfer_source + brake_reduction + tolerance + 1e-6
                and balance_grid_loss <= tolerance + balance_loss_ratio * transfer_source + 1e-6
                and balance_voltage_ok
            )
            feasible = bool((grid_increase <= grid_tolerance + 1e-6 and backed) or balance_feasible)
            return candidate, grid, brake, grid_increase, feasible

        def trial(alpha: float) -> tuple[np.ndarray, float, float, float, bool]:
            return evaluate_candidate(discharge + float(alpha) * charge)

        # Telemetry must explain why an attempted MAPPO charge was clipped.
        # Evaluate the original requested magnitude once, separately from the
        # accepted/bisected result used for physical execution.  These flags
        # are diagnostics only; they never alter the gate or controller.
        _, requested_grid, requested_brake, requested_grid_increase, _ = trial(1.0)
        requested_brake_reduction = max(0.0, baseline_brake - requested_brake)
        requested_grid_tolerance = max(tolerance, rel_tolerance * requested_charge)
        request_reject_grid = bool(requested_grid_increase > requested_grid_tolerance + 1e-6)
        request_reject_brake = bool((requested_charge > requested_brake_reduction + tolerance + 1e-6) and not chopper_saturated)

        # Brake dissipation in the otherwise identical (discharge-only) case
        # is the immediately available surplus regenerative power in the usual
        # regime, so it provides a cheap first scale.  It is *not* an upper
        # bound during chopper-saturated braking: the finite chopper is already
        # at its cap while residual train regeneration is still pushing voltage
        # above V_MAX_LIMIT.  In that case search the complete MAPPO request;
        # the strict incremental-grid test below, not a hand-written voltage
        # command, determines the largest physically source-compliant part.
        initial_scale=float(np.clip((baseline_brake-tolerance)/max(requested_charge,1e-9),0.0,1.0))
        search_high=1.0 if (chopper_saturated or (balance_gate and balance_allowance_w>1e-6)) else initial_scale
        candidate, final_grid, final_brake, grid_increase, feasible = trial(search_high)
        scale = search_high
        if not feasible:
            # Zero charge is always feasible.  The default is to reject the
            # whole infeasible request, which is conservative and keeps the
            # per-step source audit cheap.  Optional bisection preserves the
            # MAPPO share vector while recovering the largest verified task.
            low, high = 0.0, search_high
            candidate, final_grid, final_brake, grid_increase, _ = trial(0.0)
            if iterations:
                for _ in range(iterations):
                    mid = 0.5 * (low + high)
                    tested, grid, brake, increase, ok = trial(mid)
                    if ok:
                        low = mid
                        candidate, final_grid, final_brake, grid_increase = tested, grid, brake, increase
                    else:
                        high = mid
            scale = low

        # R4 first retains the conservative fleet-wide feasible result, then
        # recovers additional charge one ESS at a time.  The old uniform scale
        # allowed one poorly located share to suppress every other ESS.  Each
        # coordinate addition is subjected to the exact same counterfactual
        # grid/brake proof, so this changes neither the actor's requested upper
        # bounds nor the regenerative-source integrity guarantee.
        uniform_executed_charge = float(np.sum(np.maximum(candidate, 0.0)))
        coordinate_iterations = int(max(0, getattr(
            self.storage_units[0], "coordinate_gate_iterations", 0)))
        if coordinate_iterations > 0 and uniform_executed_charge < requested_charge - 1e-6:
            radius = max(float(getattr(
                self.storage_units[0], "coordinate_gate_radius_m", 2200.0)), 0.0)
            local_regen = np.zeros(len(charge), dtype=float)
            for index, unit in enumerate(self.storage_units):
                position = float(getattr(unit, "position", 0.0))
                for train, raw_power in zip(self.trains, raw_train_powers):
                    if raw_power < 0.0 and abs(float(getattr(train, "position", 0.0)) - position) <= radius:
                        local_regen[index] += -float(raw_power)
            # Prefer a proven nearby source; for equal source evidence, refill
            # the lower-SOC unit first.  This order only chooses which actor-
            # requested coordinate receives the remaining feasibility budget.
            order = sorted(
                range(len(charge)),
                key=lambda index: (
                    local_regen[index],
                    -float(getattr(self.storage_units[index], "soc", 0.0)),
                    charge[index],
                ),
                reverse=True,
            )
            for index in order:
                current_charge = max(float(candidate[index]), 0.0)
                remaining = max(float(charge[index]) - current_charge, 0.0)
                if remaining <= 1e-6:
                    continue
                base_candidate = candidate.copy()
                full = base_candidate.copy()
                full[index] += remaining
                tested, grid, brake, increase, ok = evaluate_candidate(full)
                if ok:
                    candidate, final_grid, final_brake, grid_increase = tested, grid, brake, increase
                    continue
                low, high = 0.0, 1.0
                best = base_candidate
                _, best_grid, best_brake, best_increase, _ = evaluate_candidate(best)
                for _ in range(coordinate_iterations):
                    mid = 0.5 * (low + high)
                    tested = base_candidate.copy()
                    tested[index] += mid * remaining
                    tested, grid, brake, increase, ok = evaluate_candidate(tested)
                    if ok:
                        low = mid
                        best, best_grid, best_brake, best_increase = tested, grid, brake, increase
                    else:
                        high = mid
                candidate, final_grid, final_brake, grid_increase = best, best_grid, best_brake, best_increase

        executed_charge = float(np.sum(np.maximum(candidate, 0.0)))
        brake_reduction = max(0.0, baseline_brake - final_brake)
        balance_transfer = (min(executed_charge,float(np.sum(np.maximum(-candidate,0.0))),balance_allowance_w)
                            if balance_gate else 0.0)
        balance_grid_loss = max(0.0,final_grid-balance_baseline_grid) if balance_transfer>1e-6 else 0.0
        scale = executed_charge / max(requested_charge, 1e-9)
        self._v226_regen_source_audit = {
            "v226_regen_source_gate_active": 1.0,
            "v226_requested_charge_w": requested_charge,
            "v226_executed_charge_w": executed_charge,
            "v226_source_clipped_charge_w": max(0.0, requested_charge - executed_charge),
            "v226_baseline_grid_w": baseline_grid,
            "v226_final_grid_w": final_grid,
            # Remove the receiver power that is certified as ESS-sourced.  Its
            # actual network loss is reported separately below.
            "v226_grid_assisted_charge_w": max(0.0, grid_increase-balance_transfer),
            "v226_baseline_brake_w": baseline_brake,
            "v226_brake_reduction_w": brake_reduction,
            "v226_charge_scale": scale,
            "v226_baseline_excess_v": baseline_excess,
            "v226_chopper_saturated": float(chopper_saturated),
            "grid_charge_rel_tolerance": rel_tolerance,
            "v226_reject_grid": float(request_reject_grid),
            "v226_reject_brake": float(request_reject_brake),
            "v226_full_reject": float(requested_charge > 1e3 and executed_charge <= 0.01 * requested_charge),
            "v226_partial_clip": float(requested_charge > 1e3 and executed_charge > 0.01 * requested_charge and executed_charge < 0.99 * requested_charge),
            "v232_uniform_executed_charge_w": uniform_executed_charge,
            "v232_coordinate_recovered_charge_w": max(0.0, executed_charge - uniform_executed_charge),
            "coordinate_gate_iterations": float(coordinate_iterations),
            "v237_balance_source_gate_active": float(balance_gate),
            "v237_balance_charge_allowance_w": balance_allowance_w,
            "v237_balance_transfer_w": balance_transfer,
            "v237_balance_grid_loss_w": balance_grid_loss,
            "v237_balance_grid_loss_ratio": balance_grid_loss/max(balance_transfer,1.0),
        }
        for index in range(len(charge)):
            self._v226_regen_source_audit[f"v232_ess{index + 1}_source_clipped_w"] = max(
                0.0, float(charge[index]) - max(float(candidate[index]), 0.0))
        return candidate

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
            # Audit only: expose why the physical voltage limiter changed a
            # learned command.  These flags never feed back into the command.
            unit.v212_voltage_limit_code = 0
            if abs(target) <= 1e-6:
                continue
            node_idx = self.storage_node_indices[idx]

            # V18 continuous controller: converter commands may begin around
            # nominal voltage instead of being blocked by the fixed comparator's
            # 1660/1540-V thresholds.  Only hard low/high safety bounds remain
            # in this numerical limiter; rated power and SOC are enforced by
            # WaysideSupercapacitor._limit_by_energy before this point.
            if bool(getattr(unit, "converter_continuous_mode", False)):
                if target > 0.0:
                    threshold = float(getattr(unit, "converter_charge_floor_v", 1400.0))
                    test = powers.copy(); test[idx] = target
                    if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) >= threshold:
                        continue
                    test[idx] = 0.0
                    if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) < threshold:
                        powers[idx] = 0.0
                        unit.v212_voltage_limit_code = 1  # no charge headroom at floor
                        continue
                    low, high = 0.0, target
                    for _ in range(n_iter):
                        mid = 0.5 * (low + high); test[idx] = mid
                        if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) >= threshold:
                            low = mid
                        else:
                            high = mid
                    powers[idx] = low
                    unit.v212_voltage_limit_code = 2  # charge partially clipped at floor
                    continue
                threshold = float(getattr(unit, "converter_discharge_ceiling_v", 1800.0))
                test = powers.copy(); test[idx] = target
                if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) <= threshold:
                    continue
                test[idx] = 0.0
                if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) > threshold:
                    powers[idx] = 0.0
                    unit.v212_voltage_limit_code = 3  # no discharge headroom at ceiling
                    continue
                low, high = target, 0.0
                for _ in range(n_iter):
                    mid = 0.5 * (low + high); test[idx] = mid
                    if float(self._solve_power_flow(train_grid_powers, test).voltages[node_idx]) <= threshold:
                        high = mid
                    else:
                        low = mid
                powers[idx] = high
                unit.v212_voltage_limit_code = 4  # discharge partially clipped at ceiling
                continue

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
        """Limit regenerative injection with a finite chopper-resistor capacity.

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

    def _brake_power_cap_w(self, raw_power: float) -> float:
        """Physical maximum resistor dissipation for one regenerative train.

        The chopper duty cycle may vary below the cap; at its reference voltage
        the resistor can dissipate V²/R.  If that finite capacity is inadequate,
        the final voltage is allowed to remain above V_MAX_LIMIT and the result
        reports the residual condition instead of silently deleting energy.
        """
        resistance = max(float(getattr(self.cfg, "BRAKE_RESISTOR_OHM", 1.0)), 1e-9)
        voltage = max(float(getattr(self.cfg, "V_MAX_LIMIT", 1800.0)), 1.0)
        return float(min(max(0.0, -float(raw_power)), voltage * voltage / resistance))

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
        # ``high`` is the least-negative grid power the finite brake resistor
        # can realise.  The old core used 0 W unconditionally, which made the
        # chopper an unlimited ideal energy sink and left BRAKE_RESISTOR_OHM
        # physically inactive.
        high = min(0.0, raw_power + self._brake_power_cap_w(raw_power))

        p_test = base_powers.copy()
        p_test[train_idx] = high
        v_high = float(self._solve_power_flow(p_test, storage_powers).voltages[node_idx])
        if v_high > voltage_limit + tol:
            return high

        p_test[train_idx] = low
        v_low = float(self._solve_power_flow(p_test, storage_powers).voltages[node_idx])
        if v_low <= voltage_limit + tol:
            return low

        # Secant (regula falsi) root finding on the monotone v(p) curve: the
        # same root as the historical bisection but typically in ~6-8 solves
        # instead of 28, with a bisection fallback for numerical safety.
        target = voltage_limit + tol
        for _ in range(n_iter):
            denominator = v_low - v_high
            if abs(denominator) < 1e-12:
                mid = 0.5 * (low + high)
            else:
                mid = low + (high - low) * (v_low - target) / denominator
                if not (high < mid < low):
                    mid = 0.5 * (low + high)
            p_test[train_idx] = mid
            v_mid = float(self._solve_power_flow(p_test, storage_powers).voltages[node_idx])
            if v_mid > target:
                low, v_low = mid, v_mid
            else:
                high, v_high = mid, v_mid
            if high - low <= 1e-7 * max(abs(raw_power), 1.0):
                break

        return high

    # ------------------------------------------------------------------
    # Fixed-point DC power-flow solve for dispatched powers
    # ------------------------------------------------------------------
    def _solve_power_flow(self, train_grid_powers: Sequence[float], storage_powers: Sequence[float],
                          v_init: np.ndarray | None = None) -> PowerFlowResult:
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

        # Cold start is required for numerical equivalence: the diode
        # substations and voltage clamps make this fixed point non-unique, and
        # a warm start can settle on a different branch (verified >100 V
        # divergence).  v_init is accepted for API compatibility only.
        abs_tol_w = max(float(getattr(self.cfg, "POWERFLOW_ABS_POWER_TOL_W", 10.0)), 0.0)
        rel_tol = max(float(getattr(self.cfg, "POWERFLOW_REL_POWER_TOL", 1e-5)), 0.0)
        if _NUMBA_AVAILABLE:
            (V, last_iter, iteration_converged, sub_source_p, sub_network_p, sub_currents,
             sub_internal_losses, line_loss, residual_max_w, margin_max, balance_error,
             node_scale_sum, bound_active, ovpd_powers) = _solve_and_post_kernel(
                self._diag_base, self._off_diag, self._sub_idx, self._sub_v0, self._sub_g,
                self._ovpd_idx, self._ovpd_v_on, self._ovpd_g,
                self._train_idx, train_grid_powers, self._ess_idx, storage_powers,
                self._branch_i, self._branch_j, self._branch_g,
                v0, v_min_power, v_min, v_max, tol, damping, max_iter, abs_tol_w, rel_tol)
            converged = bool(
                iteration_converged and not bound_active
                and np.isfinite(residual_max_w) and np.isfinite(balance_error)
                and margin_max <= abs_tol_w
                and abs(balance_error) <= abs_tol_w + rel_tol * node_scale_sum)
            return PowerFlowResult(
                voltages=V,
                substation_source_powers=sub_source_p,
                substation_network_powers=sub_network_p,
                substation_currents=sub_currents,
                substation_internal_losses=sub_internal_losses,
                line_loss=float(line_loss),
                converged=converged,
                iterations=last_iter,
                power_residual_max_w=float(residual_max_w),
                voltage_bound_active=bool(bound_active),
                iteration_converged=bool(iteration_converged),
                ovpd_powers=ovpd_powers,
            )
        else:
            V = np.full(self.num_nodes, v0, dtype=float)
            converged = False
            last_iter = 0
            Y_base = self.Y_line + np.eye(self.num_nodes) * g_ground

            for iteration in range(1, max_iter + 1):
                last_iter = iteration
                Y = Y_base.copy()
                I = np.zeros(self.num_nodes, dtype=float)

                self._stamp_substations(Y, I, V)
                for ovpd_k in range(len(self._ovpd_idx)):
                    ovpd_node = int(self._ovpd_idx[ovpd_k])
                    if V[ovpd_node] > self._ovpd_v_on[ovpd_k] + 1e-6:
                        ovpd_g_k = float(self._ovpd_g[ovpd_k])
                        Y[ovpd_node, ovpd_node] += ovpd_g_k
                        I[ovpd_node] += ovpd_g_k * float(self._ovpd_v_on[ovpd_k])
                self._stamp_constant_powers(I, V, train_grid_powers, self.train_node_indices, v_min_power)
                self._stamp_constant_powers(I, V, storage_powers, self.storage_node_indices, v_min_power)

                try:
                    V_solved = np.linalg.solve(Y, I)
                except np.linalg.LinAlgError:
                    V_solved = np.linalg.lstsq(Y, I, rcond=None)[0]

                V_solved = np.minimum(np.maximum(V_solved, v_min), v_max)
                V_next = (1.0 - damping) * V + damping * V_solved

                if np.max(np.abs(V_next - V)) <= tol:
                    V = V_next
                    converged = True
                    break
                V = V_next

        sub_source_p, sub_network_p, sub_currents, sub_internal_losses = self._calculate_substation_outputs(V)
        line_loss = self._calculate_line_loss(V)
        # A clipped fixed point need not satisfy Kirchhoff's current law.
        # Check the final unprojected electrical residual at every node; a
        # global sum alone can hide equal and opposite node errors.
        residual_a = self.Y_line @ V + g_ground * V
        node_power_scale = np.zeros(self.num_nodes, dtype=float)
        for node, current in zip(self.substation_node_indices, sub_currents):
            residual_a[node] -= current
            node_power_scale[node] += abs(float(current * V[node]))
        ovpd_powers = np.zeros(len(self._ovpd_idx), dtype=float)
        for ovpd_k in range(len(self._ovpd_idx)):
            ovpd_node = int(self._ovpd_idx[ovpd_k])
            if V[ovpd_node] > self._ovpd_v_on[ovpd_k] + 1e-6:
                ovpd_current = (float(V[ovpd_node]) - float(self._ovpd_v_on[ovpd_k])) \
                    * float(self._ovpd_g[ovpd_k])
                ovpd_powers[ovpd_k] = float(V[ovpd_node]) * ovpd_current
                residual_a[ovpd_node] += ovpd_current
                node_power_scale[ovpd_node] += abs(ovpd_current * float(V[ovpd_node]))
        for powers, indices in ((train_grid_powers, self.train_node_indices),
                                (storage_powers, self.storage_node_indices)):
            for power, node in zip(powers, indices):
                residual_a[node] += power / max(abs(float(V[node])), v_min_power)
                node_power_scale[node] += abs(float(power))
        residual_w = np.abs(V * residual_a)
        abs_tol_w = max(float(getattr(self.cfg, "POWERFLOW_ABS_POWER_TOL_W", 10.0)), 0.0)
        rel_tol = max(float(getattr(self.cfg, "POWERFLOW_REL_POWER_TOL", 1e-5)), 0.0)
        balance_error = float(np.sum(sub_network_p) - np.sum(train_grid_powers)
                              - np.sum(storage_powers) - line_loss - np.sum(ovpd_powers))
        bound_active = bool(np.any(V <= v_min + max(tol, 1e-4))
                            or np.any(V >= v_max - max(tol, 1e-4)))
        iteration_converged = converged
        converged = bool(
            iteration_converged and not bound_active
            and np.all(np.isfinite(residual_w)) and np.isfinite(balance_error)
            and np.all(residual_w <= abs_tol_w + rel_tol * node_power_scale)
            and abs(balance_error) <= abs_tol_w + rel_tol * float(np.sum(node_power_scale)))
        return PowerFlowResult(
            voltages=V,
            substation_source_powers=sub_source_p,
            substation_network_powers=sub_network_p,
            substation_currents=sub_currents,
            substation_internal_losses=sub_internal_losses,
            line_loss=line_loss,
            converged=converged,
            iterations=last_iter,
            power_residual_max_w=float(np.max(residual_w)),
            voltage_bound_active=bound_active,
            iteration_converged=iteration_converged,
            ovpd_powers=ovpd_powers,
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
        train_voltages = np.array([flow.voltages[idx] for idx in self.train_node_indices], dtype=float)
        storage_voltages = np.array([flow.voltages[idx] for idx in self.storage_node_indices], dtype=float)
        storage_soc = np.array([float(s.soc) for s in self.storage_units], dtype=float)
        storage_energy_kwh = np.array([float(s.energy_kwh) for s in self.storage_units], dtype=float)
        brake_caps = np.asarray([self._brake_power_cap_w(power) for power in raw_train_powers], dtype=float)
        brake_currents = np.divide(
            brake_resistor_powers,
            np.maximum(np.abs(train_voltages), 1.0),
            out=np.zeros_like(brake_resistor_powers, dtype=float),
            where=np.maximum(np.abs(train_voltages), 1.0) > 0.0,
        )
        brake_utilization = np.divide(
            brake_resistor_powers,
            brake_caps,
            out=np.zeros_like(brake_resistor_powers, dtype=float),
            where=brake_caps > 1e-9,
        )
        total_waste = float(np.sum(brake_resistor_powers))

        # Network-side balance: substations + source injections from storage/trains
        # supply loads, line losses and whatever the ground overvoltage protection
        # devices absorb.  Positive train/storage powers are loads, negative
        # powers are injections.  Rearranged as below for a small residual.
        balance_error = float(
            np.sum(flow.substation_network_powers)
            - (np.sum(train_grid_powers) + np.sum(storage_powers) + flow.line_loss)
            - float(np.sum(flow.ovpd_powers))
        )

        result = {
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
            "brake_resistor_power_caps": brake_caps,
            "brake_resistor_utilization": brake_utilization,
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
            "powerflow_residual_w": max(abs(balance_error), flow.power_residual_max_w),
            "powerflow_node_residual_max_w": flow.power_residual_max_w,
            "powerflow_voltage_bound_active": float(flow.voltage_bound_active),
            "powerflow_iteration_converged": float(flow.iteration_converged),
            "iterations": flow.iterations,
            "ovpd_powers": flow.ovpd_powers,
            "ovpd_total_power_w": float(np.sum(flow.ovpd_powers)),
            "ovpd_energy_step": float(np.sum(flow.ovpd_powers)) * float(dt) / 3.6e6,
        }
        result.update(getattr(self, "_v226_regen_source_audit", self._empty_regen_source_audit()))
        # Credit only train-origin energy left after traction, actual chopper
        # dissipation and network losses. Unlike a brake-reduction delta this
        # remains meaningful when the brake resistor is at its power cap.
        # ESS discharge and substation import never increase this budget.
        ground_loss = float(getattr(self.cfg, "POWERFLOW_GROUND_CONDUCTANCE", 1e-7)) * float(np.sum(flow.voltages ** 2))
        # The OVPD absorbs train-origin regenerative energy as well, so it
        # reduces what is left for the ESS to capture.
        train_budget = max(0.0, -float(np.sum(raw_train_powers)) - total_waste
                           - float(flow.line_loss) - ground_loss
                           - float(np.sum(flow.ovpd_powers)))
        executed_charge = float(np.sum(np.maximum(storage_powers, 0.0)))
        result["train_regen_charge_budget_w"] = train_budget
        result["verified_regen_capture_w"] = (
            min(executed_charge, train_budget) if flow.converged else 0.0)
        return result


class EnvPowerNetworkAdapter(PowerNetworkAdapter):
    """Grid adapter that couples the simulator to :class:`PowerNetwork`.

    It is a thin subclass of :class:`metro_core.simulation_engine.PowerNetworkAdapter`:
    the node/branch construction and history recording are inherited; only the
    network class and the controller hand-off are specialised here.  This keeps
    ``metro_core`` untouched while the environment gets the enhanced solver
    (finite brake resistor cap, KCL residual, voltage clamping, regenerative
    source audit).
    """

    def __init__(self, cfg, line_obj, storage_controller=None):
        super().__init__(cfg, line_obj, storage_controller=storage_controller)

    def solve_grid_power(self, active_trains, dt: float):
        active_trains = list(active_trains)
        current_time = self.time_history[-1] + dt if self.time_history else dt

        if self.storage_controller is not None and self.storage_units:
            self.storage_controller.update(float(current_time), self.storage_units, {
                "active_trains": active_trains,
                "last_power_flow": self.last_result,
                "substation_positions": self.substation_positions.copy(),
                "line_length": self.line.line_length,
                "dt": float(dt),
            })

        if len(active_trains) == 0 and len(self.storage_units) == 0:
            self.last_result = self._empty_result()
            self._record_empty_step(dt)
            return 0.0, 0.0, np.array([]), np.array([]), [], []

        positions = np.array([float(train.pos) for train in active_trains], dtype=float) if active_trains else np.zeros(0)
        coords = self._merge_coordinates(positions)
        node_map = {float(position): f"N_{index}" for index, position in enumerate(coords)}
        nodes = [Node(id=f"N_{index}", position=float(position)) for index, position in enumerate(coords)]
        substations = [
            Substation(node_id=node_map[float(position)], v_no_load=self.cfg.V_SUB_NO_LOAD,
                       internal_resistance=self.cfg.R_SUB_INTERNAL, position=float(position))
            for position in self.substation_positions
        ]
        trains = [
            TrainElectricalLoad(node_id=node_map[float(np.round(train.pos, 6))],
                                power_demand=float(train.power_electric), train_name=train.name,
                                position=float(train.pos))
            for train in active_trains
        ]
        for unit in self.storage_units:
            unit.node_id = node_map[float(np.round(unit.position, 6))]

        network = PowerNetwork(self.cfg, nodes, self._build_branches(coords), trains,
                               substations, storage_units=self.storage_units)

        # Causal pre-action reference: the voltage the network would have
        # without the ESS command at this step.  Used by the reward's support
        # and duty terms; it is never fed back into the action or the solver.
        raw_train_powers = np.array([float(t.power_demand) for t in trains], dtype=float)
        pre_flow = network._solve_power_flow(raw_train_powers, np.zeros(len(self.storage_units)))
        sub_pre = np.asarray([pre_flow.voltages[idx] for idx in network.substation_node_indices], dtype=float)

        result = network.solve_grid_power(dt=dt, current_time=current_time)
        result["pre_action_node_voltages"] = pre_flow.voltages
        result["pre_action_substation_voltages"] = sub_pre

        if self.storage_controller is not None and hasattr(self.storage_controller, "last_metrics"):
            self.storage_controller.last_metrics.update({
                key: float(result.get(key, 0.0))
                for key in (
                    "v226_regen_source_gate_active", "v226_requested_charge_w",
                    "v226_executed_charge_w", "v226_source_clipped_charge_w",
                    "v226_baseline_grid_w", "v226_final_grid_w",
                    "v226_grid_assisted_charge_w", "v226_baseline_brake_w",
                    "v226_brake_reduction_w", "v226_charge_scale",
                    "v226_baseline_excess_v", "v226_chopper_saturated",
                    "grid_charge_rel_tolerance",
                    "v232_uniform_executed_charge_w",
                    "v232_coordinate_recovered_charge_w",
                    "coordinate_gate_iterations",
                    "v237_balance_source_gate_active",
                    "v237_balance_charge_allowance_w",
                    "v237_balance_transfer_w",
                    "v237_balance_grid_loss_w",
                    "v237_balance_grid_loss_ratio",
                    "converged", "power_balance_error", "iterations",
                    "powerflow_residual_w", "powerflow_node_residual_max_w",
                    "powerflow_voltage_bound_active", "powerflow_iteration_converged",
                    "train_regen_charge_budget_w", "verified_regen_capture_w",
                )
            })
            self.storage_controller.last_metrics.update({
                f"v232_ess{index + 1}_source_clipped_w": float(
                    result.get(f"v232_ess{index + 1}_source_clipped_w", 0.0))
                for index in range(len(self.storage_units))
            })
            self.storage_controller.last_metrics.update({
                "v225_powerflow_converged": float(bool(result.get("converged", True))),
                "v225_power_balance_error_w": float(result.get("power_balance_error", np.nan)),
                "v225_powerflow_iterations": float(result.get("iterations", np.nan)),
            })

        sub_indices = [network.node_index_map[sub.node_id] for sub in substations]
        train_indices = [network.node_index_map[train.node_id] for train in trains]
        result["substation_voltages"] = np.asarray(
            [result["node_voltages"][idx] for idx in sub_indices], dtype=float)
        self.last_result = result
        self._record_step(dt, result, sub_indices)
        return (float(np.sum(result["substation_powers"])), float(result["wasted_power_instant"]),
                result["node_voltages"], coords, sub_indices, train_indices)

