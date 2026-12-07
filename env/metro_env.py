# -*- coding: utf-8 -*-
"""Independent metro ESS environment.

The environment owns the simulation loop, the controller hand-off, the
observation/state construction and the reward.  It contains no learning logic
and no legacy experiment switches: everything comes from :class:`EnvConfig`.

Observation (per agent, 43 dims)
--------------------------------
19 base voltage/power/time/gate features
+ 4 brake preview (horizon 2 s, radius 3000 m)
+ 4 current traction context
+ 4 current regenerative context
+ 2 local / capacity-weighted fleet SOC
+ 4 multi-horizon (1/3/5 s) regenerative forecast
+ 3 fleet SOC broadcast
+ 3 fleet local-voltage broadcast
= 43

State (137 dims) = flattened observations (3 x 43) + 8 system features.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from metro_core.config import Config
from metro_core.metro_line import MetroLine
from metro_core.metro_simulator import MetroSimulator
from scenarios.scenario_loader import load_scenario_config

from .config import EnvConfig
from .controller import build_controller
from .power_network import EnvPowerNetworkAdapter
from .reference import ReferenceTrace, build_reference
from .reward import RewardBreakdown, RewardFunction, StepMeasurement

_BASE_FEATURE_DIM = 19
_PREVIEW_DIM = 4
_TRACTION_DIM = 4
_REGEN_DIM = 4
_SOC_DIM = 2
_FORECAST_DIM = 4
_FLEET_SOC_DIM = 3
_FLEET_V_DIM = 3
OBS_DIM = (_BASE_FEATURE_DIM + _PREVIEW_DIM + _TRACTION_DIM + _REGEN_DIM
           + _SOC_DIM + _FORECAST_DIM + _FLEET_SOC_DIM + _FLEET_V_DIM)
STATE_EXTRA_DIM = 8


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


class MetroESSEnv:
    """Multi-agent metro wayside-storage control environment."""

    def __init__(self, cfg: EnvConfig, scenario: str | Path | None = None) -> None:
        self.cfg = cfg
        self.scenario_path = Path(scenario or cfg.scenario)
        self.base_cfg: Config = load_scenario_config(self.scenario_path)
        self.base_cfg.TOTAL_TIME = float(cfg.simulator.total_time_s)
        self.base_cfg.ESS_ENABLED = True
        self.base_cfg.OVPD_ENABLED = bool(cfg.ovpd_enabled)
        self.base_cfg.OVPD_RATED_POWER_W = float(cfg.ovpd_rated_power_w)
        self.base_cfg.OVPD_TURN_ON_V = float(cfg.ovpd_turn_on_v)
        self.base_cfg.OVPD_CEILING_V = float(cfg.ovpd_ceiling_v)
        self.rated_voltage_v = float(cfg.rated_voltage_v)
        self.dt = float(self.base_cfg.DT)
        self.total_time_s = float(self.base_cfg.TOTAL_TIME)
        self.decision_interval_s = float(cfg.simulator.decision_interval_s)

        self.line = MetroLine(self.base_cfg)
        self.controller = build_controller(cfg, rated_voltage_v=self.rated_voltage_v,
                                           power_limit_ratio=cfg.power_limit_ratio)
        self.adapter = EnvPowerNetworkAdapter(self.base_cfg, self.line,
                                              storage_controller=self.controller)
        self.sim = MetroSimulator(self.base_cfg, self.line, self.adapter)
        self.n_agents = len(self.adapter.storage_units)
        if self.n_agents == 0:
            raise RuntimeError("scenario has no ESS units; ESS_ENABLED/storage positions missing")
        if len(self.adapter.substation_positions) != self.n_agents:
            # The reward compares station voltages with per-ESS power, so the
            # scenario must keep one substation node per ESS.
            raise RuntimeError(
                "this environment requires #substations == #ESS units, "
                f"got {len(self.adapter.substation_positions)} and {self.n_agents}")

        self.reward_fn = RewardFunction(cfg.reward)
        self.reference: ReferenceTrace = build_reference(cfg, self.scenario_path)

        self._last_result: dict[str, Any] = {}
        self._last_action = np.full(self.n_agents, 0.5, dtype=float)
        self._preview = np.zeros((self.n_agents, 4), dtype=float)
        self._last_traction = np.zeros((self.n_agents, 4), dtype=float)
        self._last_regen = np.zeros((self.n_agents, 4), dtype=float)
        self._episode_mean_soc = float(np.mean(cfg.simulator.initial_soc))
        self.current_time = 0.0
        self.step_index = 0
        self.done = False
        # Observability: episode accumulation buffers (see episode_summary()).
        self.training = True
        self._ep_stats = self._empty_ep_stats()
        self._step_trace: list[dict[str, float]] = []

    def _empty_ep_stats(self) -> dict[str, Any]:
        return {
            "steps": 0, "limit_ok_steps": 0, "nonconverged": 0,
            "pf_residual_max_w": 0.0,
            "grid_kwh": 0.0, "line_kwh": 0.0, "brake_kwh": 0.0,
            "charge_kwh": 0.0, "discharge_kwh": 0.0,
            "capture_kwh": 0.0, "grid_assisted_kwh": 0.0,
            "requested_l1_kw_sum": 0.0, "executed_l1_kw_sum": 0.0,
            "act_sum": 0.0, "act_sq_sum": 0.0, "act_sat_lo": 0, "act_sat_hi": 0,
            "sub_stable_hits": np.zeros(self.n_agents, dtype=float),
            "v_min": float("inf"), "v_max": float("-inf"),
            "reward_terms": {},
        }

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def obs_dim(self) -> int:
        return OBS_DIM

    @property
    def state_dim(self) -> int:
        return self.n_agents * OBS_DIM + STATE_EXTRA_DIM

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self.line = MetroLine(self.base_cfg)
        self.controller = build_controller(self.cfg, rated_voltage_v=self.rated_voltage_v,
                                           power_limit_ratio=self.cfg.power_limit_ratio)
        self.adapter = EnvPowerNetworkAdapter(self.base_cfg, self.line,
                                              storage_controller=self.controller)
        self.sim = MetroSimulator(self.base_cfg, self.line, self.adapter)

        values = list(self.cfg.simulator.initial_soc)
        while len(values) < len(self.adapter.storage_units):
            values.append(values[-1])
        for unit, soc in zip(self.adapter.storage_units, values):
            value = float(np.clip(float(soc), float(unit.soc_min), float(unit.soc_max)))
            unit.soc = value
            unit.energy_j = float(unit._energy_from_soc(value))
            unit.cap_voltage = float(unit._cap_voltage_from_energy(unit.energy_j))

        reset = getattr(self.controller, "reset", None)
        if callable(reset):
            try:
                reset(self.n_agents)  # type: ignore[call-arg]
            except TypeError:
                reset()

        self.reward_fn.reset()
        self._last_result = {}
        self._last_action = np.full(self.n_agents, 0.5, dtype=float)
        self._preview = np.zeros((self.n_agents, 4), dtype=float)
        self._last_traction = np.zeros((self.n_agents, 4), dtype=float)
        self._last_regen = np.zeros((self.n_agents, 4), dtype=float)
        self._episode_mean_soc = float(np.mean([float(u.soc) for u in self.adapter.storage_units]))
        self.current_time = 0.0
        self.step_index = 0
        self.done = False
        self._ep_stats = self._empty_ep_stats()
        self._step_trace = []
        self._refresh_causal_context()
        return self.get_obs(), self.get_state()

    # ------------------------------------------------------------------
    # simulation step
    # ------------------------------------------------------------------
    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, RewardBreakdown, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("step() called after episode end; call reset()")
        act = np.clip(np.asarray(action, dtype=float).reshape(-1), 0.0, 1.0)
        if act.size != self.n_agents:
            raise ValueError(f"action must have {self.n_agents} entries, got {act.size}")
        self.controller.set_action(act)

        inner = max(1, int(round(self.decision_interval_s / self.dt)))
        energy_sum = 0.0
        soc_sum = 0.0
        scalar_sum = 0.0
        last_breakdown: RewardBreakdown | None = None
        steps_done = 0

        for _ in range(inner):
            if self.done:
                break
            soc_before = self._soc()
            self.current_time += self.dt
            self.sim.step(self.current_time)
            result = self.adapter.last_result or {}
            self._last_result = result
            breakdown = self._measure_and_reward(result, soc_before, act)
            self._accumulate_step(result, act, breakdown)
            energy_sum += breakdown.energy_raw
            soc_sum += breakdown.soc_raw
            scalar_sum += breakdown.scalar_reward
            last_breakdown = breakdown
            steps_done += 1
            self.step_index += 1
            if self.current_time >= self.total_time_s - 1e-9:
                self.done = True

        if last_breakdown is None:  # pragma: no cover - defensive
            raise RuntimeError("episode produced no physical step")
        self._last_action = act
        self._refresh_causal_context()

        info = dict(last_breakdown.diagnostics)
        info.update({
            "energy_raw": energy_sum,
            "soc_raw": soc_sum,
            "scalar_reward": scalar_sum,
            "time_s": float(self.current_time),
            "episode_step": int(self.step_index),
        })
        breakdown = RewardBreakdown(energy_sum, soc_sum, scalar_sum, info)
        return self.get_obs(), self.get_state(), breakdown, bool(self.done), info

    # ------------------------------------------------------------------
    # observability
    # ------------------------------------------------------------------
    def _accumulate_step(self, result: dict[str, Any], act: np.ndarray,
                         breakdown: RewardBreakdown) -> None:
        stats = self._ep_stats
        dt_h = self.dt / 3.6e6
        power = np.asarray(result.get("storage_powers", np.zeros(self.n_agents)), dtype=float)
        grid_w = float(np.sum(result.get("substation_powers", 0.0)))
        line_w = float(result.get("line_loss", 0.0))
        brake_w = float(result.get("wasted_power_instant", 0.0))

        stats["steps"] += 1
        # ``grid_w`` is the substation source power, which already contains the
        # line loss, so adding ``line_w`` counted it twice.  ``brake_w`` is kept:
        # it is onboard dissipation of energy the grid supplied earlier, i.e. a
        # primary-energy view, not a double count.
        stats["grid_kwh"] += (grid_w + brake_w) * dt_h
        stats["ovpd_kwh"] = stats.get("ovpd_kwh", 0.0) + float(
            result.get("ovpd_energy_step", 0.0))
        stats["line_kwh"] += line_w * dt_h
        stats["brake_kwh"] += brake_w * dt_h
        stats["charge_kwh"] += float(np.sum(np.maximum(power, 0.0))) * dt_h
        stats["discharge_kwh"] += float(np.sum(np.maximum(-power, 0.0))) * dt_h
        stats["capture_kwh"] += float(result.get("verified_regen_capture_w", 0.0)) * dt_h
        stats["grid_assisted_kwh"] += float(result.get("v226_grid_assisted_charge_w", 0.0)) * dt_h
        if not bool(result.get("converged", True)):
            stats["nonconverged"] += 1
        stats["pf_residual_max_w"] = max(
            stats["pf_residual_max_w"], float(result.get("powerflow_residual_w", 0.0)))

        node_v = np.asarray(result.get("node_voltages", [self.rated_voltage_v]), dtype=float)
        sub_v = np.asarray(result.get("substation_voltages", np.zeros(self.n_agents)), dtype=float)
        v_lo, v_hi = float(np.min(node_v)), float(np.max(node_v))
        stats["v_min"] = min(stats["v_min"], v_lo)
        stats["v_max"] = max(stats["v_max"], v_hi)
        if v_lo >= self.cfg.voltage_min_v and v_hi <= self.cfg.voltage_max_v:
            stats["limit_ok_steps"] += 1
        low_band, high_band, _ = self._stable_band()
        stats["sub_stable_hits"] += ((sub_v >= low_band) & (sub_v <= high_band)).astype(float)

        rated = np.asarray([float(u.rated_power) for u in self.adapter.storage_units], dtype=float)
        req_raw = np.clip(2.0 * act - 1.0, -1.0, 1.0) * rated
        stats["requested_l1_kw_sum"] += float(np.sum(np.abs(req_raw))) / 1000.0
        stats["executed_l1_kw_sum"] += float(np.sum(np.abs(power))) / 1000.0
        stats["act_sum"] += float(np.mean(act))
        stats["act_sq_sum"] += float(np.mean(act ** 2))
        stats["act_sat_lo"] += int(np.sum(act < 0.05))
        stats["act_sat_hi"] += int(np.sum(act > 0.95))

        for key in ("band_cost", "physical_cost", "brake_cost", "capture_cost",
                    "support_cost", "duty_cost", "envelope_cost", "soc_variance_cost",
                    "terminal_gap_cost", "center_deficit_cost", "discharge_allocation",
                    "charge_allocation", "soc_progress", "center_spread_progress",
                    "reserve_charge", "reserve_process"):
            name = f"sum_{key}"
            stats["reward_terms"][name] = (stats["reward_terms"].get(name, 0.0)
                                           + float(breakdown.diagnostics.get(key, 0.0)))

        ref_v, _, ref_brake_w = self.reference.at(self.step_index)
        soc_now = self._soc()
        row: dict[str, float] = {
            "time_s": float(self.current_time),
            "brake_kw": float(brake_w / 1000.0),
            "ref_brake_kw": float(ref_brake_w / 1000.0),
            "grid_kw": float(grid_w / 1000.0),
            "energy_raw": float(breakdown.energy_raw),
            "soc_raw": float(breakdown.soc_raw),
            "pf_converged": int(bool(result.get("converged", True))),
        }
        for i in range(self.n_agents):
            row[f"sub{i + 1}_v"] = float(sub_v[i])
            row[f"ref_sub{i + 1}_v"] = float(ref_v[i])
            row[f"ess{i + 1}_soc"] = float(soc_now[i])
            row[f"act{i + 1}"] = float(act[i])
            row[f"p_ess{i + 1}_kw"] = float(power[i] / 1000.0)
        self._step_trace.append(row)

    def episode_summary(self) -> dict[str, float]:
        s = self._ep_stats
        n = max(1, int(s["steps"]))
        soc = self._soc()
        sub_rates = 100.0 * s["sub_stable_hits"] / n
        act_mean = s["act_sum"] / n
        act_var = max(0.0, s["act_sq_sum"] / n - act_mean ** 2)
        summary = {
            **{f"soc_{i + 1}": float(soc[i]) for i in range(self.n_agents)},
            "mean_soc": float(np.mean(soc)),
            "final_soc_gap": float(np.ptp(soc)),
            "grid_kwh": float(s["grid_kwh"]),
            "line_loss_kwh": float(s["line_kwh"]),
            "brake_kwh": float(s["brake_kwh"]),
            "ess_charge_kwh": float(s["charge_kwh"]),
            "ess_discharge_kwh": float(s["discharge_kwh"]),
            "capture_kwh": float(s["capture_kwh"]),
            "grid_assisted_kwh": float(s["grid_assisted_kwh"]),
            "min_voltage_v": float(s["v_min"]),
            "max_voltage_v": float(s["v_max"]),
            "limit_ok_percent": float(100.0 * s["limit_ok_steps"] / n),
            "avg_sub_stable_percent": float(np.mean(sub_rates)),
            "worst_sub_stable_percent": float(np.min(sub_rates)),
            "pf_nonconverged_steps": float(s["nonconverged"]),
            "pf_residual_max_w": float(s["pf_residual_max_w"]),
            "action_mean": float(act_mean),
            "action_std": float(np.sqrt(act_var)),
            "action_sat_lo_frac": float(s["act_sat_lo"] / (n * self.n_agents)),
            "action_sat_hi_frac": float(s["act_sat_hi"] / (n * self.n_agents)),
            "requested_l1_kw_mean": float(s["requested_l1_kw_sum"] / n),
            "executed_l1_kw_mean": float(s["executed_l1_kw_sum"] / n),
            "reserve_lambda": float(self.reward_fn.state.reserve_lambda),
        }
        summary.update({key: float(value) for key, value in s["reward_terms"].items()})
        return summary

    def step_trace(self) -> list[dict[str, float]]:
        return list(self._step_trace)

    # ------------------------------------------------------------------
    def _measure_and_reward(self, result: dict[str, Any], soc_before: np.ndarray,
                            action: np.ndarray) -> RewardBreakdown:
        v = np.asarray(result.get("substation_voltages", np.zeros(self.n_agents)), dtype=float)
        v_pre = np.asarray(result.get("pre_action_substation_voltages", v), dtype=float)
        ref_v, _, ref_brake = self.reference.at(self.step_index)
        self._episode_mean_soc = float(getattr(self, "_episode_mean_soc", np.mean(soc_before)))
        power = np.asarray(result.get("storage_powers", np.zeros(self.n_agents)), dtype=float)
        rating = float(sum(float(u.rated_power) for u in self.adapter.storage_units))
        raw_train = np.asarray(result.get("train_raw_powers", np.zeros(0)), dtype=float)
        measurement = StepMeasurement(
            voltages_v=v,
            pre_action_voltages_v=v_pre,
            reference_voltages_v=np.asarray(ref_v, dtype=float),
            soc_before=soc_before,
            soc_after=self._soc(),
            executed_power_w=power,
            brake_power_w=float(result.get("wasted_power_instant", 0.0)),
            reference_brake_power_w=ref_brake,
            capture_power_w=float(result.get("verified_regen_capture_w", 0.0)),
            traction_power_w=float(np.sum(np.maximum(raw_train, 0.0))) if raw_train.size else 0.0,
            total_rating_w=rating,
            dt=self.dt,
            valid=bool(result.get("converged", True)),
            residual_w=float(result.get("powerflow_residual_w", 0.0)),
            terminal=bool(self.current_time >= self.total_time_s - 1e-9),
            initial_mean_soc=self._episode_mean_soc,
        )
        breakdown = self.reward_fn(measurement, update_lambda=self.training)
        breakdown.diagnostics["action_mean"] = float(np.mean(action))
        breakdown.diagnostics["executed_power_mean_w"] = float(np.mean(power))
        return breakdown

    # ------------------------------------------------------------------
    # measurements
    # ------------------------------------------------------------------
    def _soc(self) -> np.ndarray:
        return np.asarray([float(u.soc) for u in self.adapter.storage_units], dtype=float)

    def _storage_voltage(self) -> np.ndarray:
        values = np.asarray(self._last_result.get("storage_voltages", []), dtype=float)
        if values.size != self.n_agents:
            values = np.asarray([float(getattr(u, "terminal_voltage", np.nan))
                                 for u in self.adapter.storage_units], dtype=float)
        values = np.where(np.isfinite(values), values, self.rated_voltage_v)
        return values

    def _storage_power(self) -> np.ndarray:
        values = np.asarray(self._last_result.get("storage_powers", []), dtype=float)
        if values.size != self.n_agents:
            values = np.zeros(self.n_agents, dtype=float)
        return values

    def _node_voltages(self) -> np.ndarray:
        values = np.asarray(self._last_result.get("node_voltages", []), dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            values = np.asarray([self.rated_voltage_v], dtype=float)
        return values

    def _stable_band(self) -> tuple[float, float, float]:
        band = self.rated_voltage_v * float(self.cfg.stable_band_percent) / 100.0
        return self.rated_voltage_v - band, self.rated_voltage_v + band, band

    def _window_progress(self) -> float:
        return float(np.clip(self.current_time / max(self.total_time_s, 1e-9), 0.0, 1.0))

    # ------------------------------------------------------------------
    # gate signals
    # ------------------------------------------------------------------
    def _voltage_task_signals(self, storage_power_w: np.ndarray) -> dict[str, float]:
        low, high, band = self._stable_band()
        node_v = self._node_voltages()
        v_min = float(np.min(node_v))
        v_max = float(np.max(node_v))
        result = self._last_result
        rated_total = max(float(sum(float(u.rated_power) for u in self.adapter.storage_units))
                          * max(self.cfg.power_limit_ratio, 1e-9), 1.0)

        raw_train = np.asarray(result.get("train_raw_powers", []), dtype=float)
        traction_w = float(np.sum(np.maximum(raw_train, 0.0))) if raw_train.size else 0.0
        regen_w = float(np.sum(np.maximum(-raw_train, 0.0))) if raw_train.size else 0.0
        brake_w = float(max(0.0, result.get("wasted_power_instant", 0.0)))

        gate_band = max(float(band), 1.0)
        low_gate = _clip01((low - v_min) / gate_band)
        high_voltage_gate = _clip01((v_max - high) / gate_band)
        regen_gate = _clip01((regen_w - 100_000.0) / 2_000_000.0)
        brake_gate = _clip01(brake_w / 1_000_000.0)
        raw_high_gate = _clip01(max(high_voltage_gate, regen_gate, brake_gate))
        emergency = _clip01((low_gate - 0.5) / 0.5)
        high_gate = _clip01(raw_high_gate * (1.0 - emergency))
        normal_gate = _clip01(1.0 - max(low_gate, high_gate))
        voltage_task_gate = _clip01(max(low_gate, high_gate))

        external = traction_w + regen_w
        idle_flag = 1.0 if (external < 50_000.0 and brake_w < 50_000.0
                            and voltage_task_gate < 1e-6) else 0.0
        return {
            "v_min": v_min,
            "v_max": v_max,
            "low_gate": low_gate,
            "high_gate": high_gate,
            "absorb_gate": high_gate,
            "normal_gate": normal_gate,
            "voltage_task_gate": voltage_task_gate,
            "task_need": voltage_task_gate,
            "idle_flag": idle_flag,
            "traction_power_w": traction_w,
            "regen_power_w": regen_w,
            "rated_total_w": rated_total,
        }

    # ------------------------------------------------------------------
    # causal observation helpers
    # ------------------------------------------------------------------
    def _fleet(self) -> list[Any]:
        return list(getattr(self.sim, "up_trains", [])) + list(getattr(self.sim, "down_trains", []))

    def _brake_preview(self) -> np.ndarray:
        n = self.n_agents
        urgency = np.zeros(n, dtype=float)
        proxy = np.zeros(n, dtype=float)
        global_urgency = 0.0
        global_proxy = 0.0
        horizon = max(float(self.cfg.brake_preview_horizon_s), 1e-6)
        radius = max(float(self.cfg.preview_radius_m), 1.0)
        decel = max(abs(float(getattr(self.base_cfg, "MAX_SERV_DEC", 1.0))), 1e-6)
        mass = max(float(getattr(self.base_cfg, "TRAIN_MASS", 1.0)), 1.0)
        rated = max(float(sum(max(float(u.rated_power), 1.0) for u in self.adapter.storage_units)), 1.0)
        targets = np.asarray(getattr(self.line, "station_positions", []), dtype=float)

        for train in self._fleet():
            if str(getattr(train, "status", "")).rsplit(".", 1)[-1].casefold() != "running":
                continue
            index = int(getattr(train, "next_station_idx", -1))
            speed = abs(float(getattr(train, "vel", 0.0)))
            if speed <= 0.05 or index < 0 or index >= len(targets):
                continue
            position = float(getattr(train, "pos", 0.0))
            distance = abs(float(targets[index]) - position)
            braking_distance = speed * speed / (2.0 * decel)
            time_to_brake = max(0.0, (distance - braking_distance) / speed)
            u = _clip01((horizon - time_to_brake) / horizon)
            if u <= 0.0:
                continue
            p = float(u * mass * speed * decel)
            global_urgency = max(global_urgency, u)
            global_proxy += p
            for i, unit in enumerate(self.adapter.storage_units):
                proximity = _clip01(1.0 - abs(position - float(unit.position)) / radius)
                urgency[i] = max(urgency[i], u * proximity)
                proxy[i] += p * proximity
        return np.column_stack((
            np.full(n, global_urgency),
            np.full(n, float(np.tanh(global_proxy / rated))),
            urgency,
            np.tanh(proxy / rated),
        )).astype(np.float32)

    def _compute_traction_context(self) -> np.ndarray:
        n = self.n_agents
        radius = max(float(self.cfg.preview_radius_m), 1.0)
        rated = max(float(sum(max(float(u.rated_power), 1.0) for u in self.adapter.storage_units)), 1.0)
        fleet = self._fleet()
        global_demand = 0.0
        global_active = 0.0
        local_demand = np.zeros(n, dtype=float)
        local_active = np.zeros(n, dtype=float)
        for train in fleet:
            if str(getattr(train, "status", "")).rsplit(".", 1)[-1].casefold() != "running":
                continue
            demand = max(float(getattr(train, "power_electric", 0.0)), 0.0)
            if demand <= 1e-9:
                continue
            global_demand += demand
            global_active += 1.0
            position = float(getattr(train, "pos", 0.0))
            for i, unit in enumerate(self.adapter.storage_units):
                proximity = _clip01(1.0 - abs(position - float(unit.position)) / radius)
                local_demand[i] += demand * proximity
                local_active[i] += proximity
        active_scale = max(float(len(fleet)), 1.0)
        return np.column_stack((
            np.full(n, float(np.tanh(global_demand / rated))),
            np.full(n, _clip01(global_active / active_scale)),
            np.tanh(local_demand / rated),
            np.clip(local_active / active_scale, 0.0, 1.0),
        )).astype(np.float32)

    def _compute_regen_context(self) -> np.ndarray:
        n = self.n_agents
        radius = max(float(self.cfg.preview_radius_m), 1.0)
        rated = max(float(sum(max(float(u.rated_power), 1.0) for u in self.adapter.storage_units)), 1.0)
        fleet = self._fleet()
        global_regen = 0.0
        global_active = 0.0
        local_regen = np.zeros(n, dtype=float)
        local_active = np.zeros(n, dtype=float)
        for train in fleet:
            if str(getattr(train, "status", "")).rsplit(".", 1)[-1].casefold() != "running":
                continue
            regen = max(-float(getattr(train, "power_electric", 0.0)), 0.0)
            if regen <= 1e-9:
                continue
            global_regen += regen
            global_active += 1.0
            position = float(getattr(train, "pos", 0.0))
            for i, unit in enumerate(self.adapter.storage_units):
                proximity = _clip01(1.0 - abs(position - float(unit.position)) / radius)
                local_regen[i] += regen * proximity
                local_active[i] += proximity
        active_scale = max(float(len(fleet)), 1.0)
        return np.column_stack((
            np.full(n, float(np.tanh(global_regen / rated))),
            np.full(n, _clip01(global_active / active_scale)),
            np.tanh(local_regen / rated),
            np.clip(local_active / active_scale, 0.0, 1.0),
        )).astype(np.float32)

    def _regen_forecast(self) -> np.ndarray:
        n = self.n_agents
        horizons = tuple(float(h) for h in self.cfg.regen_forecast_horizons_s)
        rated = max(float(sum(max(float(u.rated_power), 1.0) for u in self.adapter.storage_units)), 1.0)
        decel = max(abs(float(getattr(self.base_cfg, "MAX_SERV_DEC", 1.0))), 1e-6)
        mass = max(float(getattr(self.base_cfg, "TRAIN_MASS", 1.0)), 1.0)
        radius = max(float(self.cfg.preview_radius_m), 1.0)
        targets = np.asarray(getattr(self.line, "station_positions", []), dtype=float)
        future = np.zeros(len(horizons), dtype=float)
        nearest = 1.0
        for train in self._fleet():
            if str(getattr(train, "status", "")).rsplit(".", 1)[-1].casefold() != "running":
                continue
            index = int(getattr(train, "next_station_idx", -1))
            speed = abs(float(getattr(train, "vel", 0.0)))
            if speed <= 0.05 or index < 0 or index >= len(targets):
                continue
            position = float(getattr(train, "pos", 0.0))
            distance = abs(float(targets[index]) - position)
            braking_distance = speed * speed / (2.0 * decel)
            time_to_brake = max(0.0, (distance - braking_distance) / speed)
            power = mass * speed * decel
            for k, horizon in enumerate(horizons):
                if time_to_brake <= horizon:
                    future[k] += power
            if time_to_brake <= horizons[-1]:
                nearest = min(nearest, float(np.clip(distance / radius, 0.0, 1.0)))
        features = [float(np.tanh(future[k] / rated)) for k in range(len(horizons))] + [nearest]
        return np.tile(np.asarray(features, dtype=np.float32), (n, 1))

    def _refresh_causal_context(self) -> None:
        self._preview = self._brake_preview()
        self._last_traction = self._compute_traction_context()
        self._last_regen = self._compute_regen_context()

    # ------------------------------------------------------------------
    # observation
    # ------------------------------------------------------------------
    def get_obs(self) -> np.ndarray:
        soc = self._soc()
        local_v = self._storage_voltage()
        local_p = self._storage_power()
        node_v = self._node_voltages()
        v_min = float(np.min(node_v))
        v_max = float(np.max(node_v))
        low, high, band = self._stable_band()
        task = self._voltage_task_signals(local_p)
        result = self._last_result

        sub_mw = float(np.sum(result.get("substation_powers", 0.0))) / 1e6
        brake_mw = float(result.get("wasted_power_instant", 0.0)) / 1e6
        line_mw = float(result.get("line_loss", 0.0)) / 1e6
        time_norm = self._window_progress()

        rated_each = np.asarray([max(float(u.rated_power) * max(self.cfg.power_limit_ratio, 1e-9), 1.0)
                                 for u in self.adapter.storage_units], dtype=float)
        power_norm = -local_p / rated_each
        abs_sum = float(np.sum(np.abs(power_norm)))
        share = (np.abs(power_norm) / abs_sum) if abs_sum > 1e-9 else np.full(self.n_agents, 1.0 / self.n_agents)
        prior = 1.0 / self.n_agents

        rows = np.zeros((self.n_agents, _BASE_FEATURE_DIM), dtype=np.float32)
        for i in range(self.n_agents):
            rows[i] = [
                float((local_v[i] - self.rated_voltage_v) / 400.0),
                float((v_min - self.rated_voltage_v) / 400.0),
                float((v_max - self.rated_voltage_v) / 400.0),
                float(self._last_action[i]),
                float(power_norm[i]),
                float(share[i] - prior),
                sub_mw,
                brake_mw,
                line_mw,
                time_norm,
                float(i / (self.n_agents - 1)) if self.n_agents > 1 else 0.0,
                float((local_v[i] - v_min) / 400.0),
                float(task["task_need"]),
                float(task["idle_flag"]),
                float(task["low_gate"]),
                float(task["absorb_gate"]),
                float(task["normal_gate"]),
                float(task["voltage_task_gate"]),
                0.5,
            ]

        capacities = np.asarray([float(u.energy_max_j) for u in self.adapter.storage_units], dtype=float)
        mean_soc = float(np.average(soc, weights=capacities)) if float(np.sum(capacities)) > 0 else float(np.mean(soc))
        energy_obs = np.column_stack((soc, np.full(self.n_agents, mean_soc))).astype(np.float32)
        obs = np.concatenate((rows, self._preview, self._last_traction,
                              self._last_regen, energy_obs), axis=1)
        obs = np.concatenate((obs, self._regen_forecast()), axis=1)
        fleet_soc = np.tile(soc.astype(np.float32), (self.n_agents, 1))
        fleet_voltage = np.tile(rows[:, 0].astype(np.float32), (self.n_agents, 1))
        obs = np.concatenate((obs, fleet_soc, fleet_voltage), axis=1)
        if obs.shape != (self.n_agents, OBS_DIM):
            raise RuntimeError(f"observation shape {obs.shape} != ({self.n_agents}, {OBS_DIM})")
        return obs.astype(np.float32)

    def get_state(self) -> np.ndarray:
        obs = self.get_obs().reshape(-1)
        node_v = self._node_voltages()
        stored = self._storage_power()
        traction = self._last_traction
        regen = self._last_regen
        extra = np.asarray([
            float((np.min(node_v) - self.rated_voltage_v) / 400.0),
            float((np.max(node_v) - self.rated_voltage_v) / 400.0),
            self._window_progress(),
            float(np.sum(stored) / 1e6),
            float(traction[0, 0]) if traction.size else 0.0,
            float(traction[0, 1]) if traction.size else 0.0,
            float(regen[0, 0]) if regen.size else 0.0,
            float(regen[0, 1]) if regen.size else 0.0,
        ], dtype=np.float32)
        state = np.concatenate((obs.astype(np.float32), extra), axis=0)
        if state.size != self.state_dim:
            raise RuntimeError(f"state shape {state.size} != {self.state_dim}")
        return state


__all__ = ["MetroESSEnv", "OBS_DIM", "STATE_EXTRA_DIM"]

