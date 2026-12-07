# -*- coding: utf-8 -*-
"""In-memory fixed-threshold reference trace, with an optional disk cache.

The reference is the *same* simulator and the *same* power flow, run once with
the voltage-threshold baseline and the episode's initial SOC.  It is
deterministic for a given (scenario, initial SOC, window, threshold, code
version), so it is cached under ``.cache/ref_<sha256>.npz`` and reused across
runs.  Deleting ``.cache`` is always safe.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from metro_core.config import Config
from metro_core.metro_line import MetroLine
from metro_core.metro_simulator import MetroSimulator
from scenarios.scenario_loader import load_scenario_config

from .config import EnvConfig
from .controller import FixedThresholdController
from .power_network import EnvPowerNetworkAdapter

CACHE_VERSION = 2  # bump when the reference computation or physics changes
_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache"


@dataclass
class ReferenceTrace:
    """Fixed-threshold reference for one episode window."""

    substation_v: np.ndarray  # (T, n_sub)
    brake_w: np.ndarray       # (T,)
    grid_w: np.ndarray        # (T,)
    soc: np.ndarray           # (T, n_ess)
    metrics: dict[str, float] = field(default_factory=dict)

    def at(self, step_index: int) -> tuple[np.ndarray, float, float]:
        idx = int(np.clip(step_index, 0, len(self.brake_w) - 1))
        return self.substation_v[idx], float(self.grid_w[idx]), float(self.brake_w[idx])


_CACHE: dict[tuple, ReferenceTrace] = {}


def _key(cfg: EnvConfig, scenario: Path) -> tuple:
    return (
        str(scenario.resolve()),
        tuple(float(s) for s in cfg.simulator.initial_soc),
        float(cfg.simulator.total_time_s),
        float(cfg.simulator.decision_interval_s),
        cfg.threshold.charge_start_v,
        cfg.threshold.charge_full_v,
        cfg.threshold.discharge_start_v,
        cfg.threshold.discharge_full_v,
    )


def _disk_key(cfg: EnvConfig, scenario: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(scenario).read_bytes())
    digest.update(repr(_key(cfg, scenario)).encode("utf-8"))
    digest.update(repr((CACHE_VERSION, cfg.voltage_min_v, cfg.voltage_max_v)).encode("utf-8"))
    return digest.hexdigest()[:24]


def _apply_initial_soc(units: list[Any], soc_values: tuple[float, ...]) -> None:
    values = list(soc_values)
    while len(values) < len(units):
        values.append(values[-1])
    for unit, soc in zip(units, values):
        value = float(np.clip(float(soc), float(unit.soc_min), float(unit.soc_max)))
        unit.soc = value
        unit.energy_j = float(unit._energy_from_soc(value))
        unit.cap_voltage = float(unit._cap_voltage_from_energy(unit.energy_j))


def _load_cached(path: Path) -> ReferenceTrace | None:
    if not path.is_file():
        return None
    try:
        data = np.load(path, allow_pickle=False)
        metrics = json.loads(str(data["metrics"]))
        return ReferenceTrace(
            substation_v=np.asarray(data["substation_v"], dtype=float),
            brake_w=np.asarray(data["brake_w"], dtype=float),
            grid_w=np.asarray(data["grid_w"], dtype=float),
            soc=np.asarray(data["soc"], dtype=float),
            metrics={k: float(v) for k, v in metrics.items()},
        )
    except Exception:  # corrupt/old cache: rebuild silently
        return None


def build_reference(cfg: EnvConfig, scenario: str | Path | None = None) -> ReferenceTrace:
    """Return the fixed-threshold reference, from disk cache when available."""
    scenario_path = Path(scenario or cfg.scenario)
    key = _key(cfg, scenario_path)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    cache_path = _CACHE_DIR / f"ref_{_disk_key(cfg, scenario_path)}.npz"
    trace = _load_cached(cache_path)
    if trace is None:
        trace = _build_reference_uncached(cfg, scenario_path)
        try:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                substation_v=trace.substation_v,
                brake_w=trace.brake_w,
                grid_w=trace.grid_w,
                soc=trace.soc,
                metrics=np.asarray(json.dumps(trace.metrics)),
            )
        except OSError:
            pass  # read-only checkout: recompute next time
    _CACHE[key] = trace
    return trace


def _build_reference_uncached(cfg: EnvConfig, scenario_path: Path) -> ReferenceTrace:
    base: Config = load_scenario_config(scenario_path)
    base.TOTAL_TIME = float(cfg.simulator.total_time_s)
    base.ESS_ENABLED = True
    base.OVPD_ENABLED = bool(cfg.ovpd_enabled)
    base.OVPD_RATED_POWER_W = float(cfg.ovpd_rated_power_w)
    base.OVPD_TURN_ON_V = float(cfg.ovpd_turn_on_v)
    base.OVPD_CEILING_V = float(cfg.ovpd_ceiling_v)

    line = MetroLine(base)
    controller = FixedThresholdController(cfg.threshold)
    adapter = EnvPowerNetworkAdapter(base, line, storage_controller=controller)
    _apply_initial_soc(adapter.storage_units, cfg.simulator.initial_soc)
    sim = MetroSimulator(base, line, adapter)

    dt = float(base.DT)
    steps = int(round(float(base.TOTAL_TIME) / dt))
    n_sub = len(adapter.substation_positions)
    n_ess = len(adapter.storage_units)
    substation_v = np.zeros((steps, n_sub), dtype=float)
    brake_w = np.zeros(steps, dtype=float)
    grid_w = np.zeros(steps, dtype=float)
    soc = np.zeros((steps, n_ess), dtype=float)
    limit_ok_steps = 0

    for k in range(steps):
        sim.step(float((k + 1) * dt))
        result = adapter.last_result or {}
        substation_v[k] = np.asarray(result.get("substation_voltages", np.zeros(n_sub)), dtype=float)
        brake_w[k] = float(result.get("wasted_power_instant", 0.0))
        grid_w[k] = float(np.sum(result.get("substation_powers", 0.0)))
        soc[k] = np.asarray(result.get("storage_soc", np.zeros(n_ess)), dtype=float)
        node_v = np.asarray(result.get("node_voltages", np.zeros(0)), dtype=float)
        if node_v.size and np.min(node_v) >= cfg.voltage_min_v and np.max(node_v) <= cfg.voltage_max_v:
            limit_ok_steps += 1

    v_min = float(np.min(substation_v)) if steps else 0.0
    v_max = float(np.max(substation_v)) if steps else 0.0
    metrics = {
        "reference_brake_kwh": float(np.sum(brake_w) * dt / 3.6e6),
        "reference_grid_kwh": float(np.sum(grid_w) * dt / 3.6e6),
        "reference_min_voltage_v": v_min,
        "reference_max_voltage_v": v_max,
        "reference_final_soc_min": float(np.min(soc[-1])) if steps else 0.0,
        "reference_final_soc_max": float(np.max(soc[-1])) if steps else 0.0,
        "reference_limit_ok_percent": 100.0 * limit_ok_steps / max(steps, 1),
    }
    return ReferenceTrace(substation_v, brake_w, grid_w, soc, metrics)


__all__ = ["ReferenceTrace", "build_reference", "CACHE_VERSION"]
