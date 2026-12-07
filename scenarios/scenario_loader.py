# -*- coding: utf-8 -*-
"""YAML 场景文件加载器。只负责把参数写入 Config，不包含算法。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from metro_core.config import Config
from metro_core.simulation_engine import refresh_departures


_KEY_MAP = {
    # simulation
    "total_time": "TOTAL_TIME",
    "dt": "DT",
    "power_mode": "POWER_MODE",
    # line
    "station_distances": "STATION_DISTANCES",
    "headway_schedule": "HEADWAY_SCHEDULE",
    # substations
    "substation_positions": "SUBSTATION_POSITIONS",
    "positions": None,  # 根据上级分组决定
    # timetable/trains
    "departure_mode": "DEPARTURE_MODE",
    "up_train_count": "UP_TRAIN_COUNT",
    "down_train_count": "DOWN_TRAIN_COUNT",
    "up_first_start": "UP_FIRST_START",
    "down_first_start": "DOWN_FIRST_START",
    "up_headway": "UP_HEADWAY",
    "down_headway": "DOWN_HEADWAY",
    "up_departure_list": "UP_DEPARTURE_LIST",
    "down_departure_list": "DOWN_DEPARTURE_LIST",
    # train dynamics
    "train_mass": "TRAIN_MASS",
    "max_speed": "MAX_SPEED",
    "dwell_time": "DWELL_TIME",
    "max_trac_acc": "MAX_TRAC_ACC",
    "max_serv_dec": "MAX_SERV_DEC",
    "min_safety_margin": "MIN_SAFETY_MARGIN",
    "davis_a": "DAVIS_A",
    "davis_b": "DAVIS_B",
    "davis_c": "DAVIS_C",
    "eta_traction": "ETA_TRACTION",
    "eta_regen": "ETA_REGEN",
    "auxiliary_power": "AUXILIARY_POWER",
    # power
    "v_sub_no_load": "V_SUB_NO_LOAD",
    "r_sub_internal": "R_SUB_INTERNAL",
    "r_line_unit": "R_LINE_UNIT",
    "v_max_limit": "V_MAX_LIMIT",
    "brake_resistor_ohm": "BRAKE_RESISTOR_OHM",
    # storage
    "enabled": "ESS_ENABLED",
    "ess_positions": "ESS_POSITIONS",
    "rated_power": "ESS_RATED_POWER",
    "capacitance": "ESS_CAPACITANCE",
    "max_cap_voltage": "ESS_MAX_CAP_VOLTAGE",
    "soc_min": "ESS_SOC_MIN",
    "soc_max": "ESS_SOC_MAX",
    "soc_init": "ESS_SOC_INIT",
    "charge_efficiency": "ESS_CHARGE_EFFICIENCY",
    "discharge_efficiency": "ESS_DISCHARGE_EFFICIENCY",
    "charge_start_voltage": "ESS_CHARGE_START_VOLTAGE",
    "charge_full_voltage": "ESS_CHARGE_FULL_VOLTAGE",
    "discharge_start_voltage": "ESS_DISCHARGE_START_VOLTAGE",
    "discharge_full_voltage": "ESS_DISCHARGE_FULL_VOLTAGE",
    "power_damping": "ESS_POWER_DAMPING",
}

_GROUP_POSITION_KEYS = {
    "substations": "SUBSTATION_POSITIONS",
    "storage": "ESS_POSITIONS",
}


def load_scenario_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path is not None:
        scenario_path = Path(path)
        data = yaml.safe_load(scenario_path.read_text(encoding="utf-8")) or {}
        _apply_dict(cfg, data)
    refresh_departures(cfg)
    cfg._validate()
    return cfg


def apply_overrides(cfg: Config, **kwargs: Any) -> Config:
    for key, value in kwargs.items():
        if value is None:
            continue
        attr = _normalize_key(key)
        if not hasattr(cfg, attr):
            raise AttributeError(f"Config 中不存在参数: {key!r} -> {attr!r}")
        setattr(cfg, attr, value)
    refresh_departures(cfg)
    cfg._validate()
    return cfg


def _apply_dict(cfg: Config, data: dict[str, Any], parent: str | None = None) -> None:
    for key, value in data.items():
        k = str(key).strip()
        lower = k.lower()
        if isinstance(value, dict):
            _apply_dict(cfg, value, parent=lower)
            continue
        if lower == "case_name":
            setattr(cfg, "SCENARIO_NAME", str(value))
            continue
        if lower == "positions" and parent in _GROUP_POSITION_KEYS:
            attr = _GROUP_POSITION_KEYS[parent]
        else:
            attr = _normalize_key(lower)
        if not hasattr(cfg, attr):
            # 允许 YAML 写一些说明字段，不强行失败。
            continue
        setattr(cfg, attr, value)


def _normalize_key(key: str) -> str:
    key = str(key).strip()
    if key.isupper():
        return key
    mapped = _KEY_MAP.get(key.lower())
    if mapped is not None:
        return mapped
    return key.upper()
