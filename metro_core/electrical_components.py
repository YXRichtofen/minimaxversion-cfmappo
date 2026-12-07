# -*- coding: utf-8 -*-
"""Small data containers used by the DC traction power-flow solver."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    id: str
    position: float = 0.0


@dataclass(frozen=True)
class Branch:
    from_node: str
    to_node: str
    resistance: float


@dataclass(frozen=True)
class Substation:
    node_id: str
    v_no_load: float
    internal_resistance: float
    position: float = 0.0


@dataclass(frozen=True)
class TrainElectricalLoad:
    node_id: str
    power_demand: float
    train_name: str = ""
    position: float = 0.0
