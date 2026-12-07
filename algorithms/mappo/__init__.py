# -*- coding: utf-8 -*-
"""Standard single-objective CTDE MAPPO."""
from algorithms.registry import register_algorithm

from .agent import MAPPOAgent
from .config import MAPPOConfig

register_algorithm("mappo", MAPPOConfig)(MAPPOAgent)

__all__ = ["MAPPOAgent", "MAPPOConfig"]
