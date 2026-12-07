# -*- coding: utf-8 -*-
"""Counterfactual multi-objective MAPPO."""
from algorithms.registry import register_algorithm

from .agent import CounterfactualMAPPOAgent
from .config import CFMAPPOConfig

register_algorithm("cf_mappo", CFMAPPOConfig)(CounterfactualMAPPOAgent)

__all__ = ["CFMAPPOConfig", "CounterfactualMAPPOAgent"]
