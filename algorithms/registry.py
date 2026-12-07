# -*- coding: utf-8 -*-
"""Plugin registry.

Algorithms live in ``algorithms/<name>/`` and register themselves on import;
this module discovers them lazily by name so ``train.py`` never imports an
algorithm directly and algorithms never import each other.
"""
from __future__ import annotations

import importlib
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Type

import yaml

from .base import BaseAgent, EnvSpec

_REGISTRY: Dict[str, Tuple[Type[BaseAgent], Type]] = {}
_PACKAGE = __package__ or "algorithms"


def register_algorithm(name: str, config_cls: Type):
    """Register ``name`` -> (agent class, config dataclass)."""

    def decorator(cls: Type[BaseAgent]) -> Type[BaseAgent]:
        if not is_dataclass(config_cls):
            raise TypeError(f"{name}: config_cls must be a dataclass")
        _REGISTRY[name] = (cls, config_cls)
        return cls

    return decorator


def _ensure_loaded(name: str) -> None:
    if name in _REGISTRY:
        return
    if not name.isidentifier():
        raise KeyError(f"invalid algorithm name {name!r}")
    importlib.import_module(f"{_PACKAGE}.{name}")


def available_algorithms() -> list[str]:
    _PACKAGE_DIR = Path(__file__).resolve().parent
    names = []
    for entry in sorted(_PACKAGE_DIR.iterdir()):
        if entry.is_dir() and (entry / "__init__.py").is_file() and not entry.name.startswith("_"):
            names.append(entry.name)
    return names


def _build_config(config_cls: Type, values: dict[str, Any], source: str) -> Any:
    known = {f.name for f in fields(config_cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"{source}: unknown algorithm hyper-parameter(s) {unknown}; "
                         f"allowed: {sorted(known)}")
    cfg = config_cls()
    for key, value in values.items():
        setattr(cfg, key, value)
    return cfg


def load_algo_config(name: str, path: str | Path) -> Any:
    """Load one algorithm YAML with strict key validation."""
    _ensure_loaded(name)
    if name not in _REGISTRY:
        raise KeyError(f"algorithm {name!r} did not register itself; registered: {sorted(_REGISTRY)}")
    _, config_cls = _REGISTRY[name]
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: algorithm config must be a mapping")
    return _build_config(config_cls, raw, str(path))


def build_agent(name: str, spec: EnvSpec, algo_yaml_path: str | Path,
                device: str = "cpu") -> BaseAgent:
    """Instantiate a registered agent from its YAML hyper-parameters."""
    _ensure_loaded(name)
    if name not in _REGISTRY:
        raise KeyError(f"unknown algorithm {name!r}; registered: {sorted(_REGISTRY)}")
    agent_cls, _ = _REGISTRY[name]
    config = load_algo_config(name, algo_yaml_path)
    return agent_cls(config, spec=spec, device=device)


__all__ = ["available_algorithms", "build_agent", "load_algo_config",
           "register_algorithm", "EnvSpec"]
