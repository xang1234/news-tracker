"""Observability layer - logging, metrics, and tracing."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.observability.logging import setup_logging
    from src.observability.metrics import MetricsCollector
    from src.observability.tracing import get_tracer, setup_tracing

_EXPORTS: dict[str, tuple[str, str]] = {
    "setup_logging": ("src.observability.logging", "setup_logging"),
    "MetricsCollector": ("src.observability.metrics", "MetricsCollector"),
    "setup_tracing": ("src.observability.tracing", "setup_tracing"),
    "get_tracer": ("src.observability.tracing", "get_tracer"),
}

__all__ = ["setup_logging", "MetricsCollector", "setup_tracing", "get_tracer"]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    value = getattr(importlib.import_module(module_path), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
