"""
FastAPI embedding service.

Provides REST API for embedding generation with:
- POST /embed - Batch embedding with model selection
- GET /health - Service health check
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.api.app import create_app

_EXPORTS: dict[str, tuple[str, str]] = {
    "create_app": ("src.api.app", "create_app"),
}

__all__ = ["create_app"]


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
