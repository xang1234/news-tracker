"""Services that orchestrate ingestion and processing."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.services.ingestion_service import IngestionService
    from src.services.processing_service import ProcessingService

_EXPORTS: dict[str, tuple[str, str]] = {
    "IngestionService": ("src.services.ingestion_service", "IngestionService"),
    "ProcessingService": ("src.services.processing_service", "ProcessingService"),
}

__all__ = ["IngestionService", "ProcessingService"]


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
