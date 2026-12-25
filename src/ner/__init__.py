"""
Named Entity Recognition (NER) for financial text.

This module provides domain-specific entity extraction for semiconductor
and financial news content, complementing the simpler TickerExtractor
with richer entity types and coreference resolution.

Components:
- NERConfig: Configuration for the NER service
- FinancialEntity: Dataclass representing an extracted entity
- NERService: Main service for entity extraction
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.ner.config import NERConfig
    from src.ner.schemas import EntityType, FinancialEntity
    from src.ner.service import NERService

_EXPORTS: dict[str, tuple[str, str]] = {
    "NERConfig": ("src.ner.config", "NERConfig"),
    "EntityType": ("src.ner.schemas", "EntityType"),
    "FinancialEntity": ("src.ner.schemas", "FinancialEntity"),
    "NERService": ("src.ner.service", "NERService"),
}

__all__ = [
    "NERConfig",
    "EntityType",
    "FinancialEntity",
    "NERService",
]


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
