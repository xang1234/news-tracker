"""
Vector store abstraction layer for semantic search.

This module provides a clean abstraction over the existing pgvector infrastructure,
enabling future flexibility for alternative vector databases while leveraging
the existing HNSW indexes and similarity_search methods.

Main components:
- VectorStore: Abstract base class defining the vector store interface
- PgVectorStore: pgvector implementation using DocumentRepository
- VectorStoreManager: High-level orchestration (embed + store + search)
- VectorSearchResult: Search result data class with score and metadata
- VectorSearchFilter: Filter criteria for searches
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.vectorstore.base import (
        VectorSearchFilter,
        VectorSearchResult,
        VectorStore,
    )
    from src.vectorstore.config import VectorStoreConfig
    from src.vectorstore.manager import VectorStoreManager
    from src.vectorstore.pgvector_store import PgVectorStore

_EXPORTS: dict[str, tuple[str, str]] = {
    "VectorStore": ("src.vectorstore.base", "VectorStore"),
    "VectorSearchResult": ("src.vectorstore.base", "VectorSearchResult"),
    "VectorSearchFilter": ("src.vectorstore.base", "VectorSearchFilter"),
    "VectorStoreConfig": ("src.vectorstore.config", "VectorStoreConfig"),
    "PgVectorStore": ("src.vectorstore.pgvector_store", "PgVectorStore"),
    "VectorStoreManager": ("src.vectorstore.manager", "VectorStoreManager"),
}

__all__ = [
    "VectorStore",
    "VectorSearchResult",
    "VectorSearchFilter",
    "VectorStoreConfig",
    "PgVectorStore",
    "VectorStoreManager",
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
