"""
Embedding generation module for financial documents.

This module provides:
- EmbeddingService: Core service for generating FinBERT and MiniLM embeddings
- EmbeddingQueue: Redis stream wrapper for embedding job queue
- EmbeddingJob: Data class representing an embedding job
- EmbeddingWorker: Worker that consumes queue and updates documents
- EmbeddingConfig: Configuration settings for the embedding service
- ModelType: Enum for selecting embedding model (FINBERT, MINILM)
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.embedding.config import EmbeddingConfig, ModelType
    from src.embedding.queue import EmbeddingJob, EmbeddingQueue
    from src.embedding.service import EmbeddingService, get_embedding_service
    from src.embedding.worker import EmbeddingWorker

_EXPORTS: dict[str, tuple[str, str]] = {
    "EmbeddingConfig": ("src.embedding.config", "EmbeddingConfig"),
    "ModelType": ("src.embedding.config", "ModelType"),
    "EmbeddingJob": ("src.embedding.queue", "EmbeddingJob"),
    "EmbeddingQueue": ("src.embedding.queue", "EmbeddingQueue"),
    "EmbeddingService": ("src.embedding.service", "EmbeddingService"),
    "get_embedding_service": ("src.embedding.service", "get_embedding_service"),
    "EmbeddingWorker": ("src.embedding.worker", "EmbeddingWorker"),
}

__all__ = [
    "EmbeddingConfig",
    "EmbeddingJob",
    "EmbeddingQueue",
    "EmbeddingService",
    "EmbeddingWorker",
    "ModelType",
    "get_embedding_service",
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
