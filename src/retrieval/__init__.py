"""Claim/assertion retrieval substrate: a semantic index over the structured
fact layer (resolved assertions + evidence claims) for grounded RAG.

The briefing generator and Q&A endpoint consume :class:`ClaimRetrievalService`
to fetch the top-K verified claims for a theme or free-text query, each with
confidence, lane, and lineage.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.retrieval.config import ClaimRetrievalConfig
    from src.retrieval.repository import ClaimRetrievalRepository
    from src.retrieval.schemas import ClaimRetrievalFilter, RetrievedClaim
    from src.retrieval.service import RETRIEVAL_MODEL, ClaimRetrievalService
    from src.retrieval.text import claim_embedding_text

_EXPORTS: dict[str, tuple[str, str]] = {
    "ClaimRetrievalConfig": ("src.retrieval.config", "ClaimRetrievalConfig"),
    "ClaimRetrievalRepository": ("src.retrieval.repository", "ClaimRetrievalRepository"),
    "ClaimRetrievalFilter": ("src.retrieval.schemas", "ClaimRetrievalFilter"),
    "RetrievedClaim": ("src.retrieval.schemas", "RetrievedClaim"),
    "RETRIEVAL_MODEL": ("src.retrieval.service", "RETRIEVAL_MODEL"),
    "ClaimRetrievalService": ("src.retrieval.service", "ClaimRetrievalService"),
    "claim_embedding_text": ("src.retrieval.text", "claim_embedding_text"),
}

__all__ = [
    "RETRIEVAL_MODEL",
    "ClaimRetrievalConfig",
    "ClaimRetrievalFilter",
    "ClaimRetrievalRepository",
    "ClaimRetrievalService",
    "RetrievedClaim",
    "claim_embedding_text",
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
