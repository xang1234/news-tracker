"""A stored document is queued and claim-extracted before the next one is touched.

Its redelivery is acked as a duplicate, so stages 4-6 deferred to the end of
the batch would be lost for good if the worker dies (or is cancelled) mid-batch.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.processing_service import ProcessingService


@pytest.mark.asyncio
@pytest.mark.parametrize("store_concurrency", [1, 32])
async def test_cancel_mid_batch_keeps_stages_4_to_6_of_stored_docs(store_concurrency: int) -> None:
    svc = ProcessingService.__new__(ProcessingService)
    svc._store_concurrency = store_concurrency
    svc._preprocessor = SimpleNamespace(process=lambda doc: doc)
    svc._queue = AsyncMock()
    svc._metrics = MagicMock()
    svc._repository = object()
    svc._embedding_queue = AsyncMock()
    svc._sentiment_queue = AsyncMock()
    svc._claim_extraction_enabled = True
    svc._claim_repo = object()
    svc._extract_and_persist_claims = AsyncMock()

    async def store_if_unique(doc, *, repository):
        if doc.id == "news_1":
            raise asyncio.CancelledError  # worker shut down during the second store
        return SimpleNamespace(is_duplicate=False)

    svc._deduplicator = SimpleNamespace(
        store_if_unique=store_if_unique, collision_keys=lambda doc: {doc.id}
    )
    batch = [
        (f"m{i}", SimpleNamespace(id=f"news_{i}", platform="news", should_filter=False))
        for i in range(2)
    ]

    with pytest.raises(asyncio.CancelledError):
        await svc._process_batch(batch)

    svc._embedding_queue.publish.assert_awaited_once_with("news_0")
    svc._sentiment_queue.publish.assert_awaited_once_with("news_0")
    assert svc._extract_and_persist_claims.await_args.args[0].id == "news_0"


@pytest.mark.asyncio
@pytest.mark.parametrize("store_concurrency", [1, 32])
async def test_redis_error_in_dedup_leaves_the_message_pending(store_concurrency: int) -> None:
    """A Redis timeout must not dead-letter the doc: XAUTOCLAIM redelivers it."""
    import redis.asyncio as aioredis

    svc = ProcessingService.__new__(ProcessingService)
    svc._store_concurrency = store_concurrency
    svc._preprocessor = SimpleNamespace(process=lambda doc: doc)
    svc._queue = AsyncMock()
    svc._metrics = MagicMock()
    svc._repository = object()
    svc._embedding_queue = None
    svc._sentiment_queue = None
    svc._claim_extraction_enabled = False

    async def store_if_unique(doc, *, repository):
        if doc.id == "news_0":
            raise aioredis.TimeoutError("Timeout reading from socket")
        raise RuntimeError("bad document")

    svc._deduplicator = SimpleNamespace(
        store_if_unique=store_if_unique,
        collision_keys=lambda doc: {doc.id},
        stats={"index_size": 0},
    )
    batch = [
        (f"m{i}", SimpleNamespace(id=f"news_{i}", platform="news", should_filter=False))
        for i in range(2)
    ]

    await svc._process_batch(batch)

    svc._queue.nack.assert_awaited_once_with("m1", "bad document")  # non-Redis errors still DLQ
    assert "m0" not in svc._queue.ack_batch.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("store_concurrency", [1, 32])
async def test_dropped_db_connection_leaves_the_message_pending(store_concurrency: int) -> None:
    """A Postgres connection lost mid-store must not dead-letter the docs in flight."""
    import asyncpg

    svc = ProcessingService.__new__(ProcessingService)
    svc._store_concurrency = store_concurrency
    svc._preprocessor = SimpleNamespace(process=lambda doc: doc)
    svc._queue = AsyncMock()
    svc._metrics = MagicMock()
    svc._repository = object()
    svc._embedding_queue = None
    svc._sentiment_queue = None
    svc._claim_extraction_enabled = False
    errors = {
        "news_0": asyncpg.exceptions.ConnectionDoesNotExistError(
            "connection was closed in the middle of operation"
        ),
        "news_1": asyncpg.InterfaceError(
            "cannot call Transaction.__aexit__(): the underlying connection is closed"
        ),
    }

    async def store_if_unique(doc, *, repository):
        raise errors[doc.id]

    svc._deduplicator = SimpleNamespace(
        store_if_unique=store_if_unique,
        collision_keys=lambda doc: {doc.id},
        stats={"index_size": 0},
    )
    batch = [
        (f"m{i}", SimpleNamespace(id=f"news_{i}", platform="news", should_filter=False))
        for i in range(2)
    ]

    await svc._process_batch(batch)

    svc._queue.nack.assert_not_awaited()
    assert svc._queue.ack_batch.await_args.args[0] == []
