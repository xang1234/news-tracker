"""ProcessingService overlaps the stores of a batch but keeps their dedup decisions.

Each doc's stages 2-6 run as a task, so a slow DB or Redis costs a batch about
one store's latency instead of one per doc. A doc that could duplicate an
earlier one in the batch still waits for it, as the sequential loop did.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.processing_service import ProcessingService


class _SlowSharedDedup:
    """Stores each new content once; every store takes 50 ms of I/O."""

    stats = {"index_size": 0}

    def __init__(self) -> None:
        self.stored: list[str] = []
        self.seen: set[str] = set()

    def collision_keys(self, doc):
        return {doc.content}

    async def store_if_unique(self, doc, *, repository):
        duplicate = doc.content in self.seen
        await asyncio.sleep(0.05)
        if duplicate:
            return SimpleNamespace(is_duplicate=True)
        self.seen.add(doc.content)
        self.stored.append(doc.id)
        return SimpleNamespace(is_duplicate=False)


def _service(dedup: _SlowSharedDedup) -> ProcessingService:
    svc = ProcessingService.__new__(ProcessingService)
    svc._preprocessor = SimpleNamespace(process=lambda doc: doc)
    svc._queue = AsyncMock()
    svc._metrics = MagicMock()
    svc._repository = object()
    svc._deduplicator = dedup
    svc._embedding_queue = AsyncMock()
    svc._sentiment_queue = None
    svc._claim_extraction_enabled = False
    return svc


def _doc(i: int, content: str) -> tuple[str, SimpleNamespace]:
    return f"m{i}", SimpleNamespace(
        id=f"d{i}", platform="news", content=content, should_filter=False
    )


@pytest.mark.asyncio
async def test_unrelated_stores_overlap() -> None:
    dedup = _SlowSharedDedup()
    svc = _service(dedup)

    start = time.monotonic()
    await svc._process_batch([_doc(i, f"text {i}") for i in range(10)])

    assert sorted(dedup.stored) == [f"d{i}" for i in range(10)]
    assert time.monotonic() - start < 0.3  # one after another would take 0.5 s
    assert sorted(svc._queue.ack_batch.await_args.args[0]) == sorted(f"m{i}" for i in range(10))


@pytest.mark.asyncio
async def test_duplicates_in_one_batch_keep_batch_order() -> None:
    dedup = _SlowSharedDedup()
    svc = _service(dedup)

    await svc._process_batch([_doc(0, "same"), _doc(1, "other"), _doc(2, "same")])

    assert dedup.stored == ["d0", "d1"]  # d2 waited for d0 and was caught as its duplicate
    svc._embedding_queue.publish.assert_any_await("d0")
    assert ("d2",) not in [c.args for c in svc._embedding_queue.publish.await_args_list]
    assert sorted(svc._queue.ack_batch.await_args.args[0]) == ["m0", "m1", "m2"]


@pytest.mark.asyncio
async def test_cancelled_batch_leaves_no_store_running() -> None:
    """Shutdown closes the DB pool right after cancelling: a store left running would fail
    there and dead-letter its doc."""
    dedup = _SlowSharedDedup()
    svc = _service(dedup)

    def slow_preprocess(doc):
        time.sleep(0.03)
        return doc

    svc._preprocessor = SimpleNamespace(process=slow_preprocess)
    batch_task = asyncio.create_task(svc._process_batch([_doc(i, f"text {i}") for i in range(5)]))
    await asyncio.sleep(0.07)  # docs 0-1 are storing, doc 2 is in preprocessing
    batch_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await batch_task
    await asyncio.sleep(0.1)  # longer than a store

    assert dedup.stored == []
    svc._queue.nack.assert_not_awaited()
