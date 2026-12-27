"""A re-fetched doc whose exact content is already stored skips preprocessing and re-queues.

Adapters return their latest N items every poll; store_if_unique would write
nothing for these, so only first deliveries of stored content are skipped.
Redeliveries still run in full, since they may be finishing an earlier delivery.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.processing_service import ProcessingService


def _service(existing_exact_fingerprints: AsyncMock) -> tuple[ProcessingService, list[str]]:
    preprocessed: list[str] = []

    def process(doc):
        preprocessed.append(doc.id)
        return doc

    svc = ProcessingService.__new__(ProcessingService)
    svc._preprocessor = SimpleNamespace(process=process)
    svc._queue = AsyncMock()
    svc._metrics = MagicMock()
    svc._repository = SimpleNamespace(existing_exact_fingerprints=existing_exact_fingerprints)
    svc._embedding_queue = AsyncMock()
    svc._sentiment_queue = None
    svc._claim_extraction_enabled = False
    svc._deduplicator = SimpleNamespace(
        build_exact_fingerprint=lambda doc: f"fp:{doc.content}",
        store_if_unique=AsyncMock(return_value=SimpleNamespace(is_duplicate=False)),
        stats={"index_size": 0},
    )
    return svc, preprocessed


def _batch() -> list:
    contents = ["seen", "seen", "new"]  # m1 is a redelivery of stored content
    return [
        (f"m{i}", SimpleNamespace(id=f"d{i}", platform="news", should_filter=False, content=c))
        for i, c in enumerate(contents)
    ]


@pytest.mark.asyncio
async def test_first_delivery_of_stored_content_is_acked_without_processing() -> None:
    lookup = AsyncMock(return_value={"fp:seen"})
    svc, preprocessed = _service(lookup)

    await svc._process_batch(_batch(), first_deliveries={"m0", "m2"})

    assert sorted(lookup.await_args.args[0]) == ["fp:new", "fp:seen"]
    assert preprocessed == ["d1", "d2"]
    assert [c.args[0] for c in svc._embedding_queue.publish.await_args_list] == ["d1", "d2"]
    assert svc._queue.ack_batch.await_args.args[0] == ["m0", "m1", "m2"]


@pytest.mark.asyncio
async def test_failed_lookup_processes_the_batch_in_full() -> None:
    svc, preprocessed = _service(AsyncMock(side_effect=OSError("db down")))

    await svc._process_batch(_batch(), first_deliveries={"m0", "m2"})

    assert preprocessed == ["d0", "d1", "d2"]


@pytest.mark.asyncio
async def test_reclaimed_messages_are_never_first_deliveries() -> None:
    from src.ingestion.queue import QueueMessage

    async def consume_batches(**_):
        yield [QueueMessage("m0", "doc0"), QueueMessage("m1", "doc1", retry_count=1)]

    svc = ProcessingService.__new__(ProcessingService)
    svc._queue = SimpleNamespace(consume_batches=consume_batches)
    svc._batch_size = 2
    svc._running = False
    svc._process_batch = AsyncMock()

    await svc._process_loop()

    assert svc._process_batch.await_args.kwargs["first_deliveries"] == {"m0"}
