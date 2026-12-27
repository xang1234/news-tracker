"""ProcessingService runs CPU-bound preprocessing off the event loop.

In the `worker` command ingestion shares the event loop with processing, so a
batch of NER + coref (seconds per long document) must not stall it.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.processing_service import ProcessingService


class _SlowPreprocessor:
    """Stands in for NER + coref: holds its thread for 0.2 s per document."""

    def process(self, doc):
        time.sleep(0.2)
        return doc


@pytest.mark.asyncio
async def test_preprocessing_does_not_block_the_event_loop() -> None:
    # Bypass __init__ (queue/DB construction); filtered docs skip storage.
    svc = ProcessingService.__new__(ProcessingService)
    svc._store_concurrency = 1
    svc._preprocessor = _SlowPreprocessor()
    svc._queue = AsyncMock()
    svc._metrics = MagicMock()
    svc._repository = object()
    svc._deduplicator = SimpleNamespace(stats={"index_size": 0})
    svc._embedding_queue = svc._sentiment_queue = None
    batch = [
        (f"m{i}", SimpleNamespace(id=f"news_{i}", platform="news", should_filter=True))
        for i in range(3)
    ]

    ticks = 0

    async def tick() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker = asyncio.create_task(tick())
    await svc._process_batch(batch)
    ticker.cancel()

    # 0.6 s of preprocessing: ~60 ticks when the loop stays free, 0 when blocked.
    assert ticks >= 10
