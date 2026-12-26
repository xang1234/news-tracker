"""Supervisor loops: only back-to-back failures escalate the reconnect backoff."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from src.clustering.worker import ClusteringWorker
from src.config.settings import get_settings
from src.embedding.worker import EmbeddingWorker
from src.queues import backoff as backoff_module
from src.sentiment.worker import SentimentWorker

WORKERS = [EmbeddingWorker, SentimentWorker, ClusteringWorker]


def _failing_worker(cls, failures: int):
    """A worker whose session fails ``failures`` times, then stops cleanly."""
    worker = cls()
    worker._connect_dependencies = AsyncMock()
    worker._cleanup = AsyncMock()
    calls = 0

    async def process_loop():
        nonlocal calls
        calls += 1
        if calls > failures:
            worker._running = False
            return
        raise ConnectionError("redis went away")

    worker._process_loop = process_loop
    return worker


@pytest.mark.parametrize("cls", WORKERS)
async def test_failure_after_healthy_run_starts_backoff_over(cls, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(backoff_module, "HEALTHY_RUN_SECONDS", 0.0)  # every run was healthy
    delays: list[float] = []
    monkeypatch.setattr(asyncio, "sleep", AsyncMock(side_effect=delays.append))

    # More outages than max_consecutive_failures, each after a healthy run:
    # the worker keeps going and every retry waits only the base delay.
    await _failing_worker(cls, settings.worker_max_consecutive_failures + 2).start()

    assert len(delays) == settings.worker_max_consecutive_failures + 2
    assert max(delays) <= settings.worker_backoff_base_delay * 1.5


@pytest.mark.parametrize("cls", WORKERS)
async def test_back_to_back_failures_still_escalate_and_give_up(cls, monkeypatch):
    settings = get_settings()
    delays: list[float] = []
    monkeypatch.setattr(asyncio, "sleep", AsyncMock(side_effect=delays.append))

    with pytest.raises(ConnectionError):
        await _failing_worker(cls, settings.worker_max_consecutive_failures + 5).start()

    assert len(delays) == settings.worker_max_consecutive_failures
    assert delays[-1] > settings.worker_backoff_base_delay * 1.5
