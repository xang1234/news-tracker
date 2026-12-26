"""Supervisor loops: only back-to-back failures escalate the reconnect backoff."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from src.clustering.worker import ClusteringWorker
from src.config.settings import get_settings
from src.embedding.worker import EmbeddingWorker
from src.narrative.worker import NarrativeWorker
from src.queues import backoff as backoff_module
from src.sentiment.worker import SentimentWorker

WORKERS = [EmbeddingWorker, SentimentWorker, ClusteringWorker, NarrativeWorker]
GIVES_UP = [EmbeddingWorker, SentimentWorker, ClusteringWorker]  # NarrativeWorker retries forever


def _worker(cls, *, connect_failures: int = 0, run_failures: int = 0):
    """A worker whose connects, then runs, fail the given number of times; then it stops."""
    worker = cls()
    worker._cleanup = AsyncMock()
    worker._maintenance_loop = AsyncMock()  # NarrativeWorker's side task
    connects = runs = 0

    async def connect():
        nonlocal connects
        connects += 1
        if connects <= connect_failures:
            raise ConnectionError("redis is down")

    async def process_loop():
        nonlocal runs
        runs += 1
        if runs <= run_failures:
            raise ConnectionError("redis went away")
        worker._running = False

    worker._connect_dependencies = connect
    worker._process_loop = process_loop
    return worker


def _record_sleeps(monkeypatch) -> list[float]:
    delays: list[float] = []
    monkeypatch.setattr(asyncio, "sleep", AsyncMock(side_effect=delays.append))
    return delays


@pytest.mark.parametrize("cls", WORKERS)
async def test_failure_after_healthy_run_starts_backoff_over(cls, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(backoff_module, "HEALTHY_RUN_SECONDS", 0.0)  # every run was healthy
    delays = _record_sleeps(monkeypatch)

    # More outages than max_consecutive_failures, each after a healthy run:
    # the worker keeps going and every retry waits only the base delay.
    await _worker(cls, run_failures=settings.worker_max_consecutive_failures + 2).start()

    assert len(delays) == settings.worker_max_consecutive_failures + 2
    assert max(delays) <= settings.worker_backoff_base_delay * 1.5


@pytest.mark.parametrize("cls", GIVES_UP)
async def test_back_to_back_failures_still_escalate_and_give_up(cls, monkeypatch):
    settings = get_settings()
    delays = _record_sleeps(monkeypatch)

    with pytest.raises(ConnectionError):
        await _worker(cls, run_failures=settings.worker_max_consecutive_failures + 5).start()

    assert len(delays) == settings.worker_max_consecutive_failures
    assert delays[-1] > settings.worker_backoff_base_delay * 1.5


@pytest.mark.parametrize("cls", WORKERS)
async def test_failed_connect_is_never_a_healthy_run(cls, monkeypatch):
    settings = get_settings()
    # Any elapsed time counts as healthy, as for a connect that hangs past the threshold.
    monkeypatch.setattr(backoff_module, "HEALTHY_RUN_SECONDS", 0.0)
    delays = _record_sleeps(monkeypatch)
    worker = _worker(cls, connect_failures=settings.worker_max_consecutive_failures + 5)

    if cls in GIVES_UP:
        with pytest.raises(ConnectionError):
            await worker.start()
        assert len(delays) == settings.worker_max_consecutive_failures
    else:
        await worker.start()
    assert delays[-1] > settings.worker_backoff_base_delay * 1.5
