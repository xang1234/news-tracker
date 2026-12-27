"""Tests for BaseRedisQueue batch consumption, periodic reclaim, ack_batch, and reconnect."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from unittest.mock import AsyncMock

import pytest
import redis.asyncio as aioredis

from src.queues import BaseRedisQueue, QueueConfig, StreamConfig


@dataclass
class _Job:
    message_id: str
    data: str
    retry_count: int = 0


class _TestQueue(BaseRedisQueue[_Job]):
    def _get_stream_config(self) -> StreamConfig:
        return StreamConfig(
            stream_name="batch_stream",
            consumer_group="batch_workers",
            dlq_stream_name="batch_stream:dlq",
            max_stream_length=1000,
        )

    def _get_consumer_prefix(self) -> str:
        return "batch_worker"

    def _parse_job(self, message_id: str, fields: dict[str, str]) -> _Job:
        return _Job(message_id=message_id, data=fields["data"])

    def _set_job_retry_count(self, job: _Job, retry_count: int) -> None:
        job.retry_count = retry_count


def _make_queue(config: QueueConfig | None = None) -> _TestQueue:
    q = _TestQueue("redis://localhost:6379", queue_config=config or QueueConfig())
    q._redis = AsyncMock()
    q._consumer_name = "batch_worker_01"
    q._stream_config = q._get_stream_config()
    return q


@pytest.mark.asyncio
async def test_partial_batch_flushes_after_batch_timeout() -> None:
    """Bad condition: 10 messages arrive for batch_size=32, then stream goes quiet.

    All 10/10 messages MUST flush after batch_timeout instead of stalling indefinitely.
    """
    q = _make_queue(QueueConfig(reclaim_interval_seconds=60.0))
    q._redis.xautoclaim = AsyncMock(return_value=["0-0", [], []])

    delivered = False

    async def fake_xreadgroup(*, count, block, **kwargs):
        nonlocal delivered
        del count, kwargs
        if not delivered:
            delivered = True
            return [
                (
                    "batch_stream",
                    [(f"1-{i}", {"data": f"doc_{i}"}) for i in range(10)],
                )
            ]
        await asyncio.sleep(min(block / 1000.0, 0.05))
        return []

    q._redis.xreadgroup = fake_xreadgroup

    flushed: list[_Job] = []

    async def runner() -> None:
        async for batch in q.consume_batches(batch_size=32, batch_timeout=0.12, block_ms=500):
            flushed.extend(batch)
            if len(flushed) >= 10:
                break

    await asyncio.wait_for(runner(), timeout=1.5)
    assert len(flushed) == 10
    assert [j.data for j in flushed] == [f"doc_{i}" for i in range(10)]


@pytest.mark.asyncio
async def test_periodic_reclaim_runs_once_per_interval_not_every_iteration() -> None:
    """XAUTOCLAIM runs on startup, then skips subsequent iterations within interval."""
    q = _make_queue(QueueConfig(reclaim_interval_seconds=60.0))
    reclaim_calls = 0

    async def fake_xautoclaim(*args, **kwargs):
        nonlocal reclaim_calls
        reclaim_calls += 1
        return ["0-0", [], []]

    batch_num = 0

    async def fake_xreadgroup(*args, **kwargs):
        nonlocal batch_num
        batch_num += 1
        return [
            (
                "batch_stream",
                [(f"{batch_num}-{i}", {"data": f"m_{batch_num}_{i}"}) for i in range(4)],
            )
        ]

    q._redis.xautoclaim = fake_xautoclaim
    q._redis.xreadgroup = fake_xreadgroup

    seen = 0
    async for batch in q.consume_batches(batch_size=4, batch_timeout=1.0, block_ms=100):
        seen += len(batch)
        if seen >= 20:
            break

    assert seen == 20
    assert batch_num == 5
    assert reclaim_calls == 1


@pytest.mark.asyncio
async def test_ack_batch_uses_single_variadic_xack() -> None:
    """ack_batch issues one variadic XACK with all IDs."""
    q = _make_queue()
    q._redis.xack = AsyncMock(return_value=3)

    await q.ack_batch(["1-0", "1-1", "1-2"])

    q._redis.xack.assert_called_once_with("batch_stream", "batch_workers", "1-0", "1-1", "1-2")

    # Empty list is a no-op
    await q.ack_batch([])
    assert q._redis.xack.call_count == 1


@pytest.mark.asyncio
async def test_ack_batch_retries_once_on_a_fresh_connection() -> None:
    """Bad condition: the connection drops during XACK.

    The same IDs are acked once more after _reconnect(), so the batch is not
    left pending for redelivery. A second failure still raises.
    """
    q = _make_queue()
    dead = q._redis
    dead.xack = AsyncMock(side_effect=aioredis.ConnectionError("killed"))
    fresh = AsyncMock()

    async def fake_reconnect() -> None:
        q._redis = fresh

    q._reconnect = fake_reconnect  # type: ignore[method-assign]

    await q.ack_batch(["1-0", "1-1"])

    fresh.xack.assert_awaited_once_with("batch_stream", "batch_workers", "1-0", "1-1")

    fresh.xack.side_effect = aioredis.ConnectionError("still down")
    q._redis = dead
    with pytest.raises(aioredis.ConnectionError):
        await q.ack_batch(["2-0"])


@pytest.mark.asyncio
async def test_dropped_redis_reconnect_recovery_in_consume_batches() -> None:
    """Bad condition: Redis ConnectionError triggers _reconnect() and preserves delivery."""
    q = _make_queue(
        QueueConfig(
            backoff_base_delay=0.01,
            backoff_max_delay=0.05,
            reclaim_interval_seconds=60.0,
        )
    )
    q._redis.xautoclaim = AsyncMock(return_value=["0-0", [], []])

    reconnected = False
    reads = 0

    async def fake_reconnect() -> None:
        nonlocal reconnected
        reconnected = True

    async def flaky_xreadgroup(*args, **kwargs):
        nonlocal reads
        reads += 1
        if reads == 1:
            return [("batch_stream", [("1-0", {"data": "before_drop"})])]
        if reads == 2:
            raise aioredis.ConnectionError("Simulated Redis disconnect")
        return [("batch_stream", [("2-0", {"data": "after_reconnect"})])]

    q._reconnect = fake_reconnect  # type: ignore[method-assign]
    q._redis.xreadgroup = flaky_xreadgroup

    batches: list[list[_Job]] = []
    async for batch in q.consume_batches(batch_size=2, batch_timeout=5.0, block_ms=100):
        batches.append(batch)
        break

    assert reconnected is True
    # The job buffered before the drop is still delivered, in the same batch.
    assert [j.data for j in batches[0]] == ["before_drop", "after_reconnect"]
    # Reclaim runs on start and again right after the reconnect.
    assert q._redis.xautoclaim.await_count == 2


@pytest.mark.asyncio
async def test_reclaim_after_reconnect_does_not_duplicate_a_buffered_job() -> None:
    """A job still in the open batch, reclaimed after the reconnect, is not added twice."""
    q = _make_queue(
        QueueConfig(backoff_base_delay=0.01, backoff_max_delay=0.05, reclaim_interval_seconds=60.0)
    )
    q._redis.xautoclaim = AsyncMock(
        side_effect=[["0-0", [], []], ["0-0", [("1-0", {"data": "before_drop"})], []]]
    )
    q._get_delivery_counts = AsyncMock(return_value={"1-0": 2})  # type: ignore[method-assign]
    q._reconnect = AsyncMock()  # type: ignore[method-assign]
    reads = 0

    async def flaky_xreadgroup(*args, **kwargs):
        nonlocal reads
        reads += 1
        if reads == 1:
            return [("batch_stream", [("1-0", {"data": "before_drop"})])]
        if reads == 2:
            raise aioredis.ConnectionError("Simulated Redis disconnect")
        return [("batch_stream", [("2-0", {"data": "after_reconnect"})])]

    q._redis.xreadgroup = flaky_xreadgroup

    gen = q.consume_batches(batch_size=2, batch_timeout=5.0, block_ms=100)
    batch = await anext(gen)
    await gen.aclose()

    assert [j.message_id for j in batch] == ["1-0", "2-0"]


@pytest.mark.asyncio
async def test_consume_batches_runs_the_batch_under_a_message_trace_context(monkeypatch) -> None:
    """Like consume(): the caller's work on a batch is linked to a producer trace."""
    from opentelemetry import context as otel_context

    import src.queues.base as base

    monkeypatch.setattr(base, "is_tracing_enabled", lambda: True)
    monkeypatch.setattr(
        base,
        "extract_trace_context",
        lambda fields: otel_context.set_value("tp", fields.get("traceparent")),
    )
    q = _make_queue(QueueConfig(reclaim_interval_seconds=60.0))
    q._redis.xautoclaim = AsyncMock(return_value=["0-0", [], []])
    q._redis.xreadgroup = AsyncMock(
        return_value=[
            (
                "batch_stream",
                [
                    ("1-0", {"data": "a", "traceparent": "tp-a"}),
                    ("1-1", {"data": "b", "traceparent": "tp-b"}),
                ],
            )
        ]
    )

    gen = q.consume_batches(batch_size=2, batch_timeout=5.0, block_ms=100)
    await anext(gen)
    seen = otel_context.get_value("tp")
    await gen.aclose()

    assert seen == "tp-b"
    assert otel_context.get_value("tp") is None  # detached once the batch is done


@pytest.mark.asyncio
async def test_consume_batches_block_never_outlasts_socket_timeout() -> None:
    """Like consume(): an idle BLOCK must return before the client read timeout fires."""
    q = _TestQueue("redis://unused", queue_config=QueueConfig(), socket_timeout=1.0)
    q._redis = AsyncMock()
    q._redis.xautoclaim.return_value = ["0-0", [], []]
    q._consumer_name = "batch_worker_01"
    q._stream_config = q._get_stream_config()
    blocks: list[int] = []

    async def xreadgroup(**kwargs):
        blocks.append(kwargs["block"])
        if len(blocks) > 1:
            raise asyncio.CancelledError  # a clean stop
        return []

    q._redis.xreadgroup = xreadgroup
    async for _ in q.consume_batches(batch_size=4, batch_timeout=5.0, block_ms=5000):
        pass

    assert blocks[0] == 500


@pytest.mark.asyncio
@pytest.mark.parametrize("consume", ["consume", "consume_batches"])
async def test_a_cancel_dropped_by_wait_for_still_stops_the_consumer(consume: str) -> None:
    """redis-py sends every command through asyncio.wait_for, and on Python 3.11
    wait_for drops a cancel that lands just as the send completes. The consumer
    must stop anyway instead of polling an idle stream forever (a hung shutdown).
    """
    q = _make_queue(QueueConfig(reclaim_interval_seconds=60.0))
    q._redis.xautoclaim = AsyncMock(return_value=["0-0", [], []])
    sending = asyncio.Event()

    async def fake_xreadgroup(**kwargs):
        del kwargs
        sent = asyncio.get_running_loop().create_future()
        sent.set_result(None)  # the command is written
        sending.set()
        await asyncio.wait_for(sent, timeout=5)  # how redis-py sends it
        await asyncio.sleep(0.01)  # BLOCK on an idle stream
        return []

    q._redis.xreadgroup = fake_xreadgroup

    async def run() -> None:
        async for _ in getattr(q, consume)():
            pass

    task = asyncio.create_task(run())
    await sending.wait()
    task.cancel()
    done, _ = await asyncio.wait({task}, timeout=1)
    task.cancel()  # a second cancel gets through; don't leak the task
    await asyncio.gather(task, return_exceptions=True)

    assert task in done
