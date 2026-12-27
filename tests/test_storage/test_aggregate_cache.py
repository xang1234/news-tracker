"""AggregateCache and its use in DocumentRepository: sharing, staleness, keys, invalidation."""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from src.storage.aggregate_cache import AggregateCache
from src.storage.repository import DocumentRepository


class Source:
    def __init__(self) -> None:
        self.calls = 0
        self.gate: asyncio.Event | None = None

    async def compute(self) -> int:
        self.calls += 1
        if self.gate:
            await self.gate.wait()
        return self.calls


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def test_concurrent_callers_share_one_computation_and_fresh_hits_reuse_it():
    async def scenario():
        cache, src = AggregateCache(), Source()
        src.gate = asyncio.Event()
        callers = [asyncio.ensure_future(cache.get("k", src.compute)) for _ in range(20)]
        await asyncio.sleep(0)
        src.gate.set()
        assert await asyncio.gather(*callers) == [1] * 20
        assert await cache.get("k", src.compute) == 1
        assert src.calls == 1

    run(scenario())


def test_stale_entry_is_served_while_one_refresh_runs():
    async def scenario():
        cache, src = AggregateCache(fresh_seconds=0, stale_seconds=60), Source()
        assert await cache.get("k", src.compute) == 1
        assert await cache.get("k", src.compute) == 1  # stale value, refresh started
        assert await cache.get("k", src.compute) == 1  # refresh pending: not started twice
        assert src.calls == 1
        await asyncio.sleep(0)
        assert src.calls == 2
        assert await cache.get("k", src.compute) == 2
        await asyncio.sleep(0)  # let the refresh that stale read started finish

    run(scenario())


def test_expired_entry_waits_for_a_new_value():
    async def scenario():
        cache, src = AggregateCache(fresh_seconds=0, stale_seconds=0), Source()
        assert await cache.get("k", src.compute) == 1
        assert await cache.get("k", src.compute) == 2

    run(scenario())


def test_errors_reach_waiters_and_are_not_cached():
    async def scenario():
        cache = AggregateCache()

        async def boom() -> int:
            raise RuntimeError("db down")

        with pytest.raises(RuntimeError):
            await cache.get("k", boom)
        src = Source()
        assert await cache.get("k", src.compute) == 1

    run(scenario())


def entity_row(name: str) -> dict:
    ts = datetime(2026, 12, 1, tzinfo=UTC)
    return {
        "type": "COMPANY",
        "normalized": name,
        "mention_count": 3,
        "first_seen": ts,
        "last_seen": ts,
    }


def test_repository_calls_with_different_arguments_do_not_share_an_entry():
    async def scenario():
        db = AsyncMock()
        db.fetchval = AsyncMock(return_value=1)
        db.fetch = AsyncMock(side_effect=lambda sql, *params: [entity_row(params[0])])
        repo = DocumentRepository(db)
        company, _ = await repo.list_entities(entity_type="COMPANY")
        person, _ = await repo.list_entities(entity_type="PERSON")
        positional, _ = await repo.list_entities("COMPANY")
        assert [company[0]["normalized"], person[0]["normalized"]] == ["COMPANY", "PERSON"]
        assert positional == company
        assert db.fetch.await_count == 2

    run(scenario())


def test_merge_entity_invalidates_cached_aggregates():
    async def scenario():
        db = AsyncMock()
        db.fetchval = AsyncMock(return_value=1)
        db.fetch = AsyncMock(return_value=[entity_row("NVIDIA CORP")])
        repo = DocumentRepository(db)
        before, _ = await repo.list_entities()
        await repo.merge_entity("COMPANY", "NVIDIA CORP", "COMPANY", "NVIDIA")
        db.fetch.return_value = [entity_row("NVIDIA")]
        after, _ = await repo.list_entities()
        assert [before[0]["normalized"], after[0]["normalized"]] == ["NVIDIA CORP", "NVIDIA"]

    run(scenario())


def test_cooccurrence_is_cached_per_entity_and_cleared_by_merge():
    async def scenario():
        db = AsyncMock()
        db.fetchval = AsyncMock(return_value=1)
        db.fetch = AsyncMock(
            return_value=[
                {"type": "TICKER", "normalized": "NVDA", "cooccurrence_count": 3, "jaccard": 0.5}
            ]
        )
        repo = DocumentRepository(db)
        first = await repo.get_cooccurring_entities("COMPANY", "NVIDIA")
        assert await repo.get_cooccurring_entities("COMPANY", "NVIDIA", limit=20) == first
        assert db.fetch.await_count == 1
        await repo.get_cooccurring_entities("COMPANY", "AMD")
        assert db.fetch.await_count == 2
        await repo.merge_entity("COMPANY", "NVIDIA CORP", "COMPANY", "NVIDIA")
        await repo.get_cooccurring_entities("COMPANY", "NVIDIA")
        assert db.fetch.await_count == 3

    run(scenario())


def test_timed_out_caller_does_not_cancel_the_shared_computation():
    async def scenario():
        gate = asyncio.Event()
        db = AsyncMock()

        async def fetchval(sql, *args):
            await gate.wait()
            return 7

        db.fetchval = AsyncMock(side_effect=fetchval)
        repo = DocumentRepository(db)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(repo.count_documents_with_entities(), timeout=0.01)
        gate.set()
        assert await repo.count_documents_with_entities() == 7
        assert db.fetchval.await_count == 1

    run(scenario())


def test_document_stats_reads_latest_ingestion_live_while_counts_are_cached():
    async def scenario():
        db = AsyncMock()
        db.fetch = AsyncMock(return_value=[])
        first, second = (
            datetime(2026, 12, 26, 12, 0, tzinfo=UTC),
            datetime(2026, 12, 26, 12, 9, tzinfo=UTC),
        )
        counts = {"total": 10, "finbert_pct": 1.0, "minilm_pct": 1.0, "sentiment_pct": 1.0}
        bounds = {"earliest": first, "latest": first, "latest_fetched": first}
        db.fetchrow = AsyncMock(side_effect=[counts, bounds, {**bounds, "latest_fetched": second}])
        repo = DocumentRepository(db)
        assert (await repo.get_document_stats())["latest_fetched_at"] == first.isoformat()
        stats = await repo.get_document_stats()
        assert stats["latest_fetched_at"] == second.isoformat()
        assert stats["total_count"] == 10
        assert db.fetch.await_count == 1

    run(scenario())


def test_many_distinct_searches_do_not_evict_another_methods_entry():
    async def scenario():
        db = AsyncMock()
        db.fetchval = AsyncMock(return_value=0)
        db.fetch = AsyncMock(return_value=[])
        repo = DocumentRepository(db)
        await repo.get_entity_counts(limit=10_000)
        for i in range(300):
            await repo.list_entities(search=f"q{i}")
        calls = db.fetch.await_count
        await repo.get_entity_counts(limit=10_000)
        assert db.fetch.await_count == calls

    run(scenario())
