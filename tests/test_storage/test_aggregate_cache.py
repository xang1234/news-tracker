"""AggregateCache: one computation per key, stale-while-revalidate, invalidation."""

import asyncio

import pytest

from src.storage.aggregate_cache import AggregateCache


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


def test_clear_discards_entries_and_results_of_running_computations():
    async def scenario():
        cache, src = AggregateCache(), Source()
        src.gate = asyncio.Event()
        before = asyncio.ensure_future(cache.get("k", src.compute))
        await asyncio.sleep(0)
        cache.clear()
        src.gate.set()
        assert await before == 1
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
