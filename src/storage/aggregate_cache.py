"""Single-flight, stale-while-revalidate cache for whole-table aggregate reads.

Entity directory and document stats aggregate every row of ``documents``: seconds
of database work at 500k documents, and the same answer for every caller. This
cache makes one process compute each answer at most once per ``fresh_seconds``,
however many requests arrive.

- Fresh entry: returned as is.
- Stale entry (younger than ``stale_seconds``): returned at once while one
  background task recomputes it.
- Missing or expired entry: the caller waits for the computation, which
  concurrent callers share. It runs as its own task, so a caller that is
  cancelled (client gone, request timeout) does not cancel it for the others.

Errors propagate to the callers waiting on that computation and are not cached.

Ceiling: answers lag writes from other processes by up to ``fresh_seconds``
(``stale_seconds`` for the first read after an idle spell), and each API process
computes its own copy. If exact live counts matter, maintain a rollup table at
write time instead.
"""

import asyncio
import functools
import logging
import time
from collections.abc import Awaitable, Callable, Hashable
from typing import Any

logger = logging.getLogger(__name__)


class AggregateCache:
    def __init__(
        self,
        fresh_seconds: float = 30.0,
        stale_seconds: float = 600.0,
        max_entries: int = 256,
    ) -> None:
        self._fresh = fresh_seconds
        self._stale = stale_seconds
        self._max_entries = max_entries
        self._generation = 0
        self._entries: dict[Hashable, tuple[float, Any]] = {}
        self._inflight: dict[tuple[int, Hashable], asyncio.Task[Any]] = {}

    async def get(self, key: Hashable, compute: Callable[[], Awaitable[Any]]) -> Any:
        entry = self._entries.get(key)
        age = time.monotonic() - entry[0] if entry else None
        if entry and age < self._fresh:
            return entry[1]
        flight = (self._generation, key)
        task = self._inflight.get(flight)
        if task is None:
            task = asyncio.ensure_future(self._compute(flight, compute))
            task.add_done_callback(_retrieve_exception)
            self._inflight[flight] = task
        if entry and age < self._stale:
            return entry[1]
        return await asyncio.shield(task)

    def clear(self) -> None:
        """Drop every entry; computations already running are not stored."""
        self._generation += 1
        self._entries.clear()
        self._inflight.clear()

    async def _compute(
        self, flight: tuple[int, Hashable], compute: Callable[[], Awaitable[Any]]
    ) -> Any:
        generation, key = flight
        try:
            value = await compute()
            if generation == self._generation:
                self._entries.pop(key, None)
                self._entries[key] = (time.monotonic(), value)
                if len(self._entries) > self._max_entries:
                    del self._entries[next(iter(self._entries))]
            return value
        except Exception:
            logger.exception("aggregate_cache_compute_failed key=%r", key)
            raise
        finally:
            if self._inflight.get(flight) is asyncio.current_task():
                del self._inflight[flight]


def _retrieve_exception(task: asyncio.Task[Any]) -> None:
    # A background refresh nobody awaits would otherwise warn "exception never retrieved".
    if not task.cancelled():
        task.exception()


def cached_aggregate(method: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Serve ``method`` through ``self._aggregate_cache``, keyed by its name and arguments.

    Callers share the returned object, so they must not mutate it.
    """

    @functools.wraps(method)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        key = (method.__name__, args, tuple(sorted(kwargs.items())))
        return await self._aggregate_cache.get(key, lambda: method(self, *args, **kwargs))

    return wrapper
