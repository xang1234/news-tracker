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

An entry's age counts from when its computation started. Errors propagate to the
callers waiting on that computation and are not cached. Past ``max_entries`` the
least recently read entry is dropped.

Ceiling: answers lag writes from other processes by up to ``fresh_seconds``
(``stale_seconds`` for the first read after an idle spell), and each API process
computes its own copy. If exact live counts matter, maintain a rollup table at
write time instead.
"""

import asyncio
import functools
import inspect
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
        self._entries: dict[Hashable, tuple[float, Any]] = {}
        self._inflight: dict[Hashable, asyncio.Task[Any]] = {}

    async def get(self, key: Hashable, compute: Callable[[], Awaitable[Any]]) -> Any:
        entry = self._entries.pop(key, None)
        if entry:
            self._entries[key] = entry
            age = time.monotonic() - entry[0]
            if age < self._fresh:
                return entry[1]
        loop = asyncio.get_running_loop()
        task = self._inflight.get(key)
        # A flight from a loop that closed mid-computation never finishes here.
        if task is None or task.done() or task.get_loop() is not loop:
            task = loop.create_task(self._compute(key, compute))
            task.add_done_callback(functools.partial(self._settle, key))
            self._inflight[key] = task
        if entry and age < self._stale:
            return entry[1]
        return await asyncio.shield(task)

    async def _compute(self, key: Hashable, compute: Callable[[], Awaitable[Any]]) -> Any:
        started = time.monotonic()
        try:
            value = await compute()
        except Exception:
            logger.exception("aggregate_cache_compute_failed key=%r", key)
            raise
        self._entries.pop(key, None)
        self._entries[key] = (started, value)
        if len(self._entries) > self._max_entries:
            del self._entries[next(iter(self._entries))]
        return value

    def _settle(self, key: Hashable, task: asyncio.Task[Any]) -> None:
        if self._inflight.get(key) is task:
            del self._inflight[key]
        # A background refresh nobody awaits would otherwise warn "exception never retrieved".
        if not task.cancelled():
            task.exception()


def cached_aggregate(method: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Serve ``method`` through its own ``AggregateCache`` in ``self._aggregate_caches``.

    Each method gets its own cache, so many distinct search or entity keys can only
    evict each other. Keys are the bound arguments with defaults applied, so
    positional, keyword and default-filled calls share an entry. Callers share the
    returned object, so they must not mutate it. Clearing ``self._aggregate_caches``
    invalidates every method; it does not cancel computations already running.
    """
    signature = inspect.signature(method)

    @functools.wraps(method)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        key = tuple(bound.arguments.items())[1:]
        cache = self._aggregate_caches.get(method.__name__)
        if cache is None:
            cache = self._aggregate_caches[method.__name__] = AggregateCache()
        return await cache.get(key, lambda: method(self, *args, **kwargs))

    return wrapper
