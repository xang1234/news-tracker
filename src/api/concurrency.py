"""Run blocking CPU/ML work off the event loop.

spaCy, TextRank and regex extraction hold the loop for seconds on long inputs,
which stalls every other request in the process. ``run_blocking`` moves that
work to a worker thread.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import weakref
from collections.abc import Awaitable, Callable
from typing import Any

# ponytail: one model call at a time, process-wide. Lazy model init can't
# double-load and a pipeline is never shared across threads; throughput matches
# the old on-loop behaviour. Per-service locks if CPU routes need parallelism.
_model_lock = threading.Lock()

# Caps threads parked on the lock so they can't drain the default executor
# (which also serves DNS lookups). Keyed by loop: a semaphore binds to one.
_MAX_WAITING = 4
_slots: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def _call_locked(fn: Callable[[], Any]) -> Any:
    with _model_lock:
        result = fn()
        # NER/keywords expose async batch methods whose bodies never await I/O.
        return asyncio.run(result) if inspect.iscoroutine(result) else result


async def run_blocking(fn: Callable[[], Any | Awaitable[Any]]) -> Any:
    """Run ``fn`` in a worker thread, serialized with other model calls.

    ``fn`` may return a coroutine that never awaits loop-bound I/O (Redis,
    DB); it is run to completion on a private loop inside the thread.
    """
    loop = asyncio.get_running_loop()
    slots = _slots.get(loop)
    if slots is None:
        slots = _slots[loop] = asyncio.Semaphore(_MAX_WAITING)
    await slots.acquire()
    # Free the slot when the thread finishes, not when the caller stops waiting:
    # a request cancelled by TimeoutMiddleware cannot stop its thread, and
    # releasing early would let parked threads pile up past _MAX_WAITING.
    work = asyncio.ensure_future(asyncio.to_thread(_call_locked, fn))

    def finished(task: asyncio.Future[Any]) -> None:
        slots.release()
        if not task.cancelled():
            task.exception()  # mark retrieved: an abandoned call must not warn at GC

    work.add_done_callback(finished)
    return await asyncio.shield(work)
