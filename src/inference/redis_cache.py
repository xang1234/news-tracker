"""Chunked, pipelined JSON cache reads and writes for the inference services."""

from __future__ import annotations

import json
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# Keys per MGET / SETEX pipeline: keeps any one Redis command and reply bounded for large callers.
CHUNK_KEYS = 500


async def mget_json(redis: Any, keys: list[str]) -> list[Any | None]:
    """Fetch and decode many keys, ``CHUNK_KEYS`` per MGET.

    A missing or corrupt entry decodes to None (a miss), as it did with one GET per
    key. A Redis error propagates; callers treat it as all misses.
    """
    raw_values: list[Any] = []
    for i in range(0, len(keys), CHUNK_KEYS):
        raw_values.extend(await redis.mget(keys[i : i + CHUNK_KEYS]))
    return [_loads(raw) for raw in raw_values]


async def setex_json(redis: Any, items: list[tuple[str, Any]], ttl: int) -> None:
    """Store many JSON values with one non-transactional SETEX pipeline per ``CHUNK_KEYS``."""
    for i in range(0, len(items), CHUNK_KEYS):
        pipe = redis.pipeline(transaction=False)
        for key, value in items[i : i + CHUNK_KEYS]:
            pipe.setex(key, ttl, json.dumps(value))
        await pipe.execute()


def _loads(raw: Any) -> Any | None:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        logger.warning("Ignoring corrupt cache entry")
        return None
