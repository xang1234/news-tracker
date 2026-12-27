"""DocumentQueue trims entries every consumer group has acked."""

from unittest.mock import AsyncMock

import pytest

from src.ingestion.queue import DocumentQueue


def _queue(groups: list[dict], pending_min: dict[str, str]) -> tuple[DocumentQueue, AsyncMock]:
    redis = AsyncMock()
    redis.xinfo_groups.return_value = groups
    redis.xpending.side_effect = lambda stream, group: {"min": pending_min[group]}
    queue = DocumentQueue(redis_url="redis://unused", stream_name="raw")
    queue._redis = redis
    queue._stream_config = queue._get_stream_config()
    return queue, redis


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("groups", "pending_min", "floor"),
    [
        # Nothing pending: everything before the last delivered entry is done.
        ([{"name": "g", "pending": 0, "last-delivered-id": "20-0"}], {}, "20-0"),
        # A pending entry older than the last delivered one is still needed; ids sort numerically.
        ([{"name": "g", "pending": 2, "last-delivered-id": "100-0"}], {"g": "9-5"}, "9-5"),
        # Every group counts: one that has read nothing keeps the whole stream.
        (
            [
                {"name": "g", "pending": 0, "last-delivered-id": "100-0"},
                {"name": "audit", "pending": 0, "last-delivered-id": "0-0"},
            ],
            {},
            "0-0",
        ),
    ],
)
async def test_ack_batch_trims_below_what_every_group_still_needs(groups, pending_min, floor):
    queue, redis = _queue(groups, pending_min)

    await queue.ack_batch(["1-0"])

    redis.xack.assert_awaited_once_with("raw", "processing_workers", "1-0")
    redis.xtrim.assert_awaited_once_with("raw", minid=floor, approximate=True)


@pytest.mark.asyncio
async def test_trim_failure_does_not_fail_the_ack():
    queue, redis = _queue([{"name": "g", "pending": 0, "last-delivered-id": "5-0"}], {})
    redis.xtrim.side_effect = ConnectionError("gone")

    await queue.ack_batch(["1-0"])

    redis.xack.assert_awaited_once()
