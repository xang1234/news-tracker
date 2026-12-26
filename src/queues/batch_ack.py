"""Acknowledge many stream messages in one XACK round trip."""

from src.queues.base import BaseRedisQueue


async def ack_all(queue: BaseRedisQueue, message_ids: list[str]) -> None:
    """XACK every id at once; ``BaseRedisQueue.ack`` costs a round trip per message."""
    # ponytail: fold into BaseRedisQueue once it grows a batch ack (base.py is owned elsewhere).
    if message_ids:
        config = queue.stream_config
        await queue.redis.xack(config.stream_name, config.consumer_group, *message_ids)
