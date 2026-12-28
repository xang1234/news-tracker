"""
Abstract base class for Redis Streams queue implementations.

Provides common functionality for Redis Streams-based message queues including:
- Connection lifecycle management
- Consumer group creation
- Message consumption with automatic pending message reclaim (XAUTOCLAIM)
- Acknowledgment and dead letter queue handling
- Health check and metrics

The pending reclaim mechanism uses XAUTOCLAIM (Redis 6.2+) to recover messages
that were delivered to a consumer but never acknowledged - typically due to
worker crashes or network failures. This ensures at-least-once delivery.
"""

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from types import TracebackType
from typing import Generic, TypeVar

import redis.asyncio as redis

from src.config.settings import get_settings
from src.observability.metrics import get_metrics
from src.observability.tracing import (
    extract_trace_context,
    inject_trace_context,
    is_tracing_enabled,
)
from src.queues.backoff import ExponentialBackoff
from src.queues.config import QueueConfig

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class StreamConfig:
    """
    Configuration for a Redis Stream.

    Attributes:
        stream_name: Name of the Redis stream
        consumer_group: Name of the consumer group
        dlq_stream_name: Name of the dead letter queue stream
        max_stream_length: Maximum stream length before trimming
    """

    stream_name: str
    consumer_group: str
    dlq_stream_name: str
    max_stream_length: int = 50_000


class BaseRedisQueue(ABC, Generic[T]):
    """
    Abstract base class for Redis Streams queue implementations.

    Provides common Redis connection lifecycle, message consumption with
    automatic pending message reclaim, and acknowledgment handling.

    Subclasses must implement:
        - _parse_job(): Convert Redis message fields to job type T
        - _get_stream_config(): Return StreamConfig for this queue
        - _get_consumer_prefix(): Return prefix for consumer name generation

    Type Parameters:
        T: The job/message type yielded by consume()

    Usage:
        class MyQueue(BaseRedisQueue[MyJob]):
            def _parse_job(self, message_id, fields) -> MyJob:
                return MyJob(message_id=message_id, data=fields["data"])

            def _get_stream_config(self) -> StreamConfig:
                return StreamConfig(
                    stream_name="my_stream",
                    consumer_group="my_workers",
                    dlq_stream_name="my_stream:dlq",
                )

            def _get_consumer_prefix(self) -> str:
                return "my_worker"

        async with MyQueue() as queue:
            async for job in queue.consume():
                process(job)
                await queue.ack(job.message_id)
    """

    def __init__(
        self,
        redis_url: str,
        queue_config: QueueConfig | None = None,
        socket_connect_timeout: float | None = None,
        socket_timeout: float | None = None,
    ):
        """
        Initialize the base queue.

        Args:
            redis_url: Redis connection URL
            queue_config: Configuration for reclaim behavior
            socket_connect_timeout: TCP connect timeout in seconds
            socket_timeout: Socket read/write timeout in seconds
        """
        settings = get_settings()
        self._redis_url = redis_url
        self._queue_config = queue_config or QueueConfig()
        self._socket_connect_timeout = (
            socket_connect_timeout
            if socket_connect_timeout is not None
            else settings.redis_socket_connect_timeout
        )
        self._socket_timeout = (
            socket_timeout if socket_timeout is not None else settings.queue_socket_timeout
        )

        self._redis: redis.Redis | None = None
        self._consumer_name: str | None = None
        self._stream_config: StreamConfig | None = None

    @abstractmethod
    def _parse_job(self, message_id: str, fields: dict[str, str]) -> T:
        """
        Parse a Redis message into a job object.

        Args:
            message_id: Redis stream message ID
            fields: Message fields from Redis

        Returns:
            Parsed job object of type T
        """
        ...

    @abstractmethod
    def _get_stream_config(self) -> StreamConfig:
        """
        Get the stream configuration for this queue.

        Returns:
            StreamConfig with stream names and settings
        """
        ...

    @abstractmethod
    def _get_consumer_prefix(self) -> str:
        """
        Get the prefix for consumer name generation.

        Returns:
            String prefix like "worker", "emb_worker", etc.
        """
        ...

    @abstractmethod
    def _set_job_retry_count(self, job: T, retry_count: int) -> None:
        """
        Set the retry count on a job object.

        Args:
            job: The job object to modify
            retry_count: Number of previous delivery attempts
        """
        ...

    async def connect(self) -> None:
        """Establish Redis connection and ensure stream/group exist."""
        self._redis = redis.from_url(
            self._redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=self._socket_connect_timeout,
            socket_timeout=self._socket_timeout,
        )

        # Cache stream config
        self._stream_config = self._get_stream_config()

        # Generate unique consumer name
        prefix = self._get_consumer_prefix()
        self._consumer_name = f"{prefix}_{uuid.uuid4().hex[:8]}"

        # Create consumer group if it doesn't exist
        try:
            await self._redis.xgroup_create(
                name=self._stream_config.stream_name,
                groupname=self._stream_config.consumer_group,
                id="0",
                mkstream=True,
            )
            logger.info(
                f"Created consumer group '{self._stream_config.consumer_group}' "
                f"for stream '{self._stream_config.stream_name}'"
            )
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise
            # Group already exists - this is fine

        logger.info(
            f"Connected to Redis, consumer={self._consumer_name}, "
            f"stream={self._stream_config.stream_name}"
        )

    async def close(self) -> None:
        """Close Redis connection."""
        if self._redis:
            await self._redis.close()
            self._redis = None
            logger.info(
                f"Redis connection closed for stream "
                f"{self._stream_config.stream_name if self._stream_config else 'unknown'}"
            )

    async def _reconnect(self) -> None:
        """Re-establish Redis connection after a connection failure."""
        try:
            if self._redis:
                await self._redis.close()
        except Exception:
            pass  # Best effort close

        self._redis = redis.from_url(
            self._redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=self._socket_connect_timeout,
            socket_timeout=self._socket_timeout,
        )

        # Re-create consumer group idempotently
        if self._stream_config:
            try:
                await self._redis.xgroup_create(
                    name=self._stream_config.stream_name,
                    groupname=self._stream_config.consumer_group,
                    id="0",
                    mkstream=True,
                )
            except redis.ResponseError as e:
                if "BUSYGROUP" not in str(e):
                    raise

        logger.info(f"Reconnected to Redis, consumer={self._consumer_name}")

    async def __aenter__(self) -> "BaseRedisQueue[T]":
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.close()

    @property
    def redis(self) -> redis.Redis:
        """Get Redis client, raising if not connected."""
        if self._redis is None:
            raise RuntimeError("Not connected to Redis. Call connect() first.")
        return self._redis

    @property
    def stream_config(self) -> StreamConfig:
        """Get stream configuration, raising if not connected."""
        if self._stream_config is None:
            raise RuntimeError("Not connected. Call connect() first.")
        return self._stream_config

    async def consume(
        self,
        count: int = 10,
        block_ms: int = 5000,
    ) -> AsyncIterator[T]:
        """
        Consume messages from the queue.

        Uses XAUTOCLAIM to reclaim idle pending messages (on start, after a
        reconnect, and then every ``reclaim_interval_seconds``), and reads new
        messages with XREADGROUP. This ensures:
        1. Messages orphaned by crashed workers are recovered
        2. Messages exceeding max delivery attempts go to DLQ
        3. New messages are processed after pending recovery

        Args:
            count: Maximum number of messages to fetch per iteration
            block_ms: How long to block waiting for new messages (milliseconds)

        Yields:
            Job objects of type T with message_id for acknowledgment
        """
        if self._consumer_name is None:
            raise RuntimeError("Not connected. Call connect() first.")

        backoff = ExponentialBackoff(
            base_delay=self._queue_config.backoff_base_delay,
            max_delay=self._queue_config.backoff_max_delay,
        )
        last_reclaim: float | None = None

        while True:
            try:
                # Step 1: Reclaim idle pending messages FIRST (fairness + recovery).
                # Messages only become reclaimable after idle_timeout_ms, so
                # running XAUTOCLAIM before every read just costs a round trip.
                if self._reclaim_due(last_reclaim):
                    last_reclaim = time.monotonic()
                    async for job in self._reclaim_pending(count):
                        yield job

                # Step 2: Read new messages (existing behavior)
                messages = await self.redis.xreadgroup(
                    groupname=self.stream_config.consumer_group,
                    consumername=self._consumer_name,
                    streams={self.stream_config.stream_name: ">"},
                    count=count,
                    # The reply is read under socket_timeout; a BLOCK that long turns an
                    # idle poll into redis.TimeoutError. Half leaves the server room to answer.
                    block=min(block_ms, int(self._socket_timeout * 500)),
                )

                # Successful read — reset backoff
                backoff.reset()

                if not messages:
                    # No messages within block time, continue waiting
                    continue

                # messages is a list of [stream_name, [(id, fields), ...]]
                for _stream_name, msg_list in messages:
                    for msg_id, fields in msg_list:
                        try:
                            job = self._parse_job(msg_id, fields)
                            # New messages have retry_count = 0
                            self._set_job_retry_count(job, 0)

                            # Attach trace context from message for consumer
                            token = None
                            otel_context = None
                            if is_tracing_enabled():
                                parent_ctx = extract_trace_context(fields)
                                if parent_ctx is not None:
                                    from opentelemetry import context as otel_context

                                    token = otel_context.attach(parent_ctx)

                            try:
                                yield job
                            finally:
                                if token is not None and otel_context is not None:
                                    otel_context.detach(token)
                        except Exception as e:
                            logger.error(f"Failed to parse message {msg_id}: {e}")
                            # Move to DLQ and acknowledge original
                            await self._move_to_dlq(msg_id, fields, str(e))
                            await self.ack(msg_id)

            except asyncio.CancelledError:
                logger.info("Consumer cancelled, stopping gracefully")
                break
            except redis.ConnectionError as e:
                delay = backoff.next_delay()
                logger.warning(f"Redis connection lost, reconnecting in {delay:.1f}s: {e}")
                await asyncio.sleep(delay)
                await self._reconnect()
                last_reclaim = None
            except Exception as e:
                delay = backoff.next_delay()
                logger.error(f"Error consuming messages, retrying in {delay:.1f}s: {e}")
                await asyncio.sleep(delay)

    async def consume_batches(
        self,
        batch_size: int = 32,
        batch_timeout: float = 5.0,
        block_ms: int = 5000,
    ) -> AsyncIterator[list[T]]:
        """
        Consume messages as batches of up to ``batch_size`` jobs.

        A partial batch is yielded ``batch_timeout`` seconds after its first
        job arrived even if the stream goes quiet: XREADGROUP only blocks for
        the time left on that deadline. (A worker that buffers jobs from
        ``consume()`` can only flush when another message arrives.)

        Reclaim, DLQ and reconnect behave as in ``consume()``. Every yielded
        job is pending in Redis until the caller acks it, so jobs buffered
        across a dropped connection are still delivered at least once.

        Args:
            batch_size: Maximum jobs per batch
            batch_timeout: Seconds a partial batch may wait before it is yielded
            block_ms: How long to block for new messages while no batch is open

        Yields:
            Non-empty lists of job objects of type T
        """
        if self._consumer_name is None:
            raise RuntimeError("Not connected. Call connect() first.")

        backoff = ExponentialBackoff(
            base_delay=self._queue_config.backoff_base_delay,
            max_delay=self._queue_config.backoff_max_delay,
        )
        last_reclaim: float | None = None
        batch: list[T] = []
        deadline = 0.0
        # ponytail: a batch runs under its last job's trace context, as the old
        # consume()-and-buffer loops did; span links if every parent must show.
        trace_ctx = None

        while True:
            try:
                if batch and (len(batch) >= batch_size or time.monotonic() >= deadline):
                    ready, batch = batch, []
                    token = None
                    if trace_ctx is not None:
                        from opentelemetry import context as otel_context

                        token = otel_context.attach(trace_ctx)
                    trace_ctx = None
                    try:
                        yield ready
                    finally:
                        if token is not None:
                            otel_context.detach(token)

                if self._reclaim_due(last_reclaim):
                    last_reclaim = time.monotonic()
                    async for job in self._reclaim_pending(batch_size - len(batch)):
                        if any(j.message_id == job.message_id for j in batch):  # type: ignore[attr-defined]
                            continue  # still in this batch: idle past the timeout mid-reconnect
                        if not batch:
                            deadline = time.monotonic() + batch_timeout
                        batch.append(job)
                        if is_tracing_enabled():  # _reclaim_pending attached its context
                            from opentelemetry import context as otel_context

                            trace_ctx = otel_context.get_current()
                    if len(batch) >= batch_size:
                        continue

                # As in consume(): the reply is read under socket_timeout, so a
                # BLOCK that long would turn an idle poll into redis.TimeoutError.
                block = min(block_ms, int(self._socket_timeout * 500))
                if batch:
                    block = min(block, max(1, int((deadline - time.monotonic()) * 1000)))
                messages = await self.redis.xreadgroup(
                    groupname=self.stream_config.consumer_group,
                    consumername=self._consumer_name,
                    streams={self.stream_config.stream_name: ">"},
                    count=batch_size - len(batch),
                    block=block,
                )
                backoff.reset()

                for _stream_name, msg_list in messages or []:
                    for msg_id, fields in msg_list:
                        try:
                            job = self._parse_job(msg_id, fields)
                        except Exception as e:
                            logger.error(f"Failed to parse message {msg_id}: {e}")
                            await self._move_to_dlq(msg_id, fields, str(e))
                            await self.ack(msg_id)
                            continue
                        self._set_job_retry_count(job, 0)
                        if not batch:
                            deadline = time.monotonic() + batch_timeout
                        batch.append(job)
                        if is_tracing_enabled():
                            trace_ctx = extract_trace_context(fields)

            except asyncio.CancelledError:
                logger.info("Consumer cancelled, stopping gracefully")
                break
            except redis.ConnectionError as e:
                delay = backoff.next_delay()
                logger.warning(f"Redis connection lost, reconnecting in {delay:.1f}s: {e}")
                await asyncio.sleep(delay)
                await self._reconnect()
                last_reclaim = None
            except Exception as e:
                delay = backoff.next_delay()
                logger.error(f"Error consuming messages, retrying in {delay:.1f}s: {e}")
                await asyncio.sleep(delay)

    def _reclaim_due(self, last_reclaim: float | None) -> bool:
        """True on the first pass, after a reconnect, and every reclaim interval."""
        if last_reclaim is None:
            return True
        return time.monotonic() - last_reclaim >= self._queue_config.reclaim_interval_seconds

    async def _reclaim_pending(self, count: int) -> AsyncIterator[T]:
        """
        Reclaim idle pending messages using XAUTOCLAIM.

        Claims messages that have been pending longer than idle_timeout_ms
        and either yields them for reprocessing or moves them to DLQ if
        they've exceeded max_delivery_attempts.

        Args:
            count: Maximum number of messages to reclaim

        Yields:
            Job objects of type T for messages that should be reprocessed
        """
        metrics = get_metrics()
        stream = self.stream_config.stream_name
        # Created at 0 on the first pass, so increase() sees the first loss too.
        trimmed = metrics.pending_deleted.labels(queue=stream)
        await self._record_lag()

        try:
            # XAUTOCLAIM returns: [next_start_id, [(msg_id, fields), ...], [deleted_ids]]
            result = await self.redis.xautoclaim(
                name=stream,
                groupname=self.stream_config.consumer_group,
                consumername=self._consumer_name,
                min_idle_time=self._queue_config.idle_timeout_ms,
                start_id="0-0",
                count=count,
            )

            if not result:
                return

            # Redis 7+ lists pending entries whose stream entry is gone: MAXLEN trimmed
            # them before an ack. XAUTOCLAIM drops them from the PEL, so they are lost.
            deleted_ids = result[2] if len(result) > 2 else []
            if deleted_ids:
                trimmed.inc(len(deleted_ids))
                logger.warning(
                    f"{len(deleted_ids)} pending messages in {stream} were trimmed by MAXLEN "
                    f"before they were acked and are lost (first: {deleted_ids[0]})"
                )

            if not result[1]:
                return

            claimed_messages = result[1]  # List of (msg_id, fields)

            if claimed_messages:
                logger.info(
                    f"Reclaimed {len(claimed_messages)} pending messages "
                    f"from {self.stream_config.stream_name}"
                )

            # Get delivery counts for all claimed messages
            delivery_counts = await self._get_delivery_counts(
                [msg_id for msg_id, _ in claimed_messages]
            )

            for msg_id, fields in claimed_messages:
                delivery_count = delivery_counts.get(msg_id, 1)

                # Check if message has exceeded max delivery attempts
                if delivery_count > self._queue_config.max_delivery_attempts:
                    logger.warning(
                        f"Message {msg_id} exceeded max delivery attempts "
                        f"({delivery_count}/{self._queue_config.max_delivery_attempts}), "
                        f"moving to DLQ"
                    )
                    await self._move_to_dlq(msg_id, fields, "max_retries_exceeded")
                    await self.ack(msg_id)

                    # Record metric
                    metrics.dlq_max_retries.labels(queue=self.stream_config.stream_name).inc()
                    continue

                try:
                    job = self._parse_job(msg_id, fields)
                    # Set retry_count = delivery_count - 1 (current delivery doesn't count)
                    self._set_job_retry_count(job, delivery_count - 1)

                    # Record reclaim metric
                    metrics.pending_reclaimed.labels(queue=self.stream_config.stream_name).inc()

                    # Attach trace context from reclaimed message
                    token = None
                    otel_context = None
                    if is_tracing_enabled():
                        parent_ctx = extract_trace_context(fields)
                        if parent_ctx is not None:
                            from opentelemetry import context as otel_context

                            token = otel_context.attach(parent_ctx)

                    try:
                        yield job
                    finally:
                        if token is not None and otel_context is not None:
                            otel_context.detach(token)
                except Exception as e:
                    logger.error(f"Failed to parse reclaimed message {msg_id}: {e}")
                    await self._move_to_dlq(msg_id, fields, str(e))
                    await self.ack(msg_id)

        except redis.ResponseError as e:
            # XAUTOCLAIM requires Redis 6.2+
            if "unknown command" in str(e).lower():
                logger.warning(
                    "XAUTOCLAIM not available (requires Redis 6.2+), skipping pending reclaim"
                )
            else:
                logger.error(f"Error reclaiming pending messages: {e}")
        except Exception as e:
            logger.error(f"Error reclaiming pending messages: {e}")

    async def _record_lag(self) -> None:
        """Export the group's undelivered backlog as a fraction of the stream's MAXLEN.

        At 1.0, trimming drops entries no consumer has seen. Those leave no trace:
        not in the PEL, not in XAUTOCLAIM's deleted ids, not in ``lag`` afterwards.
        """
        stream = self.stream_config.stream_name
        try:
            groups = await self.redis.xinfo_groups(stream)
        except Exception as e:
            logger.debug(f"Reading consumer group lag of {stream} failed: {e}")
            return
        for group in groups:
            # lag is absent before Redis 7 and None when Redis can't compute it.
            if group["name"] == self.stream_config.consumer_group and group.get("lag") is not None:
                get_metrics().queue_lag_fraction.labels(queue=stream).set(
                    group["lag"] / self.stream_config.max_stream_length
                )

    async def _get_delivery_counts(self, message_ids: list[str]) -> dict[str, int]:
        """
        Get delivery counts for a list of message IDs.

        Uses XPENDING with range to get detailed info including delivery count.

        Args:
            message_ids: List of message IDs to check

        Returns:
            Dict mapping message_id to delivery count
        """
        if not message_ids:
            return {}

        try:
            # XPENDING with range returns detailed info
            # Format: [[msg_id, consumer, idle_time, delivery_count], ...]
            pending_info = await self.redis.xpending_range(
                name=self.stream_config.stream_name,
                groupname=self.stream_config.consumer_group,
                min="-",
                max="+",
                count=len(message_ids) * 2,  # Get extra in case of gaps
            )

            delivery_counts = {}
            for info in pending_info:
                msg_id = info["message_id"]
                if msg_id in message_ids:
                    delivery_counts[msg_id] = info["times_delivered"]

            return delivery_counts

        except Exception as e:
            logger.error(f"Error getting delivery counts: {e}")
            # Return default count of 1 for all messages
            return dict.fromkeys(message_ids, 1)

    async def ack(self, message_id: str) -> None:
        """
        Acknowledge successful processing of a message.

        Args:
            message_id: The message ID to acknowledge
        """
        await self.redis.xack(
            self.stream_config.stream_name,
            self.stream_config.consumer_group,
            message_id,
        )
        logger.debug(f"Acknowledged message {message_id}")

    async def ack_batch(self, message_ids: list[str]) -> None:
        """Acknowledge several messages with one variadic XACK.

        If the connection dropped, reconnect and send the same XACK once more
        (acking is idempotent), so a lost connection doesn't turn the whole
        batch into redeliveries. A second failure raises; the messages stay
        pending and are reclaimed, as before.
        """
        if not message_ids:
            return
        args = (self.stream_config.stream_name, self.stream_config.consumer_group, *message_ids)
        try:
            await self.redis.xack(*args)
        except redis.ConnectionError as e:
            logger.warning(f"XACK of {len(message_ids)} messages lost its connection: {e}")
            await self._reconnect()
            await self.redis.xack(*args)

    async def nack(
        self,
        message_id: str,
        error: str | None = None,
    ) -> None:
        """
        Negative acknowledgment - move message to dead letter queue.

        Args:
            message_id: The message ID that failed
            error: Optional error message for debugging
        """
        # Get the original message data
        messages = await self.redis.xrange(
            self.stream_config.stream_name,
            min=message_id,
            max=message_id,
        )

        if messages:
            _, fields = messages[0]
            await self._move_to_dlq(message_id, fields, error)

        # Acknowledge to remove from pending
        await self.ack(message_id)

    async def _move_to_dlq(
        self,
        original_id: str,
        fields: dict[str, str],
        error: str | None,
    ) -> None:
        """Move a failed message to the dead letter queue."""
        dlq_fields = {
            **fields,
            "original_id": original_id,
            "error": error or "unknown",
            "failed_at": str(time.time()),
        }

        await self.redis.xadd(
            self.stream_config.dlq_stream_name,
            dlq_fields,
            maxlen=10000,  # Keep last 10k failed messages
        )
        logger.warning(f"Moved message {original_id} to DLQ: {error}")

    def _trace_fields(self) -> dict[str, str]:
        """
        Return trace context fields to include in XADD messages.

        Returns an empty dict when tracing is disabled or no active span.
        Queues should merge these into their publish fields:
            fields = {"data": ..., **self._trace_fields()}
        """
        if not is_tracing_enabled():
            return {}
        return inject_trace_context()

    async def get_pending_count(self) -> int:
        """Get count of pending (unacknowledged) messages."""
        try:
            info = await self.redis.xpending(
                self.stream_config.stream_name,
                self.stream_config.consumer_group,
            )
            return info["pending"] if info else 0
        except Exception:
            return 0

    async def get_stream_length(self) -> int:
        """Get total number of messages in the stream."""
        return await self.redis.xlen(self.stream_config.stream_name)

    async def health_check(self) -> bool:
        """Check if Redis connection is healthy."""
        try:
            await self.redis.ping()
            return True
        except Exception:
            return False
