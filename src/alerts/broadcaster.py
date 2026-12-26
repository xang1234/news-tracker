"""WebSocket alert broadcaster using Redis pub/sub for fan-out.

Subscribes to the ``alerts:broadcast`` Redis channel and pushes matching
alerts to connected WebSocket clients based on their filter preferences.
Each API server process runs its own subscriber, so this scales across
multiple uvicorn workers.

Pattern: Background subscriber task + per-client filter matching.
"""

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from starlette.websockets import WebSocket

from src.alerts.schemas import Alert

logger = logging.getLogger(__name__)

CHANNEL_NAME = "alerts:broadcast"


@dataclass
class ClientConnection:
    """A connected WebSocket client with optional filter preferences."""

    ws: WebSocket
    severity: str | None = None
    theme_id: str | None = None
    connected_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    # Alerts and heartbeats come from two tasks, and the websockets server allows
    # one pending drain per connection (a second one fails an assertion), so sends
    # to one client take turns.
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)


class AlertBroadcaster:
    """Manages WebSocket connections and Redis pub/sub subscription.

    Lifecycle:
        1. ``start(redis_client)`` — subscribe to Redis channel, spawn listener
        2. ``connect(ws, ...)`` / ``disconnect(ws)`` — manage clients
        3. ``stop()`` — cancel background tasks, close pub/sub
    """

    def __init__(
        self,
        max_connections: int = 100,
        heartbeat_interval: int = 30,
        send_timeout: float = 2.0,
    ) -> None:
        self._max_connections = max_connections
        self._heartbeat_interval = heartbeat_interval
        self._send_timeout = send_timeout
        self._clients: dict[WebSocket, ClientConnection] = {}
        self._closing: set[asyncio.Task] = set()
        self._subscriber_task: asyncio.Task | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._pubsub: Any | None = None
        self._running = False

    @property
    def active_connections(self) -> int:
        """Number of currently connected WebSocket clients."""
        return len(self._clients)

    def connect(
        self,
        ws: WebSocket,
        severity: str | None = None,
        theme_id: str | None = None,
    ) -> bool:
        """Register a new WebSocket client.

        Args:
            ws: WebSocket connection.
            severity: Optional severity filter (only receive matching alerts).
            theme_id: Optional theme_id filter.

        Returns:
            True if registered, False if max connections reached.
        """
        if len(self._clients) >= self._max_connections:
            return False

        self._clients[ws] = ClientConnection(
            ws=ws,
            severity=severity,
            theme_id=theme_id,
        )
        logger.info(
            "WebSocket client connected (total=%d, severity=%s, theme_id=%s)",
            len(self._clients),
            severity,
            theme_id,
        )
        return True

    def disconnect(self, ws: WebSocket) -> None:
        """Remove a WebSocket client."""
        removed = self._clients.pop(ws, None)
        if removed:
            logger.info(
                "WebSocket client disconnected (total=%d)",
                len(self._clients),
            )

    async def start(self, redis_client: Any) -> None:
        """Start the Redis subscriber and heartbeat background tasks.

        Args:
            redis_client: An async Redis client instance.
        """
        if self._running:
            return

        self._running = True

        try:
            self._pubsub = redis_client.pubsub()
            await self._pubsub.subscribe(CHANNEL_NAME)
            self._subscriber_task = asyncio.create_task(
                self._listen(),
                name="alert-broadcaster-listener",
            )
            self._heartbeat_task = asyncio.create_task(
                self._send_heartbeats(),
                name="alert-broadcaster-heartbeat",
            )
            logger.info(
                "AlertBroadcaster started (channel=%s, heartbeat=%ds)",
                CHANNEL_NAME,
                self._heartbeat_interval,
            )
        except Exception as e:
            self._running = False
            pubsub = self._pubsub
            self._pubsub = None
            if pubsub is not None:
                with contextlib.suppress(Exception):
                    await pubsub.close()
            logger.error("Failed to start AlertBroadcaster: %s", e)

    async def stop(self) -> None:
        """Stop the subscriber and heartbeat tasks, close pub/sub."""
        self._running = False

        if self._subscriber_task is not None:
            self._subscriber_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._subscriber_task
            self._subscriber_task = None

        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._heartbeat_task
            self._heartbeat_task = None

        if self._pubsub is not None:
            try:
                await self._pubsub.unsubscribe(CHANNEL_NAME)
                await self._pubsub.close()
            except Exception as e:
                logger.warning("Error closing pub/sub: %s", e)
            self._pubsub = None

        self._clients.clear()
        for task in list(self._closing):
            task.cancel()
        logger.info("AlertBroadcaster stopped")

    @staticmethod
    async def publish(redis_client: Any, alert: Alert) -> bool:
        """Publish an alert to the Redis broadcast channel.

        Args:
            redis_client: An async Redis client.
            alert: Alert to broadcast.

        Returns:
            True if published successfully.
        """
        try:
            payload = json.dumps(
                {
                    "type": "alert",
                    "data": alert.to_dict(),
                }
            )
            await redis_client.publish(CHANNEL_NAME, payload)
            return True
        except Exception as e:
            logger.warning("Failed to publish alert to broadcast channel: %s", e)
            return False

    @staticmethod
    async def publish_batch(redis_client: Any, alerts: list[Alert]) -> bool:
        """Publish alerts to the broadcast channel in one pipeline.

        Returns:
            True if published successfully.
        """
        if not alerts:
            return True
        try:
            pipe = redis_client.pipeline(transaction=False)
            for alert in alerts:
                pipe.publish(CHANNEL_NAME, json.dumps({"type": "alert", "data": alert.to_dict()}))
            await pipe.execute()
            return True
        except Exception as e:
            logger.warning("Failed to publish %d alerts to broadcast channel: %s", len(alerts), e)
            return False

    async def _listen(self) -> None:
        """Background task: read messages from Redis pub/sub and dispatch."""
        try:
            while self._running:
                try:
                    message = await self._pubsub.get_message(
                        ignore_subscribe_messages=True,
                        timeout=1.0,
                    )
                    if message is not None and message["type"] == "message":
                        await self._dispatch_message(message["data"])
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.warning("Error reading pub/sub message: %s", e)
                    await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            pass

    async def _dispatch_message(self, raw_data: str | bytes) -> None:
        """Parse a pub/sub message and send to matching clients."""
        try:
            if isinstance(raw_data, bytes):
                raw_data = raw_data.decode("utf-8")
            payload = json.loads(raw_data)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.warning("Invalid broadcast message: %s", e)
            return

        alert_data = payload.get("data", {})
        alert_severity = alert_data.get("severity")
        alert_theme_id = alert_data.get("theme_id")

        targets = [
            ws
            for ws, client in self._clients.items()
            if self._matches_filters(client, alert_severity, alert_theme_id)
        ]
        if targets:
            await self._fan_out(targets, json.dumps(payload))

    async def _fan_out(self, targets: list[WebSocket], message: str) -> None:
        """Send one frame to all targets at once.

        Each send gets ``send_timeout`` seconds, so a client that stops reading
        delays healthy clients (and the pub/sub listener) by at most twice that:
        its own send plus a heartbeat send to the same client that went first.
        A client whose send times out is evicted and its socket closed; one
        whose send fails is disconnected, as before.
        """
        outcomes = await asyncio.gather(*(self._send(ws, message) for ws in targets))
        for ws, outcome in zip(targets, outcomes, strict=True):
            if isinstance(outcome, TimeoutError):
                self._evict(ws)
            elif outcome is not None:
                self.disconnect(ws)

    async def _send(self, ws: WebSocket, message: str) -> Exception | None:
        """Send one frame; the error, if any, instead of raising it."""
        client = self._clients.get(ws)
        if client is None:
            return None
        async with client.send_lock:  # the timeout below excludes this wait
            if ws not in self._clients:  # evicted while waiting
                return None
            try:
                await asyncio.wait_for(ws.send_text(message), timeout=self._send_timeout)
            except TimeoutError as e:
                logger.warning("WebSocket send exceeded %.1fs; evicting client", self._send_timeout)
                return e
            except Exception as e:
                return e
        return None

    def _evict(self, ws: WebSocket) -> None:
        """Drop a client and close its socket in the background.

        The client stopped reading, so the socket is closed rather than left
        open but silent.
        """
        client = self._clients.get(ws)
        if client is None:
            return
        self.disconnect(ws)
        task = asyncio.create_task(self._close_quietly(ws, client.send_lock))
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    async def _close_quietly(self, ws: WebSocket, send_lock: asyncio.Lock) -> None:
        with contextlib.suppress(Exception):
            async with send_lock:
                await asyncio.wait_for(
                    ws.close(code=1008, reason="Client too slow"),
                    timeout=self._send_timeout,
                )

    @staticmethod
    def _matches_filters(
        client: ClientConnection,
        alert_severity: str | None,
        alert_theme_id: str | None,
    ) -> bool:
        """Check if an alert matches a client's filter preferences.

        Args:
            client: Connected client with optional filters.
            alert_severity: Severity of the incoming alert.
            alert_theme_id: Theme ID of the incoming alert.

        Returns:
            True if the alert should be sent to this client.
        """
        if client.severity and client.severity != alert_severity:
            return False
        return not (client.theme_id and client.theme_id != alert_theme_id)

    async def _send_heartbeats(self) -> None:
        """Background task: send periodic heartbeat pings to all clients."""
        try:
            while self._running:
                await asyncio.sleep(self._heartbeat_interval)
                if not self._clients:
                    continue

                heartbeat = json.dumps(
                    {
                        "type": "heartbeat",
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )
                await self._fan_out(list(self._clients), heartbeat)
        except asyncio.CancelledError:
            pass
