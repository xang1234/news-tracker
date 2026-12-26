"""Tests for AlertBroadcaster — connection management, filtering, and publish."""

import asyncio
import json
import random
import time
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from src.alerts.broadcaster import CHANNEL_NAME, AlertBroadcaster, ClientConnection
from src.alerts.schemas import Alert


def _make_alert(
    alert_id: str = "alert_001",
    theme_id: str = "theme_abc",
    severity: str = "warning",
) -> Alert:
    return Alert(
        alert_id=alert_id,
        theme_id=theme_id,
        trigger_type="volume_surge",
        severity=severity,
        title="Volume surge detected",
        message="Theme volume z-score exceeds threshold",
        created_at=datetime(2026, 2, 7, 10, 0, 0, tzinfo=UTC),
    )


def _mock_ws(state="connected"):
    """Create a mock WebSocket."""
    ws = AsyncMock()
    ws.send_text = AsyncMock()
    return ws


# ── Connection Management ────────────────────────────────


class TestConnectionManagement:
    """Test connect/disconnect and max connections."""

    def test_connect_registers_client(self):
        broadcaster = AlertBroadcaster(max_connections=10)
        ws = _mock_ws()

        result = broadcaster.connect(ws, severity="critical")

        assert result is True
        assert broadcaster.active_connections == 1

    def test_connect_with_filters(self):
        broadcaster = AlertBroadcaster(max_connections=10)
        ws = _mock_ws()

        broadcaster.connect(ws, severity="warning", theme_id="theme_xyz")

        assert broadcaster.active_connections == 1
        client = broadcaster._clients[ws]
        assert client.severity == "warning"
        assert client.theme_id == "theme_xyz"

    def test_connect_no_filters(self):
        broadcaster = AlertBroadcaster(max_connections=10)
        ws = _mock_ws()

        broadcaster.connect(ws)

        client = broadcaster._clients[ws]
        assert client.severity is None
        assert client.theme_id is None

    def test_disconnect_removes_client(self):
        broadcaster = AlertBroadcaster(max_connections=10)
        ws = _mock_ws()
        broadcaster.connect(ws)

        broadcaster.disconnect(ws)

        assert broadcaster.active_connections == 0

    def test_disconnect_idempotent(self):
        broadcaster = AlertBroadcaster(max_connections=10)
        ws = _mock_ws()

        # Disconnect without connect — should not raise
        broadcaster.disconnect(ws)
        assert broadcaster.active_connections == 0

    def test_max_connections_rejected(self):
        broadcaster = AlertBroadcaster(max_connections=2)
        ws1, ws2, ws3 = _mock_ws(), _mock_ws(), _mock_ws()

        assert broadcaster.connect(ws1) is True
        assert broadcaster.connect(ws2) is True
        assert broadcaster.connect(ws3) is False
        assert broadcaster.active_connections == 2

    def test_disconnect_frees_slot(self):
        broadcaster = AlertBroadcaster(max_connections=1)
        ws1, ws2 = _mock_ws(), _mock_ws()

        broadcaster.connect(ws1)
        broadcaster.disconnect(ws1)

        assert broadcaster.connect(ws2) is True
        assert broadcaster.active_connections == 1


# ── Filter Matching ──────────────────────────────────────


class TestFilterMatching:
    """Test _matches_filters static method."""

    def test_no_filters_matches_everything(self):
        client = ClientConnection(ws=_mock_ws())
        assert AlertBroadcaster._matches_filters(client, "warning", "theme_abc") is True

    def test_severity_filter_matches(self):
        client = ClientConnection(ws=_mock_ws(), severity="critical")
        assert AlertBroadcaster._matches_filters(client, "critical", "theme_abc") is True

    def test_severity_filter_rejects(self):
        client = ClientConnection(ws=_mock_ws(), severity="critical")
        assert AlertBroadcaster._matches_filters(client, "warning", "theme_abc") is False

    def test_theme_id_filter_matches(self):
        client = ClientConnection(ws=_mock_ws(), theme_id="theme_abc")
        assert AlertBroadcaster._matches_filters(client, "warning", "theme_abc") is True

    def test_theme_id_filter_rejects(self):
        client = ClientConnection(ws=_mock_ws(), theme_id="theme_abc")
        assert AlertBroadcaster._matches_filters(client, "warning", "theme_xyz") is False

    def test_both_filters_match(self):
        client = ClientConnection(ws=_mock_ws(), severity="critical", theme_id="theme_abc")
        assert AlertBroadcaster._matches_filters(client, "critical", "theme_abc") is True

    def test_both_filters_severity_rejects(self):
        client = ClientConnection(ws=_mock_ws(), severity="critical", theme_id="theme_abc")
        assert AlertBroadcaster._matches_filters(client, "warning", "theme_abc") is False

    def test_both_filters_theme_rejects(self):
        client = ClientConnection(ws=_mock_ws(), severity="critical", theme_id="theme_abc")
        assert AlertBroadcaster._matches_filters(client, "critical", "theme_xyz") is False


# ── Publish ──────────────────────────────────────────────


class TestPublish:
    """Test static publish method."""

    @pytest.mark.asyncio
    async def test_publish_sends_json(self):
        mock_redis = AsyncMock()
        alert = _make_alert()

        result = await AlertBroadcaster.publish(mock_redis, alert)

        assert result is True
        mock_redis.publish.assert_called_once()

        channel, payload = mock_redis.publish.call_args.args
        assert channel == CHANNEL_NAME
        parsed = json.loads(payload)
        assert parsed["type"] == "alert"
        assert parsed["data"]["alert_id"] == "alert_001"
        assert parsed["data"]["severity"] == "warning"

    @pytest.mark.asyncio
    async def test_publish_failure_returns_false(self):
        mock_redis = AsyncMock()
        mock_redis.publish.side_effect = ConnectionError("Redis down")
        alert = _make_alert()

        result = await AlertBroadcaster.publish(mock_redis, alert)

        assert result is False


# ── Dispatch Message ─────────────────────────────────────


class TestDispatchMessage:
    """Test _dispatch_message internal method."""

    @pytest.mark.asyncio
    async def test_sends_to_matching_client(self):
        broadcaster = AlertBroadcaster()
        ws = _mock_ws()
        broadcaster.connect(ws)

        payload = json.dumps(
            {
                "type": "alert",
                "data": {"severity": "warning", "theme_id": "t1"},
            }
        )
        await broadcaster._dispatch_message(payload)

        ws.send_text.assert_called_once()
        sent = json.loads(ws.send_text.call_args.args[0])
        assert sent["type"] == "alert"

    @pytest.mark.asyncio
    async def test_filters_non_matching_client(self):
        broadcaster = AlertBroadcaster()
        ws = _mock_ws()
        broadcaster.connect(ws, severity="critical")

        payload = json.dumps(
            {
                "type": "alert",
                "data": {"severity": "info", "theme_id": "t1"},
            }
        )
        await broadcaster._dispatch_message(payload)

        ws.send_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_disconnects_failed_client(self):
        broadcaster = AlertBroadcaster()
        ws = _mock_ws()
        ws.send_text.side_effect = RuntimeError("Connection lost")
        broadcaster.connect(ws)

        payload = json.dumps(
            {
                "type": "alert",
                "data": {"severity": "warning", "theme_id": "t1"},
            }
        )
        await broadcaster._dispatch_message(payload)

        assert broadcaster.active_connections == 0

    @pytest.mark.asyncio
    async def test_handles_bytes_payload(self):
        broadcaster = AlertBroadcaster()
        ws = _mock_ws()
        broadcaster.connect(ws)

        payload = json.dumps(
            {
                "type": "alert",
                "data": {"severity": "warning", "theme_id": "t1"},
            }
        ).encode("utf-8")
        await broadcaster._dispatch_message(payload)

        ws.send_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_handles_invalid_json(self):
        broadcaster = AlertBroadcaster()
        ws = _mock_ws()
        broadcaster.connect(ws)

        await broadcaster._dispatch_message("not-json{{{")

        ws.send_text.assert_not_called()
        assert broadcaster.active_connections == 1  # Client not disconnected

    @pytest.mark.asyncio
    async def test_multi_client_selective_delivery(self):
        broadcaster = AlertBroadcaster()
        ws_critical = _mock_ws()
        ws_warning = _mock_ws()
        ws_all = _mock_ws()

        broadcaster.connect(ws_critical, severity="critical")
        broadcaster.connect(ws_warning, severity="warning")
        broadcaster.connect(ws_all)

        payload = json.dumps(
            {
                "type": "alert",
                "data": {"severity": "warning", "theme_id": "t1"},
            }
        )
        await broadcaster._dispatch_message(payload)

        ws_critical.send_text.assert_not_called()
        ws_warning.send_text.assert_called_once()
        ws_all.send_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_stalled_client_evicted_without_blocking_healthy_clients(self):
        broadcaster = AlertBroadcaster(max_connections=50, send_timeout=0.1)
        healthy_received_at: list[float] = []

        class StalledWS:
            async def send_text(self, text: str) -> None:
                await asyncio.sleep(2.0)

        class FastWS:
            async def send_text(self, text: str) -> None:
                healthy_received_at.append(time.perf_counter())

        stalled = StalledWS()
        healthy = [FastWS() for _ in range(10)]
        broadcaster.connect(stalled)  # type: ignore[arg-type]
        for ws in healthy:
            broadcaster.connect(ws)  # type: ignore[arg-type]

        payload = json.dumps(
            {
                "type": "alert",
                "data": {"severity": "critical", "theme_id": "t1"},
            }
        )
        t0 = time.perf_counter()
        await broadcaster._dispatch_message(payload)

        assert len(healthy_received_at) == 10
        assert max(healthy_received_at) - t0 < 0.5  # stalled send sleeps 2s
        assert broadcaster.active_connections == 10
        assert stalled not in broadcaster._clients

    @pytest.mark.asyncio
    async def test_heartbeat_evicts_stalled_client(self):
        broadcaster = AlertBroadcaster(max_connections=10, send_timeout=0.05)

        class StalledWS:
            async def send_text(self, text: str) -> None:
                await asyncio.sleep(2.0)

        fast = _mock_ws()
        stalled = StalledWS()
        broadcaster.connect(stalled)  # type: ignore[arg-type]
        broadcaster.connect(fast)

        await broadcaster._fan_out(list(broadcaster._clients), '{"type":"heartbeat"}')

        fast.send_text.assert_awaited_once()
        assert broadcaster.active_connections == 1
        assert stalled not in broadcaster._clients

    @pytest.mark.asyncio
    async def test_slow_client_under_timeout_keeps_every_message_in_order(self):
        broadcaster = AlertBroadcaster(max_connections=10, send_timeout=0.2)
        received: dict[str, list[str]] = {"slow": [], "fast": []}

        class WS:
            def __init__(self, name: str, max_delay: float) -> None:
                self.name, self.max_delay = name, max_delay

            async def send_text(self, text: str) -> None:
                await asyncio.sleep(random.uniform(0, self.max_delay))
                received[self.name].append(json.loads(text)["data"]["alert_id"])

        for ws in (WS("slow", 0.1), WS("fast", 0.0)):
            broadcaster.connect(ws)  # type: ignore[arg-type]

        ids = [f"a{i}" for i in range(20)]
        for alert_id in ids:
            message = {"type": "alert", "data": {"alert_id": alert_id, "severity": "critical"}}
            await broadcaster._dispatch_message(json.dumps(message))

        assert received == {"slow": ids, "fast": ids}
        assert broadcaster.active_connections == 2

    @pytest.mark.asyncio
    async def test_failing_client_is_disconnected_but_not_closed(self):
        broadcaster = AlertBroadcaster(max_connections=10)
        failing, healthy = _mock_ws(), _mock_ws()
        failing.send_text.side_effect = RuntimeError("connection reset")
        broadcaster.connect(failing)
        broadcaster.connect(healthy)

        await broadcaster._dispatch_message(json.dumps({"type": "alert", "data": {}}))
        await asyncio.sleep(0)

        assert broadcaster.active_connections == 1
        healthy.send_text.assert_awaited_once()
        failing.close.assert_not_called()

    @pytest.mark.asyncio
    async def test_alert_and_heartbeat_sends_to_one_client_take_turns(self):
        broadcaster = AlertBroadcaster(max_connections=10, send_timeout=1.0)
        received: list[str] = []

        class OneSendAtATimeWS:
            """Like the websockets server, which allows one pending drain per connection."""

            sending = False

            async def send_text(self, text: str) -> None:
                assert not self.sending, "overlapping sends"
                self.sending = True
                await asyncio.sleep(0.05)
                self.sending = False
                received.append(json.loads(text)["type"])

        ws = OneSendAtATimeWS()
        broadcaster.connect(ws)  # type: ignore[arg-type]
        await asyncio.gather(
            broadcaster._dispatch_message(json.dumps({"type": "alert", "data": {}})),
            broadcaster._fan_out([ws], json.dumps({"type": "heartbeat"})),  # type: ignore[list-item]
        )

        # Both arrive and the client stays: neither send timed out.
        assert sorted(received) == ["alert", "heartbeat"]
        assert broadcaster.active_connections == 1
