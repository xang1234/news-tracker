"""Tests for request/correlation ID middleware."""

import asyncio
import contextlib
import gzip
import re
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import WebSocket
from fastapi.responses import Response, StreamingResponse
from fastapi.testclient import TestClient

from src.api import concurrency
from src.api.app import create_app
from src.api.auth import verify_api_key
from src.api.dependencies import (
    get_database,
    get_embedding_service,
    get_keywords_service,
    get_pattern_extractor,
)
from src.config.settings import get_settings
from src.event_extraction.patterns import PatternExtractor
from src.keywords.service import KeywordsService

# UUID v4 regex pattern
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def _make_client():
    """Create a test client with minimal dependency overrides."""
    from unittest.mock import AsyncMock, MagicMock

    app = create_app()

    # Bypass auth
    app.dependency_overrides[verify_api_key] = lambda: "test-key"

    # Mock embedding service for /health
    mock_service = MagicMock()
    mock_service.is_model_initialized = MagicMock(return_value=False)
    mock_service.is_cache_available = AsyncMock(return_value=False)
    mock_service.get_stats = MagicMock(return_value={})
    app.dependency_overrides[get_embedding_service] = lambda: mock_service

    # Mock database for /health
    mock_db = AsyncMock()
    mock_db.health_check = AsyncMock(return_value=True)
    app.dependency_overrides[get_database] = lambda: mock_db

    return app


async def _max_loop_stall(request_coro) -> float:
    """Run ``request_coro`` while a 10ms ticker measures the longest event-loop stall."""
    done = asyncio.Event()
    worst = 0.0

    async def ticker() -> None:
        nonlocal worst
        last = time.perf_counter()
        while not done.is_set():
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            worst = max(worst, now - last)
            last = now

    tick = asyncio.create_task(ticker())
    try:
        return_value = await request_coro
    finally:
        done.set()
        await tick
    assert return_value.status_code == 200
    return worst


class TestCorrelationIdMiddleware:
    """Test X-Request-ID middleware behavior."""

    def test_generates_uuid_when_no_header(self):
        """Request without header gets a UUID v4 in response."""
        app = _make_client()
        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            request_id = resp.headers.get("X-Request-ID")
            assert request_id is not None
            assert UUID_RE.match(request_id), f"Expected UUID v4, got: {request_id}"

    def test_echoes_custom_request_id(self):
        """Request with X-Request-ID header echoes it back."""
        app = _make_client()
        with TestClient(app) as client:
            resp = client.get("/health", headers={"X-Request-ID": "custom-id-123"})
            assert resp.status_code == 200
            assert resp.headers.get("X-Request-ID") == "custom-id-123"

    def test_echoes_correlation_id(self):
        """Request with X-Correlation-ID header echoes it back as X-Request-ID."""
        app = _make_client()
        with TestClient(app) as client:
            resp = client.get("/health", headers={"X-Correlation-ID": "corr-456"})
            assert resp.status_code == 200
            assert resp.headers.get("X-Request-ID") == "corr-456"

    def test_request_id_takes_priority_over_correlation_id(self):
        """X-Request-ID takes priority over X-Correlation-ID."""
        app = _make_client()
        with TestClient(app) as client:
            resp = client.get(
                "/health",
                headers={
                    "X-Request-ID": "req-id",
                    "X-Correlation-ID": "corr-id",
                },
            )
            assert resp.status_code == 200
            assert resp.headers.get("X-Request-ID") == "req-id"

    def test_unhandled_error_is_answered_here_with_the_request_id(self):
        """An exception past this middleware reaches Starlette's ServerErrorMiddleware,
        which re-raises after sending its 500, and uvicorn then drops the keep-alive
        connection (seen as dropped requests right after a DB restart)."""
        app = _make_client()

        @app.get("/test-boom")
        async def boom():
            raise RuntimeError("connection was closed in the middle of operation")

        # raise_server_exceptions (the default): an exception leaving the app fails here.
        resp = TestClient(app).get("/test-boom", headers={"X-Request-ID": "req-500"})

        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error", "error_type": "internal"}
        assert resp.headers.get("X-Request-ID") == "req-500"

    async def test_cancelling_a_request_is_not_answered_as_a_500(self):
        app = _make_client()
        started = asyncio.Event()

        @app.get("/test-hang")
        async def hang():
            started.set()
            await asyncio.Event().wait()

        messages = [{"type": "http.request", "body": b"", "more_body": False}]

        async def receive():
            return messages.pop() if messages else await asyncio.Event().wait()

        sent = []

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/test-hang",
            "raw_path": b"/test-hang",
            "root_path": "",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 1),
            "server": ("testserver", 80),
        }
        request = asyncio.create_task(app(scope, receive, send))
        await started.wait()
        request.cancel()

        with pytest.raises(asyncio.CancelledError):
            await request
        assert sent == []


class TestGZipMiddleware:
    """Test GZip response compression for large JSON payloads."""

    def test_large_json_response_is_gzip_compressed(self):
        app = _make_client()

        @app.get("/_test_large_json")
        async def large_json():
            return {
                "items": [
                    {"id": i, "summary": "semiconductor supply chain " * 10} for i in range(50)
                ]
            }

        with TestClient(app) as client:
            resp = client.get("/_test_large_json", headers={"Accept-Encoding": "gzip"})
            assert resp.status_code == 200
            assert resp.headers.get("content-encoding") == "gzip"
            assert "accept-encoding" in resp.headers.get("vary", "").lower()
            assert len(resp.json()["items"]) == 50

    def test_small_json_response_not_gzip_compressed(self):
        app = _make_client()
        with TestClient(app) as client:
            resp = client.get("/", headers={"Accept-Encoding": "gzip"})
            assert resp.status_code == 200
            assert resp.headers.get("content-encoding") is None

    def test_gzip_keeps_request_id_and_identity_clients_get_the_same_body(self):
        app = _make_client()

        @app.get("/_test_large_json")
        async def large_json():
            return {"items": ["semiconductor supply chain " * 10 for _ in range(50)]}

        with TestClient(app) as client:
            gz = client.get(
                "/_test_large_json", headers={"Accept-Encoding": "gzip", "X-Request-ID": "rid-1"}
            )
            plain = client.get("/_test_large_json", headers={"Accept-Encoding": "identity"})

        assert gz.headers["content-encoding"] == "gzip"
        assert gz.headers["x-request-id"] == "rid-1"
        assert "content-encoding" not in plain.headers
        assert gz.content == plain.content  # decoded gzip == the uncompressed bytes

    def test_websocket_passes_through(self):
        app = _make_client()

        @app.websocket("/_test_ws")
        async def echo(ws: WebSocket):
            await ws.accept()
            await ws.send_text(await ws.receive_text())
            await ws.close()

        with (
            TestClient(app) as client,
            client.websocket_connect("/_test_ws", headers={"Accept-Encoding": "gzip"}) as ws,
        ):
            ws.send_text("x" * 2000)
            assert ws.receive_text() == "x" * 2000

    def test_event_stream_is_not_compressed(self):
        app = _make_client()

        @app.get("/_test_sse")
        async def sse():
            async def events():
                for i in range(20):
                    yield f"data: {'x' * 100} {i}\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        with TestClient(app) as client:
            resp = client.get("/_test_sse", headers={"Accept-Encoding": "gzip"})

        assert "content-encoding" not in resp.headers
        assert resp.text.count("data: ") == 20

    def test_already_encoded_body_is_not_compressed_again(self):
        body = gzip.compress(b'{"x": "' + b"y" * 2000 + b'"}')
        app = _make_client()

        @app.get("/_test_encoded")
        async def encoded():
            return Response(
                body, media_type="application/json", headers={"Content-Encoding": "gzip"}
            )

        with (
            TestClient(app) as client,
            client.stream("GET", "/_test_encoded", headers={"Accept-Encoding": "gzip"}) as resp,
        ):
            raw = b"".join(resp.iter_raw())

        assert resp.headers["content-encoding"] == "gzip"
        assert raw == body

    def test_timeout_504_is_unchanged(self, monkeypatch):
        monkeypatch.setattr(get_settings(), "request_timeout_seconds", 0.05)
        app = _make_client()

        @app.get("/_test_slow")
        async def slow():
            await asyncio.sleep(1)
            return {"items": ["x" * 1000]}

        with TestClient(app) as client:
            resp = client.get(
                "/_test_slow", headers={"Accept-Encoding": "gzip", "X-Request-ID": "rid-504"}
            )

        assert resp.status_code == 504
        assert resp.json() == {"detail": "Request timed out", "timeout_seconds": 0.05}
        assert resp.headers["x-request-id"] == "rid-504"
        assert "content-encoding" not in resp.headers


def test_api_has_no_streamed_responses():
    """GZip compresses streamed bodies without flushing each chunk, so a slow
    stream would reach clients late. Exclude such a route from GZip first."""
    api = Path(__file__).resolve().parents[2] / "src" / "api"
    pattern = re.compile(r"StreamingResponse|FileResponse|EventSourceResponse|text/event-stream")
    assert [str(p) for p in api.rglob("*.py") if pattern.search(p.read_text())] == []


@pytest.mark.asyncio
async def test_abandoned_offloads_hold_their_slot_until_the_thread_ends(monkeypatch):
    active = peak = 0
    counter = threading.Lock()
    call_locked = concurrency._call_locked

    def counting(fn):
        nonlocal active, peak
        with counter:
            active += 1
            peak = max(peak, active)
        try:
            return call_locked(fn)
        finally:
            with counter:
                active -= 1

    monkeypatch.setattr(concurrency, "_call_locked", counting)

    async def request():
        # Abandoned after 10ms, as TimeoutMiddleware cancels a slow request.
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(concurrency.run_blocking(lambda: time.sleep(0.05)), 0.01)

    callers = []
    for _ in range(12):
        callers.append(asyncio.create_task(request()))
        await asyncio.sleep(0.015)
    await asyncio.gather(*callers)

    slots = concurrency._slots[asyncio.get_running_loop()]
    for _ in range(concurrency._MAX_WAITING):  # wait for the abandoned threads
        await slots.acquire()
    for _ in range(concurrency._MAX_WAITING):
        slots.release()

    # Releasing on cancel instead would start a thread per request: 12 > 4.
    assert 1 <= peak <= concurrency._MAX_WAITING


class TestEventLoopNonBlocking:
    """Verify CPU/ML routes offload work off the asyncio event loop."""

    @pytest.mark.asyncio
    async def test_keywords_route_does_not_block_concurrent_requests(self):
        app = _make_client()

        class SlowKeywordsService(KeywordsService):
            async def extract_batch(self, texts: list[str]):
                time.sleep(0.25)  # CPU-bound body that never awaits, like spaCy/TextRank
                return [[] for _ in texts]

        app.dependency_overrides[get_keywords_service] = lambda: SlowKeywordsService()

        transport = httpx.ASGITransport(app=app)
        with patch("src.api.routes.keywords_route._get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                keywords_enabled=True,
                rate_limit_default="1000/minute",
            )
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                stall = await _max_loop_stall(
                    client.post("/keywords", json={"texts": ["TSMC CoWoS HBM3E"], "top_n": 5})
                )

        # On the loop the 250ms extraction would freeze every other request.
        assert stall < 0.1

    @pytest.mark.asyncio
    async def test_events_extract_route_does_not_block_concurrent_requests(self):
        app = _make_client()

        class SlowExtractor(PatternExtractor):
            def extract(self, doc):
                time.sleep(0.25)
                return []

        app.dependency_overrides[get_pattern_extractor] = lambda: SlowExtractor()

        transport = httpx.ASGITransport(app=app)
        with patch("src.api.routes.events_extract._get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                events_enabled=True,
                rate_limit_default="1000/minute",
            )
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                stall = await _max_loop_stall(
                    client.post("/events/extract", json={"text": "TSMC is expanding fab capacity"})
                )

        assert stall < 0.1

    @pytest.mark.asyncio
    async def test_concurrent_cold_keywords_requests_load_model_once(self):
        app = _make_client()
        loads = 0

        class ColdKeywordsService(KeywordsService):
            def _initialize(self) -> None:
                nonlocal loads
                if self._initialized:
                    return
                time.sleep(0.1)  # model load
                loads += 1
                self._initialized = True

            def extract_sync(self, text: str):
                return []

        service = ColdKeywordsService()
        app.dependency_overrides[get_keywords_service] = lambda: service

        transport = httpx.ASGITransport(app=app)
        with patch("src.api.routes.keywords_route._get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                keywords_enabled=True,
                rate_limit_default="1000/minute",
            )
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                responses = await asyncio.gather(
                    *(
                        client.post("/keywords", json={"texts": ["HBM"], "top_n": 5})
                        for _ in range(4)
                    )
                )

        assert [r.status_code for r in responses] == [200] * 4
        assert loads == 1
