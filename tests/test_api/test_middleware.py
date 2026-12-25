"""Tests for request/correlation ID middleware."""

import asyncio
import re
import time
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.auth import verify_api_key
from src.api.dependencies import (
    get_database,
    get_embedding_service,
    get_keywords_service,
    get_pattern_extractor,
)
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
