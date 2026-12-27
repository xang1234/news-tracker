"""Tests for platform adapters."""

import httpx
import pytest
import respx

from src.ingestion.mock_adapter import MockAdapter, create_mock_adapters
from src.ingestion.reddit_adapter import (
    FINANCIAL_SUBREDDITS,
    REDDIT_API_BASE,
    REDDIT_TOKEN_URL,
    RedditAdapter,
)
from src.ingestion.schemas import NormalizedDocument, Platform


class TestMockAdapter:
    """Tests for MockAdapter."""

    @pytest.mark.asyncio
    async def test_fetch_returns_documents(self):
        """Mock adapter should return documents."""
        adapter = MockAdapter(
            platform=Platform.TWITTER,
            documents_per_fetch=5,
        )

        docs = []
        async for doc in adapter.fetch():
            docs.append(doc)

        assert len(docs) == 5
        assert all(isinstance(d, NormalizedDocument) for d in docs)
        assert all(d.platform == Platform.TWITTER for d in docs)

    @pytest.mark.asyncio
    async def test_documents_have_required_fields(self):
        """Mock documents should have all required fields."""
        adapter = MockAdapter(documents_per_fetch=1)

        async for doc in adapter.fetch():
            assert doc.id
            assert doc.platform
            assert doc.timestamp
            assert doc.author_id
            assert doc.author_name
            assert doc.content
            assert len(doc.tickers_mentioned) > 0

    @pytest.mark.asyncio
    async def test_different_platforms(self):
        """Mock adapters should respect platform setting."""
        for platform in Platform:
            adapter = MockAdapter(platform=platform, documents_per_fetch=1)
            async for doc in adapter.fetch():
                assert doc.platform == platform

    @pytest.mark.asyncio
    async def test_health_check(self):
        """Mock adapter health check should pass."""
        adapter = MockAdapter()
        assert await adapter.health_check() is True

    @pytest.mark.asyncio
    async def test_spam_content_included(self):
        """Mock adapter should include spam-like content when enabled."""
        adapter = MockAdapter(
            documents_per_fetch=100,
            include_spam=True,
        )

        spam_count = 0
        async for doc in adapter.fetch():
            # Match on id: only 2 of the 4 spam templates say "discord"/"join".
            if "_mock_spam_" in doc.id:
                spam_count += 1

        # Should have some spam content (roughly 10%)
        assert spam_count > 0


class TestCreateMockAdapters:
    """Tests for create_mock_adapters factory."""

    def test_creates_all_platforms(self):
        """Factory should create adapters for all platforms."""
        adapters = create_mock_adapters()

        assert len(adapters) == 4
        assert Platform.TWITTER in adapters
        assert Platform.REDDIT in adapters
        assert Platform.SUBSTACK in adapters
        assert Platform.NEWS in adapters

    def test_custom_documents_per_fetch(self):
        """Factory should respect documents_per_fetch parameter."""
        adapters = create_mock_adapters(documents_per_fetch=20)

        # Substack gets half the documents
        assert adapters[Platform.TWITTER]._documents_per_fetch == 20
        assert adapters[Platform.SUBSTACK]._documents_per_fetch == 10


class TestRedditDefaults:
    """Tests for the default subreddit catalog."""

    def test_default_subreddits_match_pruned_seed_catalog(self):
        assert FINANCIAL_SUBREDDITS == ["semiconductors"]


class TestRedditUnreachableHost:
    """A dead Reddit host costs one connect attempt per cycle; a slow one is unchanged."""

    @staticmethod
    def _adapter(hot) -> RedditAdapter:
        respx.post(REDDIT_TOKEN_URL).mock(
            return_value=httpx.Response(200, json={"access_token": "t"})
        )
        respx.get(url__startswith=f"{REDDIT_API_BASE}/r/").mock(side_effect=hot)
        return RedditAdapter(client_id="id", client_secret="secret", subreddits=["a", "b", "c"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_connect_timeout_skips_remaining_subreddits(self):
        calls = []

        def hot(request):
            calls.append(request.url.path)
            raise httpx.ConnectTimeout("no route")

        adapter = self._adapter(hot)
        assert [item async for item in adapter._fetch_raw()] == []
        assert len(calls) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ConnectError])
    @respx.mock
    async def test_transient_failure_moves_on_to_next_subreddit(self, error):
        def hot(request):
            if request.url.path.endswith("/r/a/hot"):
                raise error("slow, or a DNS blip")
            return httpx.Response(200, json={"data": {"children": [{"data": {"id": "p"}}]}})

        adapter = self._adapter(hot)
        assert [item["subreddit"] async for item in adapter._fetch_raw()] == ["b", "c"]
