"""Tests for RedditAdapter OAuth token reuse, renewal and rejection."""

from __future__ import annotations

import httpx
import pytest
import respx

from src.ingestion.reddit_adapter import REDDIT_API_BASE, REDDIT_TOKEN_URL, RedditAdapter

LISTING = {"data": {"children": [{"data": {"id": "p1", "title": "NVDA capex"}}]}}


class FakeReddit:
    """Issues tok-0, tok-1, ...; answers 401 for ``dead`` tokens, or for all if ``reject_all``."""

    def __init__(self, expires_in: object = 3600) -> None:
        self.expires_in = expires_in
        self.issued = 0
        self.dead: set[str] = set()
        self.reject_all = False
        self.tokens = respx.post(REDDIT_TOKEN_URL).mock(side_effect=self._token)
        self.listings = respx.get(url__startswith=f"{REDDIT_API_BASE}/r/").mock(
            side_effect=self._hot
        )

    def _token(self, request: httpx.Request) -> httpx.Response:
        self.issued += 1
        token = f"tok-{self.issued - 1}"
        return httpx.Response(200, json={"access_token": token, "expires_in": self.expires_in})

    def _hot(self, request: httpx.Request) -> httpx.Response:
        token = request.headers["Authorization"].removeprefix("Bearer ")
        if self.reject_all or token in self.dead:
            return httpx.Response(401)
        return httpx.Response(200, json=LISTING)


def make_adapter(*subreddits: str) -> RedditAdapter:
    return RedditAdapter(
        client_id="id", client_secret="secret", subreddits=list(subreddits), rate_limit=6000
    )


async def subreddits_fetched(adapter: RedditAdapter) -> list[str]:
    return [item["subreddit"] async for item in adapter._fetch_raw()]


@pytest.mark.parametrize(("expires_in", "token_calls"), [(3600, 1), (30, 1), (0, 2)])
@respx.mock
async def test_token_is_reused_until_it_expires(expires_in: int, token_calls: int) -> None:
    fake = FakeReddit(expires_in)
    adapter = make_adapter("a")

    assert await subreddits_fetched(adapter) == ["a"]
    assert await subreddits_fetched(adapter) == ["a"]
    assert fake.tokens.call_count == token_calls


@respx.mock
async def test_token_is_renewed_once_expired() -> None:
    fake = FakeReddit()
    adapter = make_adapter("a")

    assert await subreddits_fetched(adapter) == ["a"]
    fake.dead.add("tok-0")
    adapter._token_expires_at = 0.0  # its lifetime is over by the next poll

    assert await subreddits_fetched(adapter) == ["a"]
    assert fake.tokens.call_count == 2
    assert fake.listings.call_count == 2  # renewed up front, never sent the dead token


@respx.mock
async def test_unparseable_expires_in_caches_no_token() -> None:
    FakeReddit(expires_in="abc")
    adapter = make_adapter("a")

    assert await adapter.health_check() is False
    assert adapter._access_token is None


@respx.mock
async def test_rejected_token_is_renewed_and_the_request_retried() -> None:
    fake = FakeReddit()
    fake.dead.add("tok-0")
    adapter = make_adapter("a", "b")

    assert await subreddits_fetched(adapter) == ["a", "b"]
    assert fake.tokens.call_count == 2
    assert fake.listings.call_count == 3


@respx.mock
async def test_rejected_fresh_token_ends_the_cycle_until_reddit_accepts_again() -> None:
    fake = FakeReddit()
    fake.reject_all = True
    adapter = make_adapter("a", "b", "c")

    assert await subreddits_fetched(adapter) == []
    assert fake.listings.call_count == 2  # one retry, then the rest of the cycle is skipped
    assert await adapter.health_check() is False

    fake.reject_all = False
    assert await adapter.health_check() is True
    assert await subreddits_fetched(adapter) == ["a", "b", "c"]
