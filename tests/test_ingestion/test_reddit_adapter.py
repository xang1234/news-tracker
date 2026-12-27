"""Tests for RedditAdapter OAuth token reuse."""

from __future__ import annotations

import httpx
import pytest
import respx

from src.ingestion.reddit_adapter import REDDIT_API_BASE, REDDIT_TOKEN_URL, RedditAdapter

LISTING = {"data": {"children": [{"data": {"id": "p1", "title": "NVDA capex"}}]}}


def fake_reddit(expires_in: int, dead_tokens: set[str]) -> None:
    """Issue tok-0, tok-1, ... and answer 401 for any token in ``dead_tokens``."""
    issued: list[str] = []

    def token(request: httpx.Request) -> httpx.Response:
        issued.append(f"tok-{len(issued)}")
        return httpx.Response(200, json={"access_token": issued[-1], "expires_in": expires_in})

    def hot(request: httpx.Request) -> httpx.Response:
        if request.headers["Authorization"].removeprefix("Bearer ") in dead_tokens:
            return httpx.Response(401)
        return httpx.Response(200, json=LISTING)

    respx.post(REDDIT_TOKEN_URL).mock(side_effect=token)
    respx.get(url__startswith=f"{REDDIT_API_BASE}/r/").mock(side_effect=hot)


async def subreddits_fetched(adapter: RedditAdapter) -> list[str]:
    return [item["subreddit"] async for item in adapter._fetch_raw()]


@pytest.mark.asyncio
@respx.mock
async def test_token_is_renewed_before_it_expires() -> None:
    dead_tokens: set[str] = set()
    fake_reddit(expires_in=60, dead_tokens=dead_tokens)
    adapter = RedditAdapter(client_id="id", client_secret="secret", subreddits=["a"])

    assert await subreddits_fetched(adapter) == ["a"]
    dead_tokens.add("tok-0")  # its lifetime is over by the next poll
    assert await subreddits_fetched(adapter) == ["a"]


@pytest.mark.asyncio
@respx.mock
async def test_rejected_token_is_replaced_for_the_next_request() -> None:
    fake_reddit(expires_in=86_400, dead_tokens={"tok-0"})
    adapter = RedditAdapter(client_id="id", client_secret="secret", subreddits=["a", "b"])

    assert await subreddits_fetched(adapter) == ["b"]
