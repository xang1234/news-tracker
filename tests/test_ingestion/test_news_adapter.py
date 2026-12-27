"""Tests for NewsAdapter provider ordering, dedup and failure handling."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import pytest
import respx

from src.ingestion.news_adapter import FINNHUB_NEWS_URL, NEWSAPI_EVERYTHING_URL, NewsAdapter


def _adapter(**keys: str) -> NewsAdapter:
    adapter = NewsAdapter(tickers=["AAA", "BBB", "CCC"], **keys)  # type: ignore[arg-type]
    # Only the providers a test configures, whatever the local environment sets.
    adapter._finnhub_key = keys.get("finnhub_key")
    adapter._newsapi_key = keys.get("newsapi_key")
    adapter._alpha_vantage_key = None
    adapter._newsfilter_rotator = adapter._marketaux_rotator = adapter._finlight_rotator = None
    return adapter


def _articles(*urls: str) -> list[dict[str, str]]:
    return [{"url": url, "headline": url} for url in urls]


async def _raw(adapter: NewsAdapter) -> list[tuple[str, str]]:
    return [(item["source"], item["article"]["url"]) async for item in adapter._fetch_raw()]


@pytest.mark.asyncio
@respx.mock
async def test_providers_yield_in_priority_order_and_finnhub_stops_at_429() -> None:
    finnhub_calls: list[str] = []

    async def finnhub(request: httpx.Request) -> httpx.Response:
        symbol = request.url.params["symbol"]
        finnhub_calls.append(symbol)
        await asyncio.sleep(0.05)  # NewsAPI answers first; its items still come second
        if symbol == "BBB":
            return httpx.Response(429)
        return httpx.Response(200, json=_articles("u1", "u2"))

    respx.get(FINNHUB_NEWS_URL).mock(side_effect=finnhub)
    respx.get(NEWSAPI_EVERYTHING_URL).mock(
        return_value=httpx.Response(200, json={"articles": _articles("u2", "u3")})
    )

    items = await _raw(_adapter(finnhub_key="f", newsapi_key="n"))

    # u2 goes to Finnhub, the higher-priority provider; no request after the 429.
    assert items == [("finnhub", "u1"), ("finnhub", "u2"), ("newsapi", "u3")]
    assert finnhub_calls == ["AAA", "BBB"]


@pytest.mark.asyncio
@respx.mock
async def test_provider_error_ends_cycle_after_items_it_produced() -> None:
    finnhub_calls: list[str] = []

    def finnhub(request: httpx.Request) -> httpx.Response:
        symbol = request.url.params["symbol"]
        finnhub_calls.append(symbol)
        body: Any = _articles("u1", "u2") if symbol == "AAA" else 5  # 5: malformed payload
        return httpx.Response(200, json=body)

    respx.get(FINNHUB_NEWS_URL).mock(side_effect=finnhub)
    respx.get(NEWSAPI_EVERYTHING_URL).mock(
        return_value=httpx.Response(200, json={"articles": _articles("u3")})
    )

    items: list[tuple[str, str]] = []
    with pytest.raises(TypeError):
        async for item in _adapter(finnhub_key="f", newsapi_key="n")._fetch_raw():
            items.append((item["source"], item["article"]["url"]))

    # Same output as one provider at a time: Finnhub's items, then its error.
    assert items == [("finnhub", "u1"), ("finnhub", "u2")]
    assert finnhub_calls == ["AAA", "BBB"]


@pytest.mark.asyncio
@respx.mock
async def test_first_provider_yields_without_waiting_for_slower_ones() -> None:
    async def slow_newsapi(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1.0)
        return httpx.Response(200, json={"articles": _articles("u9")})

    respx.get(FINNHUB_NEWS_URL).mock(return_value=httpx.Response(200, json=_articles("u1")))
    respx.get(NEWSAPI_EVERYTHING_URL).mock(side_effect=slow_newsapi)
    raw_items = _adapter(finnhub_key="f", newsapi_key="n")._fetch_raw()

    t0 = time.perf_counter()
    assert (await anext(raw_items))["article"]["url"] == "u1"
    assert time.perf_counter() - t0 < 0.5
    await raw_items.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_finnhub_yields_each_ticker_before_its_later_tickers_answer() -> None:
    first_item_out = asyncio.Event()

    async def finnhub(request: httpx.Request) -> httpx.Response:
        symbol = request.url.params["symbol"]
        if symbol != "AAA":
            await first_item_out.wait()  # as on main: AAA's items go out before BBB answers
        return httpx.Response(200, json=_articles(f"u-{symbol}"))

    respx.get(FINNHUB_NEWS_URL).mock(side_effect=finnhub)
    raw_items = _adapter(finnhub_key="f")._fetch_raw()
    try:
        first = await asyncio.wait_for(anext(raw_items), timeout=2)
        first_item_out.set()
        rest = [item["article"]["url"] async for item in raw_items]
    finally:
        await raw_items.aclose()

    assert first["article"]["url"] == "u-AAA"
    assert rest == ["u-BBB", "u-CCC"]


@pytest.mark.asyncio
@respx.mock
async def test_unreachable_finnhub_is_tried_once_per_cycle() -> None:
    finnhub = respx.get(FINNHUB_NEWS_URL).mock(side_effect=httpx.ConnectTimeout("no route"))
    respx.get(NEWSAPI_EVERYTHING_URL).mock(
        return_value=httpx.Response(200, json={"articles": _articles("https://n/1")})
    )
    adapter = _adapter(finnhub_key="k", newsapi_key="k")

    assert await _raw(adapter) == [("newsapi", "https://n/1")]
    assert finnhub.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_failed_finnhub_connect_skips_only_that_ticker() -> None:
    """A refused connect or DNS blip fails fast and may not recur; the next ticker is tried."""

    def finnhub(request: httpx.Request) -> httpx.Response:
        symbol = request.url.params["symbol"]
        if symbol == "AAA":
            raise httpx.ConnectError("Temporary failure in name resolution")
        return httpx.Response(200, json=_articles(f"u-{symbol}"))

    respx.get(FINNHUB_NEWS_URL).mock(side_effect=finnhub)

    urls = sorted(url for _, url in await _raw(_adapter(finnhub_key="k")))
    assert len(urls) == 2 and "u-AAA" not in urls
