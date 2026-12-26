"""Tests for the generic RSS/Atom feed adapter."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import time
import weakref
from datetime import UTC, datetime

import httpx
import pytest
import respx

from src.config.feeds import Feed
from src.ingestion.base_adapter import RateLimiter
from src.ingestion.feed_adapter import FeedAdapter
from src.ingestion.schemas import NormalizedDocument, Platform

RSS_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Chip Wire</title>
    <item>
      <guid>chip-wire-nvda</guid>
      <title>NVIDIA expands HBM supply</title>
      <link>https://example.com/rss/nvda-hbm</link>
      <pubDate>Fri, 31 May 2026 14:30:00 GMT</pubDate>
      <description><![CDATA[NVIDIA says $NVDA secured more HBM capacity.]]></description>
    </item>
  </channel>
</rss>
"""

ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Atom Tech</title>
  <entry>
    <id>tag:example.com,2026:tsmc-cowos</id>
    <title>TSMC adds CoWoS capacity</title>
    <link href="https://example.com/atom/tsmc-cowos" />
    <updated>2026-05-30T10:00:00Z</updated>
    <summary>TSMC capacity update references NVDA demand.</summary>
  </entry>
</feed>
"""


def _now() -> datetime:
    return datetime(2026, 6, 1, tzinfo=UTC)


def _feed(
    slug: str = "chip-wire",
    *,
    url: str = "https://feeds.example.com/rss.xml",
    full_text: bool = False,
    enabled: bool = True,
) -> Feed:
    return Feed(
        slug=slug,
        name="Chip Wire",
        url=url,
        category="trade_press",
        authority="high",
        full_text=full_text,
        enabled=enabled,
    )


async def _collect_docs(adapter: FeedAdapter) -> list[NormalizedDocument]:
    docs: list[NormalizedDocument] = []
    async for doc in adapter.fetch():
        docs.append(doc)
    return docs


class CountingLimiter:
    def __init__(self) -> None:
        self.calls = 0

    async def acquire(self) -> None:
        self.calls += 1


class RecordingMetrics:
    def __init__(self) -> None:
        self.feed_fetches: list[tuple[str, str]] = []
        self.feed_documents: list[tuple[str, int]] = []

    def record_rss_feed_fetch(self, feed_slug: str, status: str) -> None:
        self.feed_fetches.append((feed_slug, status))

    def record_rss_feed_documents(self, feed_slug: str, count: int) -> None:
        self.feed_documents.append((feed_slug, count))


@pytest.mark.asyncio
@respx.mock
async def test_rss_feed_entries_transform_to_normalized_documents() -> None:
    respx.get("https://feeds.example.com/rss.xml").mock(
        return_value=httpx.Response(
            200,
            text=RSS_FEED,
            headers={"ETag": '"rss-v1"', "Last-Modified": "Fri, 31 May 2026 15:00:00 GMT"},
        )
    )
    limiter = CountingLimiter()
    adapter = FeedAdapter(
        feeds=[_feed()],
        now=_now,
        rate_limiter=limiter,
        recency_days=7,
    )

    docs = await _collect_docs(adapter)

    assert len(docs) == 1
    doc = docs[0]
    assert doc.platform == Platform.RSS
    assert doc.content_type == "article"
    assert doc.id.startswith("rss_")
    assert doc.url == "https://example.com/rss/nvda-hbm"
    assert doc.title == "NVIDIA expands HBM supply"
    assert doc.timestamp == datetime(2026, 5, 31, 14, 30, tzinfo=UTC)
    assert doc.author_id == "chip-wire"
    assert doc.author_name == "Chip Wire"
    assert "NVIDIA says $NVDA secured more HBM capacity." in doc.content
    assert "NVDA" in doc.tickers_mentioned
    assert doc.raw_data["feed"]["category"] == "trade_press"
    assert doc.raw_data["feed"]["authority"] == "high"
    assert doc.raw_data["feed"]["full_text"] is False
    assert doc.raw_data["feed_health"]["status"] == "ok"
    assert limiter.calls == 1


@pytest.mark.asyncio
@respx.mock
async def test_feed_health_snapshots_and_metrics_capture_success_and_parse_failure() -> None:
    good = _feed("good", url="https://feeds.example.com/good.xml")
    broken = _feed("broken", url="https://feeds.example.com/broken.xml")
    respx.get("https://feeds.example.com/good.xml").mock(
        return_value=httpx.Response(200, text=RSS_FEED)
    )
    respx.get("https://feeds.example.com/broken.xml").mock(
        return_value=httpx.Response(200, text="<html>not a feed</html>")
    )
    metrics = RecordingMetrics()
    adapter = FeedAdapter(
        feeds=[good, broken],
        now=_now,
        recency_days=7,
        metrics=metrics,
    )

    docs = await _collect_docs(adapter)
    health = {item["slug"]: item for item in adapter.feed_health_snapshots()}

    assert [doc.author_id for doc in docs] == ["good"]
    assert health["good"]["status"] == "ok"
    assert health["good"]["last_fetch_at"] == "2026-06-01T00:00:00+00:00"
    assert health["good"]["last_success_at"] == "2026-06-01T00:00:00+00:00"
    assert health["good"]["recent_document_count"] == 1
    assert health["broken"]["status"] == "parse_failure"
    assert health["broken"]["recent_document_count"] == 0
    assert "error" in health["broken"]
    assert metrics.feed_fetches == [("good", "ok"), ("broken", "parse_failure")]
    assert metrics.feed_documents == [("good", 1), ("broken", 0)]


@pytest.mark.asyncio
@respx.mock
async def test_atom_feed_entries_transform_to_normalized_documents() -> None:
    respx.get("https://feeds.example.com/rss.xml").mock(
        return_value=httpx.Response(200, text=ATOM_FEED)
    )
    adapter = FeedAdapter(feeds=[_feed()], now=_now, recency_days=7)

    docs = await _collect_docs(adapter)

    assert len(docs) == 1
    assert docs[0].platform == Platform.RSS
    assert docs[0].url == "https://example.com/atom/tsmc-cowos"
    assert docs[0].title == "TSMC adds CoWoS capacity"
    assert docs[0].timestamp == datetime(2026, 5, 30, 10, 0, tzinfo=UTC)


@pytest.mark.asyncio
@respx.mock
async def test_conditional_get_headers_skip_unchanged_feed() -> None:
    route = respx.get("https://feeds.example.com/rss.xml").mock(
        side_effect=[
            httpx.Response(
                200,
                text=RSS_FEED,
                headers={
                    "ETag": '"rss-v1"',
                    "Last-Modified": "Fri, 31 May 2026 15:00:00 GMT",
                },
            ),
            httpx.Response(304),
        ]
    )
    adapter = FeedAdapter(feeds=[_feed()], now=_now, recency_days=7)

    first_docs = await _collect_docs(adapter)
    second_docs = await _collect_docs(adapter)

    assert len(first_docs) == 1
    assert second_docs == []
    second_request = route.calls[1].request
    assert second_request.headers["if-none-match"] == '"rss-v1"'
    assert second_request.headers["if-modified-since"] == "Fri, 31 May 2026 15:00:00 GMT"


@pytest.mark.asyncio
@respx.mock
async def test_recency_filter_per_feed_cap_and_in_cycle_dedupe() -> None:
    rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Chip Wire</title>
      <item>
        <guid>old</guid>
        <title>Old news</title>
        <link>https://example.com/rss/old</link>
        <pubDate>Fri, 01 Jan 2021 00:00:00 GMT</pubDate>
        <description>Too old.</description>
      </item>
      <item>
        <guid>recent-a</guid>
        <title>Recent A</title>
        <link>https://example.com/rss/recent-a</link>
        <pubDate>Fri, 31 May 2026 14:30:00 GMT</pubDate>
        <description>Recent A body.</description>
      </item>
      <item>
        <guid>recent-a-duplicate</guid>
        <title>Recent A duplicate</title>
        <link>https://example.com/rss/recent-a</link>
        <pubDate>Fri, 31 May 2026 14:31:00 GMT</pubDate>
        <description>Duplicate body.</description>
      </item>
      <item>
        <guid>recent-b</guid>
        <title>Recent B</title>
        <link>https://example.com/rss/recent-b</link>
        <pubDate>Fri, 31 May 2026 14:32:00 GMT</pubDate>
        <description>Recent B body.</description>
      </item>
    </channel></rss>
    """
    respx.get("https://feeds.example.com/rss.xml").mock(return_value=httpx.Response(200, text=rss))
    adapter = FeedAdapter(
        feeds=[_feed()],
        now=_now,
        recency_days=7,
        max_items_per_feed=3,
    )

    docs = await _collect_docs(adapter)

    assert [doc.url for doc in docs] == [
        "https://example.com/rss/recent-a",
        "https://example.com/rss/recent-b",
    ]


@pytest.mark.asyncio
@respx.mock
async def test_seen_entry_cache_is_bounded_per_feed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.ingestion.feed_adapter._MAX_SEEN_ENTRY_IDS_PER_FEED",
        2,
        raising=False,
    )
    rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Chip Wire</title>
      <item>
        <guid>entry-1</guid>
        <title>Recent 1</title>
        <link>https://example.com/rss/recent-1</link>
        <pubDate>Fri, 31 May 2026 14:30:00 GMT</pubDate>
        <description>Recent 1 body.</description>
      </item>
      <item>
        <guid>entry-2</guid>
        <title>Recent 2</title>
        <link>https://example.com/rss/recent-2</link>
        <pubDate>Fri, 31 May 2026 14:31:00 GMT</pubDate>
        <description>Recent 2 body.</description>
      </item>
      <item>
        <guid>entry-3</guid>
        <title>Recent 3</title>
        <link>https://example.com/rss/recent-3</link>
        <pubDate>Fri, 31 May 2026 14:32:00 GMT</pubDate>
        <description>Recent 3 body.</description>
      </item>
    </channel></rss>
    """
    respx.get("https://feeds.example.com/rss.xml").mock(return_value=httpx.Response(200, text=rss))
    adapter = FeedAdapter(
        feeds=[_feed()],
        now=_now,
        recency_days=7,
        max_items_per_feed=3,
    )

    docs = await _collect_docs(adapter)

    assert len(docs) == 3
    seen_ids = adapter._seen_entry_ids_by_feed["chip-wire"]
    assert len(seen_ids) == 2
    assert "entry-1" not in seen_ids
    assert {"entry-2", "entry-3"} <= set(seen_ids)


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="requires POSIX timezone support")
def test_parse_timestamp_treats_feedparser_struct_time_as_utc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_tz = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        adapter = FeedAdapter(feeds=[_feed()], now=_now, recency_days=7)
        parsed = time.struct_time((2026, 5, 31, 14, 30, 0, 6, 151, 0))

        assert adapter._parse_timestamp({"published_parsed": parsed}) == datetime(
            2026,
            5,
            31,
            14,
            30,
            tzinfo=UTC,
        )
    finally:
        if original_tz is None:
            monkeypatch.delenv("TZ", raising=False)
        else:
            monkeypatch.setenv("TZ", original_tz)
        time.tzset()


@pytest.mark.asyncio
@respx.mock
async def test_feed_and_article_failures_do_not_abort_adapter_run() -> None:
    broken = _feed("broken", url="https://feeds.example.com/broken.xml")
    full_text = _feed("full", url="https://feeds.example.com/full.xml", full_text=True)
    respx.get("https://feeds.example.com/broken.xml").mock(
        return_value=httpx.Response(500, text="server error")
    )
    respx.get("https://feeds.example.com/full.xml").mock(
        return_value=httpx.Response(200, text=RSS_FEED)
    )
    respx.get("https://example.com/rss/nvda-hbm").mock(
        return_value=httpx.Response(503, text="article unavailable")
    )
    adapter = FeedAdapter(
        feeds=[broken, full_text],
        now=_now,
        recency_days=7,
        full_text_enabled=True,
    )

    docs = await _collect_docs(adapter)

    assert len(docs) == 1
    assert docs[0].author_id == "full"
    assert "NVIDIA says $NVDA secured more HBM capacity." in docs[0].content
    assert docs[0].raw_data["content_mode"] == "feed_fallback"


@pytest.mark.asyncio
@respx.mock
async def test_full_text_fetch_uses_article_body_when_available() -> None:
    respx.get("https://feeds.example.com/rss.xml").mock(
        return_value=httpx.Response(200, text=RSS_FEED)
    )
    respx.get("https://example.com/rss/nvda-hbm").mock(
        return_value=httpx.Response(
            200,
            text=(
                "<html><body><article><p>Full article text names NVDA and CoWoS.</p>"
                "</article></body></html>"
            ),
        )
    )
    adapter = FeedAdapter(
        feeds=[_feed(full_text=True)],
        now=_now,
        recency_days=7,
        full_text_enabled=True,
    )

    docs = await _collect_docs(adapter)

    assert len(docs) == 1
    assert docs[0].content == "Full article text names NVDA and CoWoS."
    assert docs[0].raw_data["content_mode"] == "article_full_text"


@pytest.mark.asyncio
async def test_health_check_requires_enabled_feeds() -> None:
    adapter = FeedAdapter(feeds=[_feed(enabled=True)], now=_now)
    disabled_adapter = FeedAdapter(feeds=[_feed(enabled=False)], now=_now)

    assert await adapter.health_check() is True
    assert await disabled_adapter.health_check() is False


@pytest.mark.asyncio
async def test_rate_limiter_concurrent_acquire_enforces_rate_without_overburst() -> None:
    """10 concurrent acquires on an empty 10 req/s bucket take ~1.0s, not the old ~0.5s."""
    limiter = RateLimiter(rate=600)  # 10 req/s -> 100ms per token
    limiter._tokens = 0.0
    limiter._last_update = time.monotonic()

    t0 = time.perf_counter()
    await asyncio.gather(*(limiter.acquire() for _ in range(10)))
    elapsed = time.perf_counter() - t0

    # Expected 1.0s for 10 tokens at 10 req/s (never ~0.5s double-rate bug)
    assert elapsed >= 0.90
    assert elapsed < 1.5


@pytest.mark.asyncio
@respx.mock
async def test_per_host_rate_limiting_keeps_raw_entry() -> None:
    feeds = [
        _feed(f"feed-{i}", url=f"https://host{i}.example.com/rss.xml", full_text=False)
        for i in range(4)
    ]
    for i in range(4):
        rss = RSS_FEED.replace(
            "https://example.com/rss/nvda-hbm", f"https://host{i}.example.com/a/{i}"
        )
        respx.get(f"https://host{i}.example.com/rss.xml").mock(
            return_value=httpx.Response(200, text=rss)
        )

    # One token per host: a shared bucket would sleep 60s before the 2nd feed.
    adapter = FeedAdapter(feeds=feeds, rate_limit=1, now=_now, recency_days=7)
    t0 = time.perf_counter()
    docs = await _collect_docs(adapter)
    elapsed = time.perf_counter() - t0

    assert [doc.author_id for doc in docs] == ["feed-0", "feed-1", "feed-2", "feed-3"]
    assert sorted(adapter._host_limiters) == [f"host{i}.example.com" for i in range(4)]
    assert elapsed < 1.0
    for doc in docs:
        assert set(doc.raw_data) == {"feed", "feed_health", "content_mode", "entry"}


@pytest.mark.asyncio
@respx.mock
async def test_stalled_feed_does_not_delay_healthy_feeds() -> None:
    feeds = [
        _feed(f"feed-{i}", url=f"https://host{i}.example.com/rss.xml", full_text=True)
        for i in range(6)
    ]
    articles_started = asyncio.Event()
    started = 0
    stall_released_by_articles: list[bool] = []

    async def stalled(request: httpx.Request) -> httpx.Response:
        # Stalls until every healthy article download has begun (2 s cap).
        # Article fetches that wait for this feed would hold it the full 2 s.
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(articles_started.wait(), 2.0)
        stall_released_by_articles.append(articles_started.is_set())
        raise httpx.ReadTimeout("stalled", request=request)

    def healthy(idx: int):
        async def handler(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.1)
            rss = RSS_FEED.replace(
                "https://example.com/rss/nvda-hbm", f"https://host{idx}.example.com/a/{idx}"
            )
            return httpx.Response(200, text=rss)

        return handler

    async def article(request: httpx.Request) -> httpx.Response:
        nonlocal started
        started += 1
        if started == 5:
            articles_started.set()
        await asyncio.sleep(0.1)
        return httpx.Response(200, text="<html><body><article>Full body.</article></body></html>")

    respx.get("https://host0.example.com/rss.xml").mock(side_effect=stalled)
    for i in range(1, 6):
        respx.get(f"https://host{i}.example.com/rss.xml").mock(side_effect=healthy(i))
        respx.get(f"https://host{i}.example.com/a/{i}").mock(side_effect=article)

    adapter = FeedAdapter(feeds=feeds, now=_now, recency_days=7)
    t0 = time.perf_counter()
    docs = await _collect_docs(adapter)
    elapsed = time.perf_counter() - t0
    health = {item["slug"]: item for item in adapter.feed_health_snapshots()}

    assert [doc.author_id for doc in docs] == [f"feed-{i}" for i in range(1, 6)]
    assert all(doc.raw_data["content_mode"] == "article_full_text" for doc in docs)
    assert health["feed-0"]["status"] == "error"
    assert stall_released_by_articles == [True]
    # Sequential: 2.0 stall + 5 x (0.1 feed + 0.1 article) = 3.0s.
    assert elapsed < 1.0


@pytest.mark.asyncio
@respx.mock
async def test_cross_feed_duplicate_goes_to_first_feed_even_if_it_finishes_last() -> None:
    first = _feed("first", url="https://slow.example.com/rss.xml")
    second = _feed("second", url="https://fast.example.com/rss.xml")

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.1)
        return httpx.Response(200, text=RSS_FEED)

    respx.get(first.url).mock(side_effect=slow)
    respx.get(second.url).mock(return_value=httpx.Response(200, text=RSS_FEED))

    docs = await _collect_docs(FeedAdapter(feeds=[first, second], now=_now, recency_days=7))

    assert [doc.author_id for doc in docs] == ["first"]


def _rss(*items: tuple[str, str]) -> str:
    """An RSS feed with one recent item per ``(guid, link)``."""
    body = "".join(
        f"<item><guid>{guid}</guid><title>NVIDIA {guid}</title><link>{link}</link>"
        "<pubDate>Fri, 31 May 2026 14:30:00 GMT</pubDate>"
        "<description>NVIDIA says $NVDA secured more HBM.</description></item>"
        for guid, link in items
    )
    return f'<rss version="2.0"><channel><title>T</title>{body}</channel></rss>'


@pytest.mark.asyncio
@respx.mock
async def test_content_failure_ends_only_that_feed_and_its_entry_is_retried() -> None:
    a, b = "https://news.example.com/a", "https://news.example.com/b"
    first = _feed("first", url="https://one.example.com/rss.xml")
    second = _feed("second", url="https://two.example.com/rss.xml")
    respx.get(first.url).mock(
        return_value=httpx.Response(200, text=_rss(("one-a", a), ("one-b", b)))
    )
    respx.get(second.url).mock(return_value=httpx.Response(200, text=_rss(("two-b", b))))
    adapter = FeedAdapter(feeds=[first, second], now=_now, recency_days=7)
    feed_content = adapter._entry_feed_content
    broken = {"one-b"}

    def flaky(entry):
        if entry.get("id") in broken:
            raise ValueError("bad entry")
        return feed_content(entry)

    adapter._entry_feed_content = flaky  # type: ignore[method-assign]

    docs = await _collect_docs(adapter)
    health = {item["slug"]: item["status"] for item in adapter.feed_health_snapshots()}

    # The failure ends "first" after its 1st entry, leaves b unclaimed for "second",
    # and does not mark "one-b" seen, so the next cycle picks it up.
    assert [(doc.author_id, doc.url) for doc in docs] == [("first", a), ("second", b)]
    assert health == {"first": "error", "second": "ok"}

    broken.clear()
    docs = await _collect_docs(adapter)
    assert [(doc.author_id, doc.url) for doc in docs] == [("first", b)]


@pytest.mark.asyncio
@respx.mock
async def test_one_request_in_flight_per_host() -> None:
    hosts = ["shared.example.com"] * 3 + ["other.example.com"]
    feeds = [
        _feed(f"feed-{i}", url=f"https://{host}/rss{i}.xml", full_text=True)
        for i, host in enumerate(hosts)
    ]
    in_flight: dict[str, int] = {}
    peak: dict[str, int] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        in_flight[host] = in_flight.get(host, 0) + 1
        peak[host] = max(peak.get(host, 0), in_flight[host])
        await asyncio.sleep(0.02)
        in_flight[host] -= 1
        if path.startswith("/rss"):
            return httpx.Response(200, text=_rss((path, f"https://{host}/a{path[4:-4]}")))
        return httpx.Response(200, text="<html><body><article>Full body.</article></body></html>")

    respx.get(url__regex=r"https://.*\.example\.com/.*").mock(side_effect=handler)

    docs = await _collect_docs(FeedAdapter(feeds=feeds, now=_now, recency_days=7))

    assert [doc.author_id for doc in docs] == [f"feed-{i}" for i in range(4)]
    assert all(doc.raw_data["content_mode"] == "article_full_text" for doc in docs)
    assert peak == {"shared.example.com": 1, "other.example.com": 1}


@pytest.mark.asyncio
@respx.mock
async def test_conditional_headers_saved_only_for_feeds_reached() -> None:
    first = _feed("first", url="https://one.example.com/rss.xml")
    second = _feed("second", url="https://two.example.com/rss.xml")
    for feed in (first, second):
        respx.get(feed.url).mock(
            return_value=httpx.Response(
                200, text=_rss((feed.slug, f"{feed.url}/a")), headers={"ETag": feed.slug}
            )
        )
    adapter = FeedAdapter(feeds=[first, second], now=_now, recency_days=7)

    raw_entries = adapter._fetch_raw()
    assert (await anext(raw_entries))["feed"].slug == "first"
    await raw_entries.aclose()  # e.g. the worker shuts down mid-cycle

    # "second" was never yielded: no ETag, so the next cycle does not get a 304
    # that would hide its entries.
    assert adapter._conditional_headers == {"first": {"etag": "first"}}


@pytest.mark.asyncio
@respx.mock
async def test_first_feed_yields_without_waiting_for_a_later_stalled_feed() -> None:
    fast = _feed("fast", url="https://fast.example.com/rss.xml")
    stalled = _feed("stalled", url="https://stalled.example.com/rss.xml")

    async def stall(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1.0)
        raise httpx.ReadTimeout("stalled", request=request)

    respx.get(fast.url).mock(return_value=httpx.Response(200, text=RSS_FEED))
    respx.get(stalled.url).mock(side_effect=stall)
    raw_entries = FeedAdapter(feeds=[fast, stalled], now=_now, recency_days=7)._fetch_raw()

    t0 = time.perf_counter()
    assert (await anext(raw_entries))["feed"].slug == "fast"
    assert time.perf_counter() - t0 < 0.5  # as soon as its feed is in, as before
    await raw_entries.aclose()


@pytest.mark.asyncio
async def test_rate_limiter_cancelled_wait_returns_its_token() -> None:
    limiter = RateLimiter(rate=600)  # one token per 100 ms
    limiter._tokens = 0.0
    limiter._last_update = time.monotonic()
    waiter = asyncio.create_task(limiter.acquire())
    await asyncio.sleep(0.01)
    waiter.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await waiter

    t0 = time.perf_counter()
    await limiter.acquire()

    # The cancelled caller's token came back: ~0.09 s left to wait, not ~0.19 s.
    assert time.perf_counter() - t0 < 0.15


@pytest.mark.asyncio
async def test_rate_limiter_waiter_behind_a_cancelled_one_takes_its_slot() -> None:
    limiter = RateLimiter(rate=600)  # one token per 100 ms
    limiter._tokens = 0.0
    limiter._last_update = time.monotonic()
    first = asyncio.create_task(limiter.acquire())
    await asyncio.sleep(0.01)
    t0 = time.perf_counter()
    second = asyncio.create_task(limiter.acquire())
    await asyncio.sleep(0.01)
    first.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await first

    await second

    # The second caller takes the first one's slot (~0.1 s in), not the next (~0.2 s).
    assert time.perf_counter() - t0 < 0.15


@pytest.mark.asyncio
@respx.mock
async def test_only_refilled_host_limiters_are_dropped() -> None:
    feeds = {h: _feed(h, url=f"https://{h}.example.com/rss.xml") for h in ("a", "b", "c")}
    for feed in feeds.values():
        respx.get(feed.url).mock(return_value=httpx.Response(200, text=RSS_FEED))
    adapter = FeedAdapter(feeds=[feeds["a"], feeds["b"]], rate_limit=60, now=_now, recency_days=7)

    await _collect_docs(adapter)
    adapter._feeds = [feeds["c"]]
    await _collect_docs(adapter)
    # a and b spent a token moments ago (refill 1/s): their buckets still matter.
    assert sorted(adapter._host_limiters) == [f"{h}.example.com" for h in ("a", "b", "c")]

    adapter._host_limiters["a.example.com"]._last_update -= 2  # a's bucket has refilled
    await _collect_docs(adapter)
    assert sorted(adapter._host_limiters) == ["b.example.com", "c.example.com"]


@pytest.mark.asyncio
@respx.mock
async def test_yielded_entries_and_content_are_released_before_the_cycle_ends() -> None:
    first = _feed("first", url="https://one.example.com/rss.xml")
    second = _feed("second", url="https://two.example.com/rss.xml")
    for feed in (first, second):
        respx.get(feed.url).mock(
            return_value=httpx.Response(200, text=_rss((feed.slug, f"{feed.url}/a")))
        )

    class Content:  # weak-referenceable stand-in for the article text
        pass

    async def resolve_content(get, feed, entry, url):
        return Content(), "feed"

    adapter = FeedAdapter(feeds=[first, second], now=_now, recency_days=7)
    adapter._resolve_content = resolve_content  # type: ignore[method-assign]
    raw_entries = adapter._fetch_raw()
    raw = await anext(raw_entries)
    content, entry = weakref.ref(raw["content"]), weakref.ref(raw["entry"])
    del raw

    assert (await anext(raw_entries))["feed"].slug == "second"
    # The cycle is still open. Poll briefly: the worker thread that parsed the feed
    # can hold its result in its frame for a moment after handing it over.
    for _ in range(100):
        gc.collect()
        if content() is None and entry() is None:
            break
        await asyncio.sleep(0.02)
    assert content() is None
    assert entry() is None
    await raw_entries.aclose()
