"""Generic RSS/Atom feed adapter."""

from __future__ import annotations

import asyncio
import calendar
import contextlib
import html
import logging
import re
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any, Protocol
from urllib.parse import urlsplit

import feedparser
import httpx
from bs4 import BeautifulSoup

from src.config.feeds import FEEDS, Feed
from src.ingestion.base_adapter import (
    BaseAdapter,
    RateLimiter,
    clean_text,
    extract_tickers,
    stable_hash,
)
from src.ingestion.schemas import EngagementMetrics, NormalizedDocument, Platform
from src.observability.metrics import get_metrics

logger = logging.getLogger(__name__)

_USER_AGENT = "NewsTracker/1.0 (RSS/Atom Reader)"
_MAX_SEEN_ENTRY_IDS_PER_FEED = 5_000


# Rate-limited GET: ``get(url, headers)``.
_Get = Callable[[str, dict[str, str]], Awaitable[httpx.Response]]
# One feed download: (2xx response, entries, health status, error).
_FeedOutcome = tuple[httpx.Response | None, list[Any] | None, str, str | None]


class FeedRateLimiter(Protocol):
    async def acquire(self) -> None:
        """Wait until one outbound request can be made."""
        ...


class FeedMetrics(Protocol):
    def record_rss_feed_fetch(self, feed_slug: str, status: str) -> None:
        """Record one RSS feed fetch outcome."""
        ...

    def record_rss_feed_documents(self, feed_slug: str, count: int) -> None:
        """Record yielded RSS documents for a feed."""
        ...


class FeedAdapter(BaseAdapter):
    """Fetch RSS/Atom feed entries and normalize them as article documents."""

    def __init__(
        self,
        feeds: list[Feed] | None = None,
        *,
        rate_limit: int = 20,
        max_items_per_feed: int = 50,
        recency_days: int = 7,
        fetch_timeout: float = 15.0,
        full_text_enabled: bool = True,
        max_concurrency: int = 16,
        rate_limiter: FeedRateLimiter | None = None,
        metrics: FeedMetrics | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__(rate_limit=rate_limit)
        # An injected limiter governs every request; otherwise each host gets
        # its own ``rate_limit`` budget so one publisher can't throttle the rest.
        self._shared_limiter = rate_limiter
        self._host_limiters: dict[str, RateLimiter] = {}
        self._max_concurrency = max(1, max_concurrency)
        self._metrics = metrics or get_metrics()
        self._feeds = list(feeds if feeds is not None else FEEDS)
        self._max_items_per_feed = max_items_per_feed
        self._recency_days = recency_days
        self._fetch_timeout = fetch_timeout
        self._full_text_enabled = full_text_enabled
        self._now = now or (lambda: datetime.now(UTC))
        self._conditional_headers: dict[str, dict[str, str]] = {}
        self._feed_health: dict[str, dict[str, object]] = {}
        self._seen_entry_ids_by_feed: dict[str, OrderedDict[str, None]] = {}

    @property
    def platform(self) -> Platform:
        return Platform.RSS

    async def _fetch_raw(self) -> AsyncIterator[dict[str, Any]]:  # type: ignore[override,misc]
        feeds = self._enabled_feeds()
        # A refilled limiter acts like a new one, so dropping it changes nothing and
        # keeps the map to hosts used in about the last minute.
        limiters = self._host_limiters
        self._host_limiters = {h: lim for h, lim in limiters.items() if not lim.is_full()}
        slots = asyncio.Semaphore(self._max_concurrency)
        host_locks: dict[str, asyncio.Lock] = {}
        async with httpx.AsyncClient(timeout=self._fetch_timeout) as client:

            async def get(url: str, headers: dict[str, str]) -> httpx.Response:
                # One request in flight per host, paced by that host's limiter, as
                # in the sequential loop; different hosts proceed in parallel.
                host = urlsplit(url).netloc.lower()
                async with host_locks.setdefault(host, asyncio.Lock()):
                    await self._limiter_for(host).acquire()
                    async with slots:
                        return await client.get(url, headers=headers)

            # Prefetched content by entry. The entry is kept with its task so its id
            # can't be reused by another entry while the key is in the map.
            articles: dict[int, tuple[Any, asyncio.Task[tuple[str, str]]]] = {}

            def prefetch(feed: Feed, entry: Any, url: str) -> None:
                if id(entry) not in articles:
                    task = asyncio.create_task(self._resolve_content(get, feed, entry, url))
                    articles[id(entry)] = (entry, task)

            async def resolve(feed: Feed, entry: Any, url: str) -> tuple[str, str]:
                # Taken out of the map, so yielded content isn't held to the cycle's end.
                _, task = articles.pop(id(entry), (None, None))
                if task is None:
                    return await self._resolve_content(get, feed, entry, url)
                return await task

            async def fetch(feed: Feed) -> _FeedOutcome:
                outcome = await self._fetch_feed(get, feed)
                if outcome[1] is not None:
                    # Start this feed's articles now, not after the slowest feed lands.
                    # The in-order pass below may still skip one (another feed claimed
                    # its URL first): that download is wasted, the result unchanged.
                    with contextlib.suppress(Exception):
                        for entry, url in self._likely_picks(feed, outcome[1]):
                            prefetch(feed, entry, url)
                return outcome

            # Feeds download concurrently: a stalled feed costs its own timeout
            # instead of delaying every feed queued behind it.
            pending = deque((feed, asyncio.create_task(fetch(feed))) for feed in feeds)
            try:
                # The sequential loop runs unchanged, in feed order, awaiting each
                # feed and its prefetched content: same picks, dedup, seen-entry
                # cache, health and per-feed error handling as one feed at a time.
                # A feed leaves ``pending`` when reached, so its body isn't held after.
                seen_urls: set[str] = set()
                while pending:
                    feed, fetching = pending.popleft()
                    response, entries, status, error = await fetching
                    if response is not None:
                        self._store_conditional_headers(feed, response)
                    if entries is None:
                        self._mark_feed_health(feed, status, error)
                        if status == "error":
                            logger.warning("RSS feed fetch failed for %s: %s", feed.slug, error)
                        continue
                    try:
                        async for raw in self._feed_entries(feed, entries, seen_urls, resolve):
                            yield raw
                    except Exception as exc:
                        self._mark_feed_health(feed, "error", str(exc))
                        logger.warning("RSS feed fetch failed for %s: %s", feed.slug, exc)
                        continue
            finally:
                leftovers = [task for _, task in (*pending, *articles.values())]
                for task in leftovers:
                    task.cancel()  # unused fetches; a no-op on finished ones
                await asyncio.gather(*leftovers, return_exceptions=True)

    def _limiter_for(self, host: str) -> FeedRateLimiter:
        if self._shared_limiter is not None:
            return self._shared_limiter
        limiter = self._host_limiters.get(host)
        if limiter is None:
            limiter = self._host_limiters[host] = RateLimiter(rate=self._rate_limiter.rate)
        return limiter

    async def _fetch_feed(
        self,
        get: _Get,
        feed: Feed,
    ) -> _FeedOutcome:
        """Download and parse one feed; no entries on failure.

        Returns the response once it passed ``raise_for_status`` so the caller can
        store its conditional headers when it gets to this feed, as before.
        """
        ok = None
        try:
            response = await get(feed.url, self._request_headers(feed))
            if response.status_code == 304:
                return None, None, "not_modified", None
            response.raise_for_status()
            ok = response
            parsed = await asyncio.to_thread(feedparser.parse, response.text)
        except Exception as exc:
            return ok, None, "error", str(exc)

        entries = parsed.get("entries", [])
        if not entries and (parsed.bozo or not parsed.get("feed")):
            error = (
                str(parsed.bozo_exception)
                if parsed.bozo
                else "Parsed response did not contain feed metadata or entries"
            )
            return ok, None, "parse_failure", error
        return ok, entries, "ok", None

    def _likely_picks(self, feed: Feed, entries: list[Any]) -> list[tuple[Any, str]]:
        """Entries ``_feed_entries`` will most likely take from this feed, read-only.

        Ignores URLs other feeds may claim first; prefetching uses it.
        """
        seen_ids = self._seen_entry_ids_by_feed.get(feed.slug, {})
        picks: list[tuple[Any, str]] = []
        urls: set[str] = set()
        for entry in entries:
            if len(picks) >= self._max_items_per_feed:
                break
            url = self._entry_url(entry)
            if not url or url in urls or not self._entry_is_recent(entry):
                continue
            if self._entry_identity(entry, url) in seen_ids:
                continue
            urls.add(url)
            picks.append((entry, url))
        return picks

    async def _feed_entries(
        self,
        feed: Feed,
        entries: list[Any],
        seen_urls: set[str],
        resolve: Callable[[Feed, Any, str], Awaitable[tuple[str, str]]],
    ) -> AsyncIterator[dict[str, Any]]:
        yielded = 0

        for entry in entries:
            if yielded >= self._max_items_per_feed:
                break
            url = self._entry_url(entry)
            if not url or url in seen_urls:
                continue
            if not self._entry_is_recent(entry):
                continue
            entry_id = self._entry_identity(entry, url)
            seen_ids = self._seen_entry_ids_by_feed.setdefault(feed.slug, OrderedDict())
            if entry_id in seen_ids:
                seen_ids.move_to_end(entry_id)
                continue

            content, content_mode = await resolve(feed, entry, url)
            seen_urls.add(url)
            self._remember_entry_id(feed.slug, entry_id)
            yielded += 1
            yield {
                "feed": feed,
                "entry": entry,
                "url": url,
                "content": content,
                "content_mode": content_mode,
                "fetched_at": self._now(),
                "feed_health": self._feed_health.get(feed.slug, {"status": "ok"}),
            }
        self._mark_feed_health(feed, "ok", document_count=yielded)

    def _transform(self, raw: dict[str, Any]) -> NormalizedDocument | None:
        try:
            feed: Feed = raw["feed"]
            entry = raw["entry"]
            url = str(raw.get("url") or self._entry_url(entry))
            title = clean_text(str(entry.get("title", "")))
            content = clean_text(str(raw.get("content", "")))
            if not url or not content:
                return None

            timestamp = self._parse_timestamp(entry)
            tickers = extract_tickers(f"{title}\n\n{content}")
            word_count = len(content.split())
            raw_entry = dict(entry)

            return NormalizedDocument(
                id=f"rss_{stable_hash(url)}",
                platform=Platform.RSS,
                url=url,
                timestamp=timestamp,
                fetched_at=raw.get("fetched_at") or self._now(),
                author_id=feed.slug,
                author_name=feed.name,
                author_verified=feed.authority in {"high", "primary", "official"},
                content=content,
                content_type="article",
                title=title or None,
                engagement=EngagementMetrics(read_time_minutes=round(word_count / 200.0, 1)),
                tickers_mentioned=tickers,
                raw_data={
                    "feed": feed.to_metadata(),
                    "feed_health": dict(raw.get("feed_health") or {}),
                    "content_mode": raw.get("content_mode", "feed"),
                    "entry": raw_entry,
                },
            )
        except Exception as exc:
            logger.debug("Failed to transform RSS entry: %s", exc)
            return None

    async def _resolve_content(
        self,
        get: _Get,
        feed: Feed,
        entry: Any,
        url: str,
    ) -> tuple[str, str]:
        fallback = await asyncio.to_thread(self._entry_feed_content, entry)
        if not (feed.full_text and self._full_text_enabled and url):
            return fallback, "feed"

        try:
            response = await get(url, {"User-Agent": _USER_AGENT})
            response.raise_for_status()
            article_text = await asyncio.to_thread(self._extract_article_text, response.text)
            if article_text:
                return article_text, "article_full_text"
        except Exception as exc:
            logger.debug("RSS full-text extraction failed for %s %s: %s", feed.slug, url, exc)

        return fallback, "feed_fallback"

    def _entry_feed_content(self, entry: Any) -> str:
        for content_item in entry.get("content", []) or []:
            value = content_item.get("value") if isinstance(content_item, dict) else None
            if value:
                return self._clean_html_content(str(value))
        for field in ("summary", "description", "subtitle"):
            value = entry.get(field)
            if value:
                return self._clean_html_content(str(value))
        return clean_text(str(entry.get("title", "")))

    def _extract_article_text(self, html_content: str) -> str:
        soup = BeautifulSoup(html_content, "html.parser")
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()
        container = soup.find("article") or soup.body or soup
        return clean_text(html.unescape(container.get_text(separator=" ")))

    def _clean_html_content(self, html_content: str) -> str:
        if not html_content:
            return ""
        soup = BeautifulSoup(html_content, "html.parser")
        text = soup.get_text(separator=" ")
        text = html.unescape(text)
        return clean_text(re.sub(r"\s+", " ", text))

    def _parse_timestamp(self, entry: Any) -> datetime:
        for field in ("published", "updated", "created"):
            value = entry.get(field)
            if value:
                parsed = self._parse_timestamp_string(str(value))
                if parsed is not None:
                    return parsed
            parsed_field = entry.get(f"{field}_parsed")
            if parsed_field:
                try:
                    return datetime.fromtimestamp(calendar.timegm(parsed_field), tz=UTC)
                except Exception:
                    continue
        return self._now()

    def _parse_timestamp_string(self, value: str) -> datetime | None:
        try:
            parsed = parsedate_to_datetime(value)
        except Exception:
            parsed = None
        if parsed is None:
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    def _entry_is_recent(self, entry: Any) -> bool:
        if self._recency_days <= 0:
            return True
        threshold = self._now() - timedelta(days=self._recency_days)
        return self._parse_timestamp(entry) >= threshold

    def _entry_url(self, entry: Any) -> str:
        link = entry.get("link")
        if link:
            return str(link)
        for link_info in entry.get("links", []) or []:
            href = link_info.get("href") if isinstance(link_info, dict) else None
            if href:
                return str(href)
        return ""

    def _entry_identity(self, entry: Any, url: str) -> str:
        for field in ("id", "guid", "link"):
            value = entry.get(field)
            if value:
                return str(value)
        return url

    def _remember_entry_id(self, feed_slug: str, entry_id: str) -> None:
        seen_ids = self._seen_entry_ids_by_feed.setdefault(feed_slug, OrderedDict())
        seen_ids[entry_id] = None
        seen_ids.move_to_end(entry_id)
        while len(seen_ids) > _MAX_SEEN_ENTRY_IDS_PER_FEED:
            seen_ids.popitem(last=False)

    def _request_headers(self, feed: Feed) -> dict[str, str]:
        headers = {"User-Agent": _USER_AGENT}
        conditional = self._conditional_headers.get(feed.slug, {})
        if conditional.get("etag"):
            headers["If-None-Match"] = conditional["etag"]
        if conditional.get("last_modified"):
            headers["If-Modified-Since"] = conditional["last_modified"]
        return headers

    def _store_conditional_headers(self, feed: Feed, response: httpx.Response) -> None:
        cached = self._conditional_headers.setdefault(feed.slug, {})
        if response.headers.get("ETag"):
            cached["etag"] = response.headers["ETag"]
        if response.headers.get("Last-Modified"):
            cached["last_modified"] = response.headers["Last-Modified"]

    def _mark_feed_health(
        self,
        feed: Feed,
        status: str,
        error: str | None = None,
        *,
        document_count: int = 0,
    ) -> None:
        now = self._now().isoformat()
        payload: dict[str, object] = {
            "slug": feed.slug,
            "name": feed.name,
            "url": feed.url,
            "category": feed.category,
            "enabled": feed.enabled,
            "status": status,
            "checked_at": now,
            "last_fetch_at": now,
            "recent_document_count": document_count,
        }
        if status in {"ok", "not_modified"}:
            payload["last_success_at"] = now
        if error:
            payload["error"] = error
            payload["last_error"] = error
            payload["last_error_at"] = now
        self._feed_health[feed.slug] = payload
        self._metrics.record_rss_feed_fetch(feed.slug, status)
        self._metrics.record_rss_feed_documents(feed.slug, document_count)

    def feed_health_snapshots(self) -> list[dict[str, object]]:
        """Return latest per-feed health snapshots for persistence/API surfaces."""
        return [dict(snapshot) for snapshot in self._feed_health.values()]

    def _enabled_feeds(self) -> list[Feed]:
        return [feed for feed in self._feeds if feed.enabled]

    async def health_check(self) -> bool:
        return bool(self._enabled_feeds())
