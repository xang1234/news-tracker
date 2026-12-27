"""
Ingestion service - fetches documents from platform adapters.

Runs continuously, polling adapters at configured intervals and
publishing documents to the Redis queue for processing.

Features:
- Concurrent adapter execution
- Graceful shutdown
- Health monitoring
- Metrics collection
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import structlog

from src.config.feeds import FEEDS, Feed
from src.config.settings import get_settings
from src.ingestion.base_adapter import BaseAdapter
from src.ingestion.feed_adapter import FeedAdapter
from src.ingestion.mock_adapter import create_mock_adapters
from src.ingestion.news_adapter import NewsAdapter
from src.ingestion.queue import DocumentQueue
from src.ingestion.reddit_adapter import RedditAdapter
from src.ingestion.schemas import NormalizedDocument, Platform
from src.ingestion.substack_adapter import SubstackAdapter
from src.ingestion.twitter_adapter import TwitterAdapter
from src.observability.metrics import get_metrics

if TYPE_CHECKING:
    from src.storage.repository import DocumentRepository

logger = structlog.get_logger(__name__)


class IngestionConfigurationError(RuntimeError):
    """Raised when ingestion is started without a usable real-source configuration."""


def _has_selected_sources(sources: Sequence[object] | None) -> bool:
    """Treat explicit empty source overrides as a disabled platform selection."""
    return sources is None or len(sources) > 0


class IngestionService:
    """
    Service that orchestrates document ingestion from all platforms.

    Runs adapters concurrently and publishes documents to Redis queue.
    Handles graceful shutdown and error recovery.

    Usage:
        service = IngestionService()
        await service.start()  # Runs until stopped
    """

    def __init__(
        self,
        adapters: dict[Platform, BaseAdapter] | None = None,
        queue: DocumentQueue | None = None,
        use_mock: bool = False,
        twitter_sources: list[str] | None = None,
        reddit_sources: list[str] | None = None,
        substack_sources: list[tuple[str, str, str]] | None = None,
        rss_feeds: list[Feed] | None = None,
        rss_health_sink: Callable[[str, dict[str, object]], Awaitable[bool]] | None = None,
        repository: "DocumentRepository | None" = None,
    ):
        """
        Initialize ingestion service.

        Args:
            adapters: Platform adapters (or auto-create from config)
            queue: Document queue (or create from config)
            use_mock: Use mock adapters instead of real APIs
            twitter_sources: Override Twitter usernames (from sources DB)
            reddit_sources: Override subreddit names (from sources DB)
            substack_sources: Override Substack publications as (slug, name, desc) tuples
            rss_feeds: Override RSS/Atom feeds (from sources DB)
            rss_health_sink: Optional callback for persisting RSS per-feed health
            repository: Lets each cycle skip docs whose exact content is already
                stored (None publishes everything)
        """
        settings = get_settings()

        self._poll_interval = settings.poll_interval_seconds
        self._running = False
        self._tasks: list[asyncio.Task[None]] = []
        self._metrics = get_metrics()
        self._rss_health_sink = rss_health_sink
        self._repository = repository

        # Initialize queue
        self._queue = queue or DocumentQueue()

        # Initialize adapters
        if adapters:
            self._adapters = adapters
        elif use_mock:
            self._adapters = cast(dict[Platform, BaseAdapter], create_mock_adapters())
        else:
            self._adapters = self._create_adapters(
                settings,
                twitter_sources=twitter_sources,
                reddit_sources=reddit_sources,
                substack_sources=substack_sources,
                rss_feeds=rss_feeds,
            )

        if not self._adapters and not use_mock:
            raise IngestionConfigurationError(
                "No ingestion sources are configured. Set real source credentials "
                "or run with --mock for synthetic data."
            )

        logger.info(
            "Ingestion service initialized",
            adapters=list(self._adapters.keys()),
            poll_interval=self._poll_interval,
        )

    def _create_adapters(
        self,
        settings: Any,
        *,
        twitter_sources: list[str] | None = None,
        reddit_sources: list[str] | None = None,
        substack_sources: list[tuple[str, str, str]] | None = None,
        rss_feeds: list[Feed] | None = None,
    ) -> dict[Platform, BaseAdapter]:
        """Create adapters based on available configuration.

        When source lists are provided (from the sources DB), they override
        the hardcoded defaults. Pass None to use adapter defaults.
        """
        adapters: dict[Platform, BaseAdapter] = {}

        # Twitter (official API primary with optional xui fallback)
        if (settings.twitter_configured or settings.xui_configured) and _has_selected_sources(
            twitter_sources,
        ):
            kwargs = {"rate_limit": settings.twitter_rate_limit}
            if twitter_sources is not None:
                kwargs["xui_usernames"] = twitter_sources
            adapters[Platform.TWITTER] = TwitterAdapter(**kwargs)
            if settings.twitter_configured and settings.xui_configured:
                logger.info("Twitter adapter enabled (API primary, xui fallback)")
            elif settings.twitter_configured:
                logger.info("Twitter adapter enabled (API only)")
            else:
                logger.info("Twitter adapter enabled (xui only)")
        elif settings.twitter_configured or settings.xui_configured:
            logger.info("Twitter adapter disabled (no active sources configured)")

        # Reddit
        if settings.reddit_configured and _has_selected_sources(reddit_sources):
            kwargs = {"rate_limit": settings.reddit_rate_limit}
            if reddit_sources is not None:
                kwargs["subreddits"] = reddit_sources
            adapters[Platform.REDDIT] = RedditAdapter(**kwargs)
            logger.info("Reddit adapter enabled")
        elif settings.reddit_configured:
            logger.info("Reddit adapter disabled (no active sources configured)")

        # Substack (always available - uses public RSS)
        if _has_selected_sources(substack_sources):
            kwargs = {"rate_limit": settings.substack_rate_limit}
            if substack_sources is not None:
                kwargs["publications"] = substack_sources
            adapters[Platform.SUBSTACK] = SubstackAdapter(**kwargs)
            logger.info("Substack adapter enabled")
        else:
            logger.info("Substack adapter disabled (no active sources configured)")

        # News APIs
        if settings.news_api_configured:
            adapters[Platform.NEWS] = NewsAdapter(
                rate_limit=settings.news_rate_limit,
            )
            logger.info("News adapter enabled")

        # RSS/Atom feeds. DB-backed sources override the static seed catalog.
        configured_rss_feeds = FEEDS if rss_feeds is None else rss_feeds
        active_rss_feeds = [feed for feed in configured_rss_feeds if feed.enabled]
        if getattr(settings, "rss_enabled", False) and active_rss_feeds:
            adapters[Platform.RSS] = FeedAdapter(
                feeds=active_rss_feeds,
                rate_limit=getattr(settings, "rss_rate_limit", 20),
                max_items_per_feed=getattr(settings, "rss_max_items_per_feed", 50),
                recency_days=getattr(settings, "rss_recency_days", 7),
                fetch_timeout=getattr(settings, "rss_fetch_timeout", 15.0),
                full_text_enabled=getattr(settings, "rss_full_text_enabled", True),
            )
            logger.info("RSS/Atom adapter enabled")
        elif getattr(settings, "rss_enabled", False):
            logger.info("RSS/Atom adapter disabled (no enabled feeds configured)")

        # Normal startup should never silently switch to mock adapters.
        if not adapters:
            raise IngestionConfigurationError(
                "No ingestion sources are configured. Set real source credentials "
                "or run with --mock for synthetic data."
            )

        return adapters

    async def start(self) -> None:
        """
        Start the ingestion service.

        Runs until stop() is called or a fatal error occurs.
        """
        self._running = True

        logger.info("Starting ingestion service")

        # Connect to queue
        await self._queue.connect()

        try:
            # Create tasks for each adapter
            self._tasks = [
                asyncio.create_task(
                    self._run_adapter(platform, adapter),
                    name=f"adapter_{platform.value}",
                )
                for platform, adapter in self._adapters.items()
            ]

            # Wait for all tasks
            await asyncio.gather(*self._tasks, return_exceptions=True)

        except asyncio.CancelledError:
            logger.info("Ingestion service cancelled")
        except Exception as e:
            logger.error("Ingestion service error", error=str(e))
            raise
        finally:
            await self._cleanup()

    async def stop(self) -> None:
        """Stop the ingestion service gracefully."""
        logger.info("Stopping ingestion service")
        self._running = False

        # Cancel all tasks
        for task in self._tasks:
            task.cancel()

        # Wait for cancellation
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _cleanup(self) -> None:
        """Clean up resources."""
        await self._queue.close()
        self._tasks.clear()
        logger.info("Ingestion service cleaned up")

    async def _run_adapter(
        self,
        platform: Platform,
        adapter: BaseAdapter,
    ) -> None:
        """
        Run a single adapter in a loop.

        Args:
            platform: Platform being polled
            adapter: Adapter instance
        """
        logger.info("Starting adapter", platform=platform.value)

        while self._running:
            start_time = time.monotonic()

            try:
                # Check adapter health
                healthy = await adapter.health_check()
                self._metrics.set_adapter_health(platform, healthy)

                if not healthy:
                    logger.warning(
                        "Adapter health check failed",
                        platform=platform.value,
                    )
                    await asyncio.sleep(self._resolve_adapter_poll_interval(adapter))
                    continue

                # Fetch documents
                docs: list[NormalizedDocument] = []
                try:
                    async for doc in adapter.fetch():
                        docs.append(doc)
                finally:
                    published = await self._publish_unstored(docs)
                doc_count = len(docs)

                # Record metrics
                elapsed = time.monotonic() - start_time
                self._metrics.record_ingestion(
                    platform=platform,
                    count=doc_count,
                    latency=elapsed,
                )
                await self._publish_rss_health(platform, adapter)

                logger.info(
                    "Adapter fetch completed",
                    platform=platform.value,
                    documents=doc_count,
                    published=published,
                    elapsed_seconds=round(elapsed, 2),
                )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(
                    "Adapter error",
                    platform=platform.value,
                    error=str(e),
                )
                self._metrics.record_error(platform, type(e).__name__)

            # Wait before next poll
            await asyncio.sleep(self._resolve_adapter_poll_interval(adapter))

        logger.info("Adapter stopped", platform=platform.value)

    async def _publish_unstored(self, docs: list[NormalizedDocument]) -> int:
        """Publish the docs whose exact content isn't stored yet; return how many.

        Adapters return their latest N items every poll, so at a 60 s poll almost
        every doc is one an earlier cycle stored. Processing writes nothing for
        those, so they are not worth an XADD of the whole document. A doc that
        was published but never stored (trimmed, dead-lettered, filtered) has no
        stored fingerprint and is published again, as before. A failed lookup
        publishes everything.
        """
        if self._repository is not None and docs:
            from src.ingestion.deduplication import SharedDeduplicator

            prints = [SharedDeduplicator.build_exact_fingerprint(doc) for doc in docs]
            try:
                stored = await self._repository.existing_exact_fingerprints(list(set(prints)))
            except Exception as e:
                logger.warning("Stored-doc lookup failed, publishing all", error=str(e))
                stored = set()
            docs = [doc for doc, fp in zip(docs, prints, strict=True) if fp not in stored]
        for doc in docs:
            await self._queue.publish(doc)
        return len(docs)

    def _resolve_adapter_poll_interval(self, adapter: BaseAdapter) -> float:
        """
        Resolve dynamic poll interval for an adapter.

        Adapters may expose `next_poll_delay_seconds(default_interval)` to
        implement per-platform jitter/backoff without affecting global polling.
        """
        default_interval = float(self._poll_interval)
        resolver = getattr(adapter, "next_poll_delay_seconds", None)
        if not callable(resolver):
            return default_interval

        try:
            resolved = float(resolver(default_interval))
        except Exception as exc:
            logger.warning(
                "Adapter poll delay resolver failed; using default",
                adapter=getattr(adapter, "name", adapter.__class__.__name__),
                error=str(exc),
            )
            return default_interval

        if resolved <= 0:
            return default_interval
        return resolved

    async def run_once(self) -> dict[Platform, int]:
        """
        Run one ingestion cycle for all adapters.

        Useful for testing or manual triggers.

        Returns:
            Dictionary of platform -> document count
        """
        results = {}

        await self._queue.connect()

        try:
            for platform, adapter in self._adapters.items():
                docs: list[NormalizedDocument] = []
                try:
                    try:
                        async for doc in adapter.fetch():
                            docs.append(doc)
                    finally:
                        await self._publish_unstored(docs)
                except Exception as e:
                    logger.error(
                        "Adapter error in run_once",
                        platform=platform.value,
                        error=str(e),
                    )
                results[platform] = len(docs)
                await self._publish_rss_health(platform, adapter)
        finally:
            await self._queue.close()

        return results

    async def _publish_rss_health(self, platform: Platform, adapter: BaseAdapter) -> None:
        """Persist RSS per-feed health snapshots when the adapter exposes them."""
        if platform is not Platform.RSS or self._rss_health_sink is None:
            return

        snapshot_reader = getattr(adapter, "feed_health_snapshots", None)
        if not callable(snapshot_reader):
            return

        try:
            snapshots = list(snapshot_reader())
        except Exception as exc:
            logger.warning("RSS health snapshots unavailable", error=str(exc))
            return

        for snapshot in snapshots:
            slug = snapshot.get("slug")
            if isinstance(slug, str) and slug:
                try:
                    await self._rss_health_sink(slug, snapshot)
                except Exception as exc:
                    logger.warning("RSS health persistence failed", feed=slug, error=str(exc))

    @property
    def is_running(self) -> bool:
        """Check if service is running."""
        return self._running

    async def health_check(self) -> dict[str, Any]:
        """
        Check health of the ingestion service.

        Returns:
            Dictionary with health status
        """
        adapter_health = {}
        for platform, adapter in self._adapters.items():
            try:
                adapter_health[platform.value] = await adapter.health_check()
            except Exception:
                adapter_health[platform.value] = False

        queue_healthy = await self._queue.health_check()

        return {
            "running": self._running,
            "queue_healthy": queue_healthy,
            "adapters": adapter_health,
            "active_tasks": len([t for t in self._tasks if not t.done()]),
        }
