"""Point-in-time data retrieval for backtesting.

Stateless service wrapping ThemeRepository and Database to provide
temporal queries that respect ingestion time (fetched_at) rather than
publication time (timestamp), preventing look-ahead bias.
"""

import json
import logging
from datetime import date, datetime, timedelta
from typing import Any, Protocol

import numpy as np

from src.filing.sec_delta_models import SECFilingDeltaEvent
from src.filing.sec_delta_repository import SECFilingDeltaRepository
from src.filing.sec_ownership_events import SECOwnershipEvent, SECOwnershipEventRepository
from src.market_structure import MarketStructureEvent, MarketStructureEventRepository
from src.storage.database import Database
from src.themes.repository import ThemeRepository
from src.themes.schemas import Theme, ThemeMetrics

logger = logging.getLogger(__name__)

# Shared placeholder centroid for bulk-loaded backtest themes that never
# access the 768-dim embedding vector.
_EMPTY_CENTROID = np.zeros(0, dtype=np.float32)


class SecDeltaEventReader(Protocol):
    async def list_events_as_of(
        self,
        cik: str,
        *,
        as_of: datetime,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[SECFilingDeltaEvent]:
        """Return SEC delta events available at a point in time."""
        ...


class SecOwnershipEventReader(Protocol):
    async def list_events(
        self,
        *,
        issuer_cik: str | None = None,
        filer_cik: str | None = None,
        as_of: datetime | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[SECOwnershipEvent]:
        """Return SEC ownership events available at a point in time."""
        ...


class MarketStructureEventReader(Protocol):
    async def list_events(
        self,
        *,
        symbol: str | None = None,
        cusip: str | None = None,
        as_of: datetime | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[MarketStructureEvent]:
        """Return market-structure events available at a point in time."""
        ...


class PointInTimeService:
    """Retrieves data as it existed at any historical point.

    All queries filter on ingestion time (fetched_at) or creation time,
    and respect soft-deleted themes via the deleted_at column.
    """

    def __init__(
        self,
        database: Database,
        theme_repo: ThemeRepository,
        sec_delta_repo: SecDeltaEventReader | None = None,
        sec_ownership_repo: SecOwnershipEventReader | None = None,
        market_structure_repo: MarketStructureEventReader | None = None,
    ) -> None:
        self._db = database
        self._theme_repo = theme_repo
        self._sec_delta_repo = sec_delta_repo or SECFilingDeltaRepository(database)
        self._sec_ownership_repo = sec_ownership_repo or SECOwnershipEventRepository(database)
        self._market_structure_repo = market_structure_repo or MarketStructureEventRepository(
            database
        )

    async def get_themes_as_of(
        self,
        as_of: datetime,
        lifecycle_stages: list[str] | None = None,
        limit: int = 100,
    ) -> list[Theme]:
        """Get themes that were active at a specific point in time.

        A theme is "active at time T" if:
        - created_at <= T, AND
        - (deleted_at IS NULL OR deleted_at > T)

        Args:
            as_of: Point in time to query.
            lifecycle_stages: Optional lifecycle stage filter.
            limit: Maximum themes to return.

        Returns:
            Themes that existed at the given time, ordered by updated_at DESC.
        """
        return await self._theme_repo.get_all_as_of(
            as_of=as_of,
            lifecycle_stages=lifecycle_stages,
            limit=limit,
        )

    async def preload_themes_window(
        self,
        max_as_of: datetime,
        lifecycle_stages: list[str] | None = None,
    ) -> list[Theme]:
        """Bulk-load all themes created on or before ``max_as_of`` without centroids.

        Omits the 768-dim ``centroid`` column (unused by ranking/backtesting),
        preserving ``ORDER BY updated_at DESC`` and temporal metadata
        (``created_at``, ``deleted_at``) so callers can filter point-in-time
        active themes in memory with zero look-ahead bias.
        """
        if lifecycle_stages:
            sql = """
                SELECT theme_id, name, description, top_keywords, top_tickers,
                       top_entities, document_count, lifecycle_stage,
                       created_at, updated_at, metadata, deleted_at
                FROM themes
                WHERE created_at <= $1
                  AND lifecycle_stage = ANY($2)
                ORDER BY updated_at DESC
            """
            rows = await self._db.fetch(sql, max_as_of, lifecycle_stages)
        else:
            sql = """
                SELECT theme_id, name, description, top_keywords, top_tickers,
                       top_entities, document_count, lifecycle_stage,
                       created_at, updated_at, metadata, deleted_at
                FROM themes
                WHERE created_at <= $1
                ORDER BY updated_at DESC
            """
            rows = await self._db.fetch(sql, max_as_of)

        themes: list[Theme] = []
        for row in rows:
            top_entities = row["top_entities"]
            if isinstance(top_entities, str):
                top_entities = json.loads(top_entities)
            elif top_entities is None:
                top_entities = []

            metadata = row["metadata"]
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            elif metadata is None:
                metadata = {}
            elif not isinstance(metadata, dict):
                metadata = dict(metadata)

            themes.append(
                Theme(
                    theme_id=row["theme_id"],
                    name=row["name"],
                    centroid=_EMPTY_CENTROID,
                    top_keywords=list(row["top_keywords"] or []),
                    top_tickers=list(row["top_tickers"] or []),
                    lifecycle_stage=row["lifecycle_stage"],
                    document_count=row["document_count"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    description=row["description"],
                    top_entities=top_entities,
                    metadata=metadata,
                    deleted_at=row["deleted_at"],
                )
            )
        return themes

    async def preload_metrics_window(
        self,
        start: date,
        end: date,
    ) -> dict[str, tuple[list[date], list[ThemeMetrics]]]:
        """Bulk-load daily theme_metrics for [start, end] indexed for bisect lookups.

        Returns:
            Dict mapping theme_id -> (sorted_dates, aligned_metrics) ordered ASC.
        """
        sql = """
            SELECT theme_id, date, document_count, weighted_volume,
                   sentiment_score, volume_zscore, velocity,
                   acceleration, avg_authority, bullish_ratio
            FROM theme_metrics
            WHERE date >= $1 AND date <= $2
            ORDER BY theme_id, date ASC
        """
        rows = await self._db.fetch(sql, start, end)
        dates_by_theme: dict[str, list[date]] = {}
        objs_by_theme: dict[str, list[ThemeMetrics]] = {}
        for row in rows:
            tid = row["theme_id"]
            dates_by_theme.setdefault(tid, []).append(row["date"])
            objs_by_theme.setdefault(tid, []).append(
                ThemeMetrics(
                    theme_id=tid,
                    date=row["date"],
                    document_count=row["document_count"],
                    weighted_volume=row["weighted_volume"],
                    sentiment_score=row["sentiment_score"],
                    volume_zscore=row["volume_zscore"],
                    velocity=row["velocity"],
                    acceleration=row["acceleration"],
                    avg_authority=row["avg_authority"],
                    bullish_ratio=row["bullish_ratio"],
                )
            )
        return {
            tid: (dates_by_theme[tid], objs_by_theme[tid])
            for tid in dates_by_theme
        }

    async def get_documents_as_of(
        self,
        as_of: datetime,
        since: datetime | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Get documents that had been ingested by a specific point in time.

        Filters on fetched_at (ingestion time), NOT timestamp (publication time),
        to prevent look-ahead bias in backtesting.

        Args:
            as_of: Only include documents fetched on or before this time.
            since: Optional lower bound on fetched_at.
            limit: Maximum documents to return.

        Returns:
            List of lightweight document dicts (id, content, embedding,
            authority_score, sentiment, theme_ids, fetched_at).
        """
        conditions = ["fetched_at <= $1", "embedding IS NOT NULL"]
        params: list[Any] = [as_of]
        idx = 2

        if since:
            conditions.append(f"fetched_at >= ${idx}")
            params.append(since)
            idx += 1

        where = " AND ".join(conditions)
        sql = f"""
            SELECT id, content, embedding, authority_score, sentiment,
                   theme_ids, fetched_at
            FROM documents
            WHERE {where}
            ORDER BY fetched_at DESC
            LIMIT ${idx}
        """
        params.append(limit)

        rows = await self._db.fetch(sql, *params)

        results = []
        for row in rows:
            import json

            sentiment = row.get("sentiment")
            if isinstance(sentiment, str):
                sentiment = json.loads(sentiment)

            embedding = row.get("embedding")
            if isinstance(embedding, str):
                embedding = [float(x) for x in embedding.strip("[]").split(",")]
            elif isinstance(embedding, list):
                pass
            else:
                embedding = None

            results.append(
                {
                    "id": row["id"],
                    "content": row["content"],
                    "embedding": embedding,
                    "authority_score": row.get("authority_score"),
                    "sentiment": sentiment,
                    "theme_ids": list(row.get("theme_ids", [])),
                    "fetched_at": row["fetched_at"],
                }
            )

        return results

    async def get_metrics_as_of(
        self,
        theme_id: str,
        as_of: datetime,
        lookback_days: int = 30,
    ) -> list[ThemeMetrics]:
        """Get theme metrics up to a specific point in time.

        Args:
            theme_id: Theme identifier.
            as_of: Upper bound date (inclusive).
            lookback_days: Number of days to look back.

        Returns:
            ThemeMetrics rows within the lookback window, ordered by date ASC.
        """
        start = (as_of - timedelta(days=lookback_days)).date()
        end = as_of.date()
        return await self._theme_repo.get_metrics_range(
            theme_id=theme_id,
            start=start,
            end=end,
        )

    async def get_theme_centroids_as_of(
        self,
        as_of: datetime,
    ) -> dict[str, list[float]]:
        """Get centroid vectors for all themes active at a point in time.

        Args:
            as_of: Point in time to query.

        Returns:
            Dict mapping theme_id to centroid as list of floats.
        """
        themes = await self.get_themes_as_of(as_of=as_of, limit=10000)
        return {t.theme_id: t.centroid.tolist() for t in themes}

    async def get_sec_delta_events_as_of(
        self,
        cik: str,
        *,
        as_of: datetime,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[SECFilingDeltaEvent]:
        """Get SEC filing-delta events available at a specific point in time.

        Filters on ``available_at`` through SECFilingDeltaRepository so
        backtests replay only issuer facts known by the historical clock.
        """
        return await self._sec_delta_repo.list_events_as_of(
            cik,
            as_of=as_of,
            event_type=event_type,
            limit=limit,
        )

    async def get_sec_ownership_events_as_of(
        self,
        *,
        issuer_cik: str | None = None,
        filer_cik: str | None = None,
        as_of: datetime,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[SECOwnershipEvent]:
        """Get SEC ownership events known at a specific point in time."""
        return await self._sec_ownership_repo.list_events(
            issuer_cik=issuer_cik,
            filer_cik=filer_cik,
            as_of=as_of,
            event_type=event_type,
            limit=limit,
        )

    async def get_market_structure_events_as_of(
        self,
        *,
        symbol: str | None = None,
        cusip: str | None = None,
        as_of: datetime,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[MarketStructureEvent]:
        """Get market-structure events known at a specific point in time."""
        return await self._market_structure_repo.list_events(
            symbol=symbol,
            cusip=cusip,
            as_of=as_of,
            event_type=event_type,
            limit=limit,
        )
