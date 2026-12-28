"""Tests for entity-related repository methods.

These test the SQL query construction and parameter handling of
DocumentRepository entity methods using a mocked asyncpg database.
"""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from src.storage.repository import DocumentRepository


@pytest.fixture
def mock_db():
    """Mock Database with asyncpg-like interface."""
    db = AsyncMock()
    db.fetch = AsyncMock(return_value=[])
    db.fetchval = AsyncMock(return_value=0)
    db.fetchrow = AsyncMock(return_value=None)
    db.execute = AsyncMock(return_value="UPDATE 0")
    return db


@pytest.fixture
def repo(mock_db):
    """DocumentRepository with mocked database."""
    return DocumentRepository(mock_db)


# ── list_entities ────────────────────────────────


class TestListEntities:
    """Tests for list_entities method."""

    @pytest.mark.asyncio
    async def test_empty_result(self, repo, mock_db):
        mock_db.fetch.return_value = []
        mock_db.fetchval.return_value = 0

        entities, total = await repo.list_entities()
        assert entities == []
        assert total == 0

    @pytest.mark.asyncio
    async def test_returns_entities(self, repo, mock_db):
        mock_db.fetchval.return_value = 2
        mock_db.fetch.return_value = [
            {
                "type": "COMPANY",
                "normalized": "NVIDIA",
                "mention_count": 42,
                "first_seen": datetime(2026, 1, 1, tzinfo=UTC),
                "last_seen": datetime(2026, 2, 5, tzinfo=UTC),
            },
            {
                "type": "TICKER",
                "normalized": "NVDA",
                "mention_count": 30,
                "first_seen": datetime(2026, 1, 5, tzinfo=UTC),
                "last_seen": datetime(2026, 2, 4, tzinfo=UTC),
            },
        ]

        entities, total = await repo.list_entities(limit=50, offset=0)
        assert total == 2
        assert len(entities) == 2
        assert entities[0]["normalized"] == "NVIDIA"

    @pytest.mark.asyncio
    async def test_with_type_filter(self, repo, mock_db):
        mock_db.fetchval.return_value = 0
        mock_db.fetch.return_value = []

        await repo.list_entities(entity_type="COMPANY")
        # Verify the SQL includes the entity_type filter
        call_args = mock_db.fetch.call_args
        sql = call_args[0][0]
        assert "entity_type" in sql.lower() or "type" in sql.lower()

    @pytest.mark.asyncio
    async def test_with_search(self, repo, mock_db):
        mock_db.fetchval.return_value = 0
        mock_db.fetch.return_value = []

        await repo.list_entities(search="nvidia")
        # Verify a query was made (search produces ILIKE filter)
        assert mock_db.fetch.called

    @pytest.mark.asyncio
    async def test_sort_by_recent(self, repo, mock_db):
        mock_db.fetchval.return_value = 0
        mock_db.fetch.return_value = []

        await repo.list_entities(sort="recent")
        assert mock_db.fetch.called


# ── get_entity_detail ────────────────────────────


class TestGetEntityDetail:
    """Tests for get_entity_detail method."""

    @pytest.mark.asyncio
    async def test_not_found(self, repo, mock_db):
        mock_db.fetchrow.return_value = None

        result = await repo.get_entity_detail("COMPANY", "NONEXISTENT")
        assert result is None

    @pytest.mark.asyncio
    async def test_found(self, repo, mock_db):
        mock_db.fetchrow.return_value = {
            "type": "COMPANY",
            "normalized": "NVIDIA",
            "mention_count": 42,
            "first_seen": datetime(2026, 1, 1, tzinfo=UTC),
            "last_seen": datetime(2026, 2, 5, tzinfo=UTC),
        }
        mock_db.fetch.return_value = [
            {"platform": "twitter", "count": 20},
            {"platform": "newsfilter", "count": 22},
        ]

        result = await repo.get_entity_detail("COMPANY", "NVIDIA")
        assert result is not None
        assert result["mention_count"] == 42
        assert result["platforms"]["twitter"] == 20


# ── get_entity_sentiment ─────────────────────────


class TestGetEntitySentiment:
    """Tests for get_entity_sentiment method."""

    @pytest.mark.asyncio
    async def test_no_data(self, repo, mock_db):
        mock_db.fetchrow.return_value = None

        result = await repo.get_entity_sentiment("COMPANY", "NONEXISTENT")
        assert result is None

    @pytest.mark.asyncio
    async def test_with_data(self, repo, mock_db):
        # Single fetchrow returns all columns including recent_avg/baseline_avg
        mock_db.fetchrow.return_value = {
            "avg_score": 0.352,
            "pos_count": 20,
            "neg_count": 5,
            "neu_count": 10,
            "recent_avg": 0.45,
            "baseline_avg": 0.30,
        }

        result = await repo.get_entity_sentiment("COMPANY", "NVIDIA")
        assert result is not None
        assert result["avg_score"] == 0.352
        assert result["pos_count"] == 20
        assert result["trend"] == "improving"


def _sentiment(label: str, pos: float, neg: float) -> dict:
    """A sentiment payload shaped like the sentiment worker's (doc or entity level)."""
    return {
        "label": label,
        "confidence": 0.9,
        "scores": {"positive": pos, "negative": neg, "neutral": round(1 - pos - neg, 4)},
    }


@pytest.mark.integration
async def test_entity_sentiment_reads_what_the_sentiment_worker_writes(pg):
    """Each doc counts once: its own score for the entity when scored, else the doc's."""
    company = {"type": "COMPANY", "normalized": "ESENT_CO"}
    scored = {"entity": "ESENT_CO", "type": "COMPANY", **_sentiment("positive", 0.9, 0.05)}
    # Same name, other type: must not be read as the COMPANY's sentiment.
    product = {"entity": "ESENT_CO", "type": "PRODUCT", **_sentiment("positive", 0.9, 0.0)}
    now = datetime.now(UTC)
    docs = [
        # Entity scored: its entity label wins over the negative doc label.
        (
            "esent_scored",
            now - timedelta(days=1),
            {**_sentiment("negative", 0.1, 0.8), "entity_sentiments": [scored]},
        ),
        # SENTIMENT_ENABLE_ENTITY_SENTIMENT=false: no entity_sentiments, so the doc's own.
        ("esent_doc_only", now - timedelta(days=10), _sentiment("negative", 0.2, 0.7)),
        # Entity left unscored (e.g. a bad span): the doc's own.
        (
            "esent_unscored",
            now - timedelta(days=10),
            {**_sentiment("neutral", 0.1, 0.1), "entity_sentiments": [product]},
        ),
    ]
    try:
        for doc_id, ts, sentiment in docs:
            await pg.execute(
                "INSERT INTO documents (id, platform, timestamp, author_id, author_name,"
                " content, entities_mentioned, sentiment)"
                " VALUES ($1, 'news', $2, 'a', 'a', 'c', $3::jsonb, $4::jsonb)",
                doc_id,
                ts,
                json.dumps([company]),
                json.dumps(sentiment),
            )

        result = await DocumentRepository(pg).get_entity_sentiment("COMPANY", "ESENT_CO")
    finally:
        await pg.execute("DELETE FROM documents WHERE id LIKE 'esent\\_%'")

    assert result is not None
    assert (result["pos_count"], result["neg_count"], result["neu_count"]) == (1, 1, 1)
    # Mean of positive - negative, as theme metrics' sentiment_score: (0.85 - 0.5 + 0) / 3.
    assert result["avg_score"] == pytest.approx(0.35 / 3)
    # Recent 0.85 against a -0.25 baseline.
    assert result["trend"] == "improving"


# ── get_trending_entities ────────────────────────


class TestGetTrendingEntities:
    """Tests for get_trending_entities method."""

    @pytest.mark.asyncio
    async def test_empty(self, repo, mock_db):
        mock_db.fetch.return_value = []

        result = await repo.get_trending_entities()
        assert result == []

    @pytest.mark.asyncio
    async def test_with_results(self, repo, mock_db):
        mock_db.fetch.return_value = [
            {
                "type": "COMPANY",
                "normalized": "NVIDIA",
                "recent_count": 50,
                "baseline_count": 10,
                "spike_ratio": 5.0,
            },
        ]

        result = await repo.get_trending_entities(hours_recent=24, hours_baseline=168)
        assert len(result) == 1
        assert result[0]["spike_ratio"] == 5.0


# ── get_cooccurring_entities ─────────────────────


class TestGetCooccurringEntities:
    """Tests for get_cooccurring_entities method."""

    @pytest.mark.asyncio
    async def test_empty(self, repo, mock_db):
        mock_db.fetch.return_value = []

        result = await repo.get_cooccurring_entities("COMPANY", "NVIDIA")
        assert result == []

    @pytest.mark.asyncio
    async def test_with_results(self, repo, mock_db):
        mock_db.fetch.return_value = [
            {"type": "TICKER", "normalized": "NVDA", "cooccurrence_count": 30, "jaccard": 0.75},
            {"type": "COMPANY", "normalized": "AMD", "cooccurrence_count": 15, "jaccard": 0.45},
        ]

        result = await repo.get_cooccurring_entities("COMPANY", "NVIDIA", limit=20, min_count=2)
        assert len(result) == 2
        assert result[0]["jaccard"] == 0.75


# ── merge_entity ─────────────────────────────────


class TestMergeEntity:
    """Tests for merge_entity method."""

    @pytest.mark.asyncio
    async def test_no_affected_docs(self, repo, mock_db):
        # merge_entity uses fetchval (returns count from CTE)
        mock_db.fetchval.return_value = 0

        result = await repo.merge_entity(
            from_type="COMPANY",
            from_normalized="Nvidia Corp",
            to_type="COMPANY",
            to_normalized="NVIDIA",
        )
        assert result == 0

    @pytest.mark.asyncio
    async def test_affected_docs(self, repo, mock_db):
        mock_db.fetchval.return_value = 15

        result = await repo.merge_entity(
            from_type="COMPANY",
            from_normalized="Nvidia Corp",
            to_type="COMPANY",
            to_normalized="NVIDIA",
        )
        assert result == 15

    @pytest.mark.asyncio
    async def test_calls_db_fetchval(self, repo, mock_db):
        mock_db.fetchval.return_value = 3

        await repo.merge_entity("COMPANY", "Nvidia Corp", "COMPANY", "NVIDIA")
        assert mock_db.fetchval.called
        sql = mock_db.fetchval.call_args[0][0]
        assert "UPDATE" in sql or "update" in sql.lower()


# ── slim projections & batch events ──────────────


class TestSlimDocumentProjections:
    """Tests for list_documents_by_theme, list_documents_by_entity, and batch events."""

    @pytest.mark.asyncio
    async def test_list_documents_by_theme_omits_vectors_and_raw_data(self, repo, mock_db):
        mock_db.fetch.return_value = [
            {
                "id": "doc_1",
                "platform": "news",
                "title": "Title",
                "content_preview": "Preview",
                "url": "https://example.com",
                "author_name": "Author",
                "tickers": ["NVDA"],
                "authority_score": 0.8,
                "sentiment": '{"label": "positive", "confidence": 0.9}',
                "timestamp": datetime(2026, 2, 5, tzinfo=UTC),
            }
        ]

        docs = await repo.list_documents_by_theme(
            "theme_1", limit=25, offset=50, platform="news", min_authority=0.5
        )
        assert len(docs) == 1
        assert docs[0]["id"] == "doc_1"
        assert docs[0]["sentiment"]["label"] == "positive"

        sql = mock_db.fetch.call_args[0][0]
        assert "SELECT *" not in sql
        assert "embedding" not in sql
        assert "raw_data" not in sql
        assert "LEFT(content, 300)" in sql
        assert "LIMIT $4 OFFSET $5" in sql
        # @> can use a GIN index on theme_ids; = ANY(theme_ids) cannot.
        assert "theme_ids @> ARRAY[$1]::text[]" in sql
        assert "ANY(theme_ids)" not in sql

    @pytest.mark.asyncio
    async def test_list_documents_by_entity_pushes_platform_and_offset(self, repo, mock_db):
        mock_db.fetch.return_value = []

        await repo.list_documents_by_entity(
            entity_type="COMPANY",
            entity_normalized="NVIDIA",
            limit=20,
            offset=40,
            platform="twitter",
        )

        args = mock_db.fetch.call_args[0]
        sql = args[0]
        assert "SELECT *" not in sql
        assert "embedding" not in sql
        assert "raw_data" not in sql
        assert "LEFT(content, 300)" in sql
        assert "platform = $2" in sql
        assert "LIMIT $3 OFFSET $4" in sql
        assert args[2] == "twitter"
        assert args[3] == 20
        assert args[4] == 40

    @pytest.mark.asyncio
    async def test_get_events_by_tickers_batch_bounds_each_group_in_sql(self, repo, mock_db):
        ts = datetime(2026, 2, 5, tzinfo=UTC)
        event = {
            "doc_id": "doc_1",
            "event_type": "product_launch",
            "actor": "NVIDIA",
            "action": "launched",
            "object": "Blackwell",
            "time_ref": "Q1",
            "quantity": None,
            "tickers": ["NVDA"],
            "confidence": 0.9,
            "span_start": 0,
            "span_end": 10,
            "extractor_version": "v1",
            "created_at": ts,
        }
        mock_db.fetch.return_value = [
            {"group_id": "theme_1", "event_id": "evt_1", **event},
            {"group_id": "theme_3", "event_id": "evt_1", **event},
            {"group_id": "theme_3", "event_id": "evt_2", **event},
        ]

        result = await repo.get_events_by_tickers_batch(
            {"theme_1": ["NVDA"], "theme_2": [], "theme_3": ["NVDA", "AMD"]},
            since=ts,
            until=ts,
            limit_per_group=60,
        )

        assert [e["event_id"] for e in result["theme_1"]] == ["evt_1"]
        assert result["theme_2"] == []
        assert [e["event_id"] for e in result["theme_3"]] == ["evt_1", "evt_2"]
        assert "group_id" not in result["theme_1"][0]
        mock_db.fetch.assert_awaited_once()
        sql, *args = mock_db.fetch.call_args[0]
        # Each group gets its own LIMIT inside the database, so the rows that
        # leave it are bounded by groups * limit_per_group, not by the window.
        assert "CROSS JOIN LATERAL" in sql
        assert "LIMIT $5" in sql
        assert args[0] == ["theme_1", "theme_3", "theme_3"]
        assert args[1] == ["NVDA", "NVDA", "AMD"]
        assert args[4] == 60

    @pytest.mark.asyncio
    async def test_get_events_by_tickers_batch_empty_groups_skip_db(self, repo, mock_db):
        ts = datetime(2026, 2, 5, tzinfo=UTC)

        result = await repo.get_events_by_tickers_batch({"theme_1": []}, since=ts)

        assert result == {"theme_1": []}
        mock_db.fetch.assert_not_called()
