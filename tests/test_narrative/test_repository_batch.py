"""Unit tests for NarrativeRepository slim projections and batch queries."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from src.narrative.repository import NarrativeRepository


def _make_run_row(run_id: str = "run_1", theme_id: str = "theme_1") -> dict:
    now = datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC)
    return {
        "run_id": run_id,
        "theme_id": theme_id,
        "theme_name": "ai_infra",
        "status": "active",
        "label": "NVDA / AMD",
        "started_at": now,
        "last_document_at": now,
        "closed_at": None,
        "doc_count": 10,
        "platform_first_seen": {},
        "ticker_counts": {"NVDA": 5},
        "avg_sentiment": 0.4,
        "avg_authority": 0.7,
        "platform_count": 2,
        "current_rate_per_hour": 6.0,
        "current_acceleration": 1.5,
        "conviction_score": 80.0,
        "last_signal_at": None,
        "metadata": {},
        "created_at": now,
        "updated_at": now,
    }


@pytest.mark.asyncio
async def test_list_global_momentum_without_centroid_omits_centroid_column() -> None:
    db = AsyncMock()
    db.fetch.return_value = [_make_run_row()]
    repo = NarrativeRepository(db)

    rows = await repo.list_global_momentum(limit=25, include_centroid=False)

    assert len(rows) == 1
    assert rows[0]["run"].run_id == "run_1"
    assert rows[0]["run"].centroid.size == 0
    sql = db.fetch.call_args[0][0]
    assert "nr.*" not in sql
    assert "centroid" not in sql


@pytest.mark.asyncio
async def test_get_recent_alerts_batch_single_window_query() -> None:
    db = AsyncMock()
    now = datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC)
    db.fetch.return_value = [
        {
            "alert_id": "a1",
            "subject_id": "run_1",
            "trigger_type": "surge",
            "severity": "high",
            "title": "Spike",
            "message": "Surge detected",
            "conviction_score": 82.0,
            "created_at": now,
            "trigger_data": '{"rate": 5.0}',
        }
    ]
    repo = NarrativeRepository(db)

    result = await repo.get_recent_alerts_batch(["run_1", "run_2"], limit_per_run=3)

    assert len(result["run_1"]) == 1
    assert result["run_1"][0]["trigger_data"] == {"rate": 5.0}
    assert result["run_2"] == []
    db.fetch.assert_awaited_once()
    sql = db.fetch.call_args[0][0]
    assert "ROW_NUMBER() OVER" in sql
    assert "subject_id = ANY($1::text[])" in sql


@pytest.mark.asyncio
async def test_get_recent_buckets_batch_single_window_query() -> None:
    db = AsyncMock()
    t1 = datetime(2026, 2, 5, 9, 50, 0, tzinfo=UTC)
    t2 = datetime(2026, 2, 5, 9, 55, 0, tzinfo=UTC)
    db.fetch.return_value = [
        {"run_id": "run_1", "bucket_start": t1, "doc_count": 3},
        {"run_id": "run_1", "bucket_start": t2, "doc_count": 5},
    ]
    repo = NarrativeRepository(db)

    result = await repo.get_recent_buckets_batch(["run_1", "run_2"], limit_per_run=12)

    assert [b.doc_count for b in result["run_1"]] == [3, 5]
    assert result["run_2"] == []
    db.fetch.assert_awaited_once()
    sql = db.fetch.call_args[0][0]
    assert "ROW_NUMBER() OVER" in sql
    assert "ORDER BY run_id, bucket_start ASC" in sql


@pytest.mark.asyncio
async def test_get_run_documents_batch_truncates_content_in_sql() -> None:
    db = AsyncMock()
    now = datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC)
    db.fetch.return_value = [
        {
            "run_id": "run_1",
            "id": "doc_1",
            "platform": "news",
            "title": "Headline",
            "content_preview": "Short preview",
            "url": "https://example.com/1",
            "author_name": "Author",
            "tickers": ["NVDA"],
            "authority_score": 0.9,
            "sentiment": '{"label": "positive", "confidence": 0.95}',
            "timestamp": now,
            "similarity": 0.88,
            "assigned_at": now,
        }
    ]
    repo = NarrativeRepository(db)

    result = await repo.get_run_documents_batch(["run_1", "run_2"], limit_per_run=8)

    assert len(result["run_1"]) == 1
    assert result["run_1"][0]["document_id"] == "doc_1"
    assert result["run_1"][0]["content_preview"] == "Short preview"
    assert result["run_2"] == []
    db.fetch.assert_awaited_once()
    sql = db.fetch.call_args[0][0]
    assert "LEFT(d.content, 300) AS content_preview" in sql
    assert "ROW_NUMBER() OVER" in sql
