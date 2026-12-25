"""SQL shape and result contracts for the indexed/slim DocumentRepository reads."""

from __future__ import annotations

import json
import struct
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import numpy as np
import pytest

from src.sentiment.aggregation import document_sentiments_from_rows
from src.storage.repository import DocumentRepository

NOW = datetime(2026, 6, 1, tzinfo=UTC)


@pytest.fixture
def mock_db() -> AsyncMock:
    db = AsyncMock()
    db.fetch = AsyncMock(return_value=[])
    return db


@pytest.mark.asyncio
async def test_array_filters_use_gin_containment(mock_db: AsyncMock) -> None:
    repo = DocumentRepository(mock_db)

    calls = [
        (repo.get_by_ticker("nvda", limit=25), "tickers @> ARRAY[$1]::text[]"),
        (repo.get_by_ticker("nvda", since=NOW), "tickers @> ARRAY[$1]::text[]"),
        (repo.get_documents_by_theme("theme_ai"), "theme_ids @> ARRAY[$1]::text[]"),
        (repo.list_documents(ticker="nvda"), "tickers @> ARRAY[$1]::text[]"),
        (repo.get_sentiments_for_ticker("nvda", NOW), "tickers @> ARRAY[$1]::text[]"),
        (repo.get_sentiments_for_theme("theme_ai", NOW), "theme_ids @> ARRAY[$1]::text[]"),
    ]
    for call, predicate in calls:
        await call
        sql = mock_db.fetch.call_args.args[0]
        assert predicate in sql
        assert "= ANY(" not in sql


@pytest.mark.asyncio
async def test_sentiment_rows_carry_only_the_stored_aggregation_keys(mock_db: AsyncMock) -> None:
    mock_db.fetch.return_value = [
        {
            "document_id": "doc_1",
            "timestamp": NOW,
            "platform": "news",
            "authority_score": 0.8,
            "label": json.dumps("positive"),
            "confidence": json.dumps(0.91),
            "scores": json.dumps({"positive": 0.91, "negative": 0.04, "neutral": 0.05}),
        },
        # Missing keys stay missing (consumers' defaults apply); JSON null stays None.
        {
            "document_id": "doc_2",
            "timestamp": NOW,
            "platform": None,
            "authority_score": None,
            "label": json.dumps("negative"),
            "confidence": None,
            "scores": "null",
        },
    ]
    repo = DocumentRepository(mock_db)

    rows = await repo.get_sentiments_for_ticker("nvda", NOW - timedelta(days=1), NOW)

    sql, ticker, _since, until = mock_db.fetch.call_args.args
    assert ticker == "NVDA" and until == NOW
    assert "sentiment->'label'" in sql and "entity_sentiments" not in sql
    assert rows == [
        {
            "document_id": "doc_1",
            "timestamp": NOW,
            "platform": "news",
            "authority_score": 0.8,
            "sentiment": {
                "label": "positive",
                "confidence": 0.91,
                "scores": {"positive": 0.91, "negative": 0.04, "neutral": 0.05},
            },
        },
        {
            "document_id": "doc_2",
            "timestamp": NOW,
            "platform": None,
            "authority_score": None,
            "sentiment": {"label": "negative", "scores": None},
        },
    ]
    # doc_2 keeps the consumer's 0.5 confidence default, as with the full payload.
    assert [d.confidence for d in document_sentiments_from_rows(rows)] == [0.91, 0.5]


@pytest.mark.asyncio
async def test_embeddings_since_decodes_pgvector_binary_to_float32(mock_db: AsyncMock) -> None:
    vec = np.array([0.1, -2.5e-05, 3.0], dtype=np.float32)
    wire = struct.pack(">HH", 3, 0) + vec.astype(">f4").tobytes()
    mock_db.fetch.return_value = [
        {
            "id": "doc_1",
            "content": "AI capex",
            "embedding": wire,
            "authority_score": 0.7,
            "theme_ids": ["t1"],
        }
    ]
    repo = DocumentRepository(mock_db)

    docs = await repo.get_with_embeddings_since(NOW - timedelta(days=1), NOW)

    sql = mock_db.fetch.call_args.args[0]
    assert "vector_send(embedding)" in sql
    assert "sentiment" not in sql
    assert docs == [
        {
            "id": "doc_1",
            "content": "AI capex",
            "embedding": docs[0]["embedding"],
            "authority_score": 0.7,
            "theme_ids": ["t1"],
        }
    ]
    emb = docs[0]["embedding"]
    assert emb.dtype == np.float32 and emb.dtype.isnative
    assert np.array_equal(emb, vec)
