"""Tests for bulk document fetch repository behavior."""

import sys
import types
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

if "asyncpg" not in sys.modules:
    asyncpg_stub = types.ModuleType("asyncpg")
    asyncpg_stub.Connection = object
    asyncpg_stub.Pool = object
    asyncpg_stub.Record = dict
    asyncpg_stub.create_pool = AsyncMock()
    sys.modules["asyncpg"] = asyncpg_stub

from src.storage.repository import DocumentRepository


@pytest.fixture
def mock_db():
    db = AsyncMock()
    db.fetch = AsyncMock(return_value=[])
    return db


@pytest.fixture
def repo(mock_db):
    return DocumentRepository(mock_db)


def row(doc_id: str) -> dict[str, object]:
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    return {
        "id": doc_id,
        "platform": "news",
        "url": f"https://example.com/{doc_id}",
        "timestamp": timestamp,
        "fetched_at": timestamp,
        "author_id": "author_1",
        "author_name": "Author",
        "author_followers": 123,
        "author_verified": False,
        "content": f"Content for {doc_id}",
        "content_type": "post",
        "title": f"Title for {doc_id}",
        "engagement": {"likes": 1, "shares": 2, "comments": 3, "views": 4},
        "tickers": ["AAPL"],
        "entities_mentioned": [],
        "keywords_extracted": [],
        "events_extracted": [],
        "urls_mentioned": [],
        "spam_score": 0.1,
        "bot_probability": 0.2,
        "authority_score": 0.3,
        "embedding": None,
        "embedding_minilm": None,
        "sentiment": None,
        "theme_ids": [],
        "raw_data": {},
    }


@pytest.mark.asyncio
async def test_get_by_ids_uses_any_array_and_preserves_order(repo, mock_db):
    mock_db.fetch.return_value = [row("doc_2"), row("doc_1")]

    result = await repo.get_by_ids(["doc_1", "missing", "doc_2"])

    mock_db.fetch.assert_awaited_once()
    sql, ids = mock_db.fetch.await_args.args
    assert sql == "SELECT * FROM documents WHERE id = ANY($1::text[])"
    assert ids == ["doc_1", "missing", "doc_2"]
    assert [doc.id for doc in result] == ["doc_1", "doc_2"]


@pytest.mark.asyncio
async def test_get_by_ids_empty_returns_empty_without_fetch(repo, mock_db):
    result = await repo.get_by_ids([])

    assert result == []
    mock_db.fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_embedding_batch_finbert_and_minilm(repo, mock_db):
    mock_db.fetch.return_value = [{"id": "doc_1"}, {"id": "doc_2"}]

    updated = await repo.update_embedding_batch([("doc_1", [0.1, 0.2]), ("doc_2", [0.3, 0.4])])

    assert updated == {"doc_1", "doc_2"}
    sql, ids, vecs = mock_db.fetch.await_args.args
    assert "SET embedding = v.emb::vector" in sql
    assert "FROM unnest($1::text[], $2::text[])" in sql
    assert ids == ["doc_1", "doc_2"]
    assert vecs == ["[0.1,0.2]", "[0.3,0.4]"]

    mock_db.fetch.reset_mock()
    mock_db.fetch.return_value = [{"id": "doc_3"}]
    updated_ml = await repo.update_embedding_batch([("doc_3", [0.5, 0.6])], minilm=True)
    assert updated_ml == {"doc_3"}
    sql_ml, _, _ = mock_db.fetch.await_args.args
    assert "SET embedding_minilm = v.emb::vector" in sql_ml

    assert await repo.update_embedding_batch([]) == set()


@pytest.mark.asyncio
async def test_update_sentiment_batch_unnest(repo, mock_db):
    mock_db.fetch.return_value = [{"id": "doc_1"}]
    payload = {"label": "positive", "confidence": 0.91}

    updated = await repo.update_sentiment_batch([("doc_1", payload), ("missing", payload)])

    assert updated == {"doc_1"}
    sql, ids, payloads = mock_db.fetch.await_args.args
    assert "SET sentiment = v.sent::jsonb" in sql
    assert "FROM unnest($1::text[], $2::text[])" in sql
    assert ids == ["doc_1", "missing"]
    assert len(payloads) == 2

    mock_db.fetch.reset_mock()
    assert await repo.update_sentiment_batch([]) == set()
    mock_db.fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_batch_writes_keep_the_last_value_for_a_repeated_id(repo, mock_db):
    """UPDATE ... FROM unnest() joins a repeated id to an arbitrary row; sequential
    per-document writes kept the last one, so the batch sends only the last."""
    await repo.update_embedding_batch([("a", [1.0]), ("b", [2.0]), ("a", [3.0])])
    _, ids, vecs = mock_db.fetch.await_args.args
    assert (ids, vecs) == (["a", "b"], ["[3.0]", "[2.0]"])

    await repo.update_sentiment_batch([("a", {"label": "negative"}), ("a", {"label": "positive"})])
    _, ids, payloads = mock_db.fetch.await_args.args
    assert (ids, payloads) == (["a"], ['{"label": "positive"}'])


@pytest.mark.asyncio
async def test_batch_writes_are_sorted_and_chunked(repo, mock_db):
    """Each statement carries at most 500 rows, in id order, so concurrent batch writers lock
    rows in one order and no single UPDATE holds locks on an unbounded row set."""
    mock_db.fetch = AsyncMock(side_effect=lambda sql, ids, vals: [{"id": i} for i in ids])
    updates = [(f"doc_{i:04d}", [float(i)]) for i in reversed(range(1_201))]

    updated = await repo.update_embedding_batch(updates)

    sent = [call.args[1] for call in mock_db.fetch.await_args_list]
    assert [len(ids) for ids in sent] == [500, 500, 201]
    assert [i for ids in sent for i in ids] == sorted(doc_id for doc_id, _ in updates)
    assert updated == {doc_id for doc_id, _ in updates}
