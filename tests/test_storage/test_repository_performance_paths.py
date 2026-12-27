"""SQL shape and result contracts for the indexed/slim DocumentRepository reads."""

from __future__ import annotations

import json
import struct
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from click.testing import CliRunner

from src.cli import main
from src.clustering.config import ClusteringConfig
from src.clustering.daily_job import _aggregate_sentiment_metrics, run_daily_clustering
from src.sentiment.aggregation import document_sentiments_from_rows
from src.storage.repository import DocumentRepository
from src.themes.schemas import Theme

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
async def test_search_count_raises_work_mem_for_its_own_transaction_only() -> None:
    conn = AsyncMock()
    conn.fetchval = AsyncMock(return_value=7)
    db = MagicMock()
    db.transaction.return_value.__aenter__.return_value = conn
    db.fetchval = AsyncMock(return_value=3)
    repo = DocumentRepository(db)

    assert await repo.list_documents_count(q="chip") == 7
    conn.execute.assert_awaited_once_with("SET LOCAL work_mem = '32MB'")
    assert "plainto_tsquery('english', $1)" in conn.fetchval.call_args.args[0]

    assert await repo.list_documents_count(ticker="nvda") == 3
    db.transaction.assert_called_once()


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
            "raw_sentiment": None,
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
            "raw_sentiment": None,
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
@pytest.mark.parametrize("payload", [{"model": "finbert"}, {}, ["positive"], "positive", None])
async def test_sentiment_without_aggregation_keys_comes_back_whole(
    mock_db: AsyncMock, payload: object
) -> None:
    # The SQL sends the whole payload when it has none of label/confidence/
    # scores, so daily metrics' `if sent and isinstance(sent, dict)` sees what
    # main returned (main: json.loads of the full column).
    mock_db.fetch.return_value = [_sentiment_row(raw_sentiment=json.dumps(payload))]
    repo = DocumentRepository(mock_db)

    rows = await repo.get_sentiments_for_theme("theme_ai", NOW - timedelta(days=1), NOW)

    sql = mock_db.fetch.call_args.args[0]
    assert "CASE WHEN sentiment ?| ARRAY['label', 'confidence', 'scores']" in sql
    assert rows[0]["sentiment"] == payload


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["label", ["scores"]])
async def test_non_object_sentiment_is_skipped_like_mains(
    mock_db: AsyncMock, payload: object
) -> None:
    # `?|` also matches a string or array naming a key, so such a payload
    # comes back slim ({}). Every consumer skips it, as it skips main's value.
    mock_db.fetch.return_value = [_sentiment_row(raw_sentiment=None)]
    repo = DocumentRepository(mock_db)

    rows = await repo.get_sentiments_for_theme("theme_ai", NOW - timedelta(days=1), NOW)

    main_rows = [{**rows[0], "sentiment": payload}]
    assert rows[0]["sentiment"] == {}
    assert document_sentiments_from_rows(rows) == document_sentiments_from_rows(main_rows) == []
    assert _aggregate_sentiment_metrics("t", NOW.date(), 1, rows) == _aggregate_sentiment_metrics(
        "t", NOW.date(), 1, main_rows
    )


def _sentiment_row(**overrides: object) -> dict:
    row = {
        "document_id": "doc_1",
        "timestamp": NOW,
        "platform": "news",
        "authority_score": 0.8,
        "label": None,
        "confidence": None,
        "scores": None,
        "raw_sentiment": None,
    }
    return {**row, **overrides}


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


# Every caller of get_with_embeddings_since, run on the same docs in main's
# shape (list[float] embedding + full sentiment) and in the float32 shape.


def _projection_shapes(n: int = 12) -> tuple[list[dict], list[dict]]:
    vecs = np.random.default_rng(0).standard_normal((n, 768)).astype(np.float32)
    new = [
        {
            "id": f"doc_{i}",
            "content": f"text {i}",
            "embedding": vec.copy(),
            "authority_score": 0.5,
            "theme_ids": [],
        }
        for i, vec in enumerate(vecs)
    ]
    old = [
        {**doc, "embedding": doc["embedding"].tolist(), "sentiment": {"label": "positive"}}
        for doc in new
    ]
    return old, new


@pytest.mark.asyncio
async def test_daily_clustering_runs_identically_on_the_float32_projection() -> None:
    old, new = _projection_shapes()
    # doc_0 is the theme's centroid (strong assignment, EMA update); the other
    # 11 random docs are unassigned and go to new-theme detection.
    theme = Theme(
        theme_id="theme_a",
        name="a",
        centroid=new[0]["embedding"].copy(),
        top_keywords=["gpu"],
        document_count=10,
        lifecycle_stage="emerging",
    )

    async def run(docs: list[dict]) -> tuple:
        with (
            patch("src.clustering.daily_job.DocumentRepository") as doc_cls,
            patch("src.clustering.daily_job.ThemeRepository") as theme_cls,
            patch("src.clustering.daily_job.BERTopicService") as service_cls,
        ):
            doc_repo = doc_cls.return_value = AsyncMock()
            theme_repo = theme_cls.return_value = AsyncMock()
            doc_repo.get_with_embeddings_since.return_value = docs
            doc_repo.get_sentiments_for_theme.return_value = []
            theme_repo.get_all.return_value = [theme]
            service_cls.return_value.check_new_themes.return_value = []
            result = await run_daily_clustering(
                AsyncMock(),
                target_date=date(2026, 6, 2),
                config=ClusteringConfig(hdbscan_min_cluster_size=10),
            )
        ((centroid_id, centroid),) = [c.args for c in theme_repo.update_centroid.await_args_list]
        (candidates,) = service_cls.return_value.check_new_themes.call_args.args
        return result, doc_repo.update_themes.await_args_list, centroid_id, centroid, candidates

    old_run, new_run = await run(old), await run(new)

    result = new_run[0]
    assert (result.documents_assigned, result.documents_unassigned, result.errors) == (1, 11, [])
    assert replace(result, elapsed_seconds=0) == replace(old_run[0], elapsed_seconds=0)
    assert new_run[1:3] == old_run[1:3]
    assert new_run[3].dtype == old_run[3].dtype and np.array_equal(new_run[3], old_run[3])
    assert [c[:2] for c in new_run[4]] == [c[:2] for c in old_run[4]]
    assert all(np.array_equal(n[2], o[2]) for n, o in zip(new_run[4], old_run[4], strict=True))


def test_cluster_fit_gets_the_same_matrix_from_the_float32_projection() -> None:
    old, new = _projection_shapes()

    def fit_args(docs: list[dict]) -> tuple:
        doc_repo = AsyncMock()
        doc_repo.get_with_embeddings_since.return_value = docs
        service = MagicMock()
        service.fit.return_value = {}
        with (
            patch("src.storage.database.Database", return_value=AsyncMock()),
            patch("src.storage.repository.DocumentRepository", return_value=doc_repo),
            patch("src.themes.repository.ThemeRepository"),
            patch("src.clustering.service.BERTopicService", return_value=service),
        ):
            result = CliRunner().invoke(main, ["cluster", "fit"])
        assert result.exit_code == 0, result.output
        return service.fit.call_args.args

    old_texts, old_matrix, old_ids = fit_args(old)
    new_texts, new_matrix, new_ids = fit_args(new)

    assert (new_texts, new_ids) == (old_texts, old_ids)
    assert new_matrix.dtype == old_matrix.dtype == np.float32
    assert np.array_equal(new_matrix, old_matrix)


@pytest.mark.parametrize(
    "args", [["cluster", "run", "--dry-run"], ["daily-clustering", "--dry-run"]]
)
def test_dry_runs_count_the_float32_projection(args: list[str]) -> None:
    _, new = _projection_shapes()
    doc_repo = AsyncMock()
    doc_repo.get_with_embeddings_since.return_value = new
    theme_repo = AsyncMock()
    theme_repo.get_all.return_value = []
    with (
        patch("src.storage.database.Database", return_value=AsyncMock()),
        patch("src.storage.repository.DocumentRepository", return_value=doc_repo),
        patch("src.themes.repository.ThemeRepository", return_value=theme_repo),
    ):
        result = CliRunner().invoke(main, args)

    assert result.exit_code == 0, result.output
    assert "Documents with embeddings: 12" in result.output
