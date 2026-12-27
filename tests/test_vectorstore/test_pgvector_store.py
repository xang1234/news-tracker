"""Unit tests for PgVectorStore implementation."""

import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from src.vectorstore.base import VectorSearchFilter
from src.vectorstore.pgvector_store import _EXACT_RERANK_MAX_ROWS, PgVectorStore


def _row(doc_id: str, similarity: float) -> dict:
    return {
        "id": doc_id,
        "platform": "news",
        "url": None,
        "title": None,
        "content": "x",
        "author_name": None,
        "author_verified": False,
        "author_followers": 0,
        "tickers": ["NVDA"],
        "theme_ids": [],
        "spam_score": 0.0,
        "authority_score": 0.5,
        "engagement": json.dumps({}),
        "timestamp": datetime.now(UTC),
        "similarity": similarity,
    }


class TestPgVectorStoreUpsert:
    """Tests for PgVectorStore.upsert()."""

    @pytest.mark.asyncio
    async def test_upsert_single_embedding(
        self,
        mock_database,
        mock_repository,
        sample_embedding,
    ):
        """Test upserting a single embedding."""
        mock_repository.update_embedding_batch = AsyncMock(return_value={"doc_1"})
        store = PgVectorStore(
            database=mock_database,
            repository=mock_repository,
        )

        result = await store.upsert(
            ids=["doc_1"],
            embeddings=[sample_embedding],
        )

        assert result == 1
        mock_repository.update_embedding_batch.assert_awaited_once_with(
            [("doc_1", sample_embedding)],
            minilm=False,
        )

    @pytest.mark.asyncio
    async def test_upsert_multiple_embeddings(
        self,
        mock_database,
        mock_repository,
        sample_embeddings,
    ):
        """Test upserting multiple embeddings in a single bulk call."""
        ids = [f"doc_{i}" for i in range(5)]
        mock_repository.update_embedding_batch = AsyncMock(return_value=set(ids))
        store = PgVectorStore(
            database=mock_database,
            repository=mock_repository,
        )

        result = await store.upsert(ids=ids, embeddings=sample_embeddings)

        assert result == 5
        mock_repository.update_embedding_batch.assert_awaited_once_with(
            list(zip(ids, sample_embeddings, strict=True)),
            minilm=False,
        )

    @pytest.mark.asyncio
    async def test_upsert_partial_success(
        self,
        mock_database,
        mock_repository,
        sample_embeddings,
    ):
        """Test upsert with some missing document IDs."""
        mock_repository.update_embedding_batch = AsyncMock(return_value={"doc_0", "doc_2"})
        store = PgVectorStore(
            database=mock_database,
            repository=mock_repository,
        )

        ids = [f"doc_{i}" for i in range(5)]
        result = await store.upsert(ids=ids, embeddings=sample_embeddings)

        assert result == 2  # Only 2 succeeded

    @pytest.mark.asyncio
    async def test_upsert_counts_each_input_id_like_sequential_writes(
        self,
        mock_database,
        mock_repository,
        sample_embeddings,
    ):
        """A repeated id counts once per occurrence, as one write per id did."""
        mock_repository.update_embedding_batch = AsyncMock(return_value={"doc_0"})
        store = PgVectorStore(database=mock_database, repository=mock_repository)

        result = await store.upsert(ids=["doc_0", "doc_0"], embeddings=sample_embeddings[:2])

        assert result == 2

    @pytest.mark.asyncio
    async def test_upsert_mismatched_lengths(
        self,
        mock_database,
        mock_repository,
        sample_embedding,
    ):
        """Test upsert raises error for mismatched lengths."""
        store = PgVectorStore(
            database=mock_database,
            repository=mock_repository,
        )

        with pytest.raises(ValueError, match="must have same length"):
            await store.upsert(
                ids=["doc_1", "doc_2"],
                embeddings=[sample_embedding],  # Only 1 embedding for 2 IDs
            )


class TestPgVectorStoreSearch:
    """Tests for PgVectorStore.search()."""

    @pytest.mark.asyncio
    async def test_search_no_filters(
        self,
        mock_database,
        sample_embedding,
    ):
        """Test basic search without filters."""
        mock_database.fetch = AsyncMock(
            return_value=[
                {
                    "id": "doc_1",
                    "platform": "twitter",
                    "url": "https://twitter.com/...",
                    "title": None,
                    "content": "NVIDIA reports strong earnings",
                    "author_name": "analyst",
                    "author_verified": True,
                    "author_followers": 5000,
                    "tickers": ["NVDA"],
                    "theme_ids": [],
                    "spam_score": 0.1,
                    "authority_score": 0.8,
                    "engagement": json.dumps({"likes": 100, "shares": 20}),
                    "timestamp": datetime.now(UTC),
                    "similarity": 0.92,
                }
            ]
        )

        store = PgVectorStore(database=mock_database)
        results = await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
        )

        assert len(results) == 1
        assert results[0].document_id == "doc_1"
        assert results[0].score == 0.92
        assert results[0].metadata["platform"] == "twitter"

    @pytest.mark.asyncio
    async def test_search_with_platform_filter(
        self,
        mock_database,
        sample_embedding,
    ):
        """Test search with platform filter."""
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        filters = VectorSearchFilter(platforms=["twitter", "reddit"])
        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=filters,
        )

        # Verify the SQL includes platform filter
        call_args = mock_database.fetch.call_args
        sql = call_args[0][0]
        assert "platform = ANY" in sql

    @pytest.mark.asyncio
    async def test_search_with_ticker_filter(
        self,
        mock_database,
        sample_embedding,
    ):
        """Test search with ticker filter."""
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        filters = VectorSearchFilter(tickers=["NVDA", "AMD"])
        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=filters,
        )

        call_args = mock_database.fetch.call_args
        sql = call_args[0][0]
        assert "tickers &&" in sql  # Array overlap operator
        # HNSW drops filtered-out candidates, so its short (here empty) answer
        # is re-ranked exactly over the GIN-filtered set.
        hnsw_sql, exact_sql = (c[0][0] for c in mock_database.fetch.await_args_list)
        assert "ORDER BY embedding <=> $1" in hnsw_sql
        assert "AS MATERIALIZED" in exact_sql and "ORDER BY distance" in exact_sql

    @pytest.mark.asyncio
    async def test_search_without_array_filters_keeps_hnsw_ordering(
        self,
        mock_database,
        sample_embedding,
    ):
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=VectorSearchFilter(platforms=["news"]),
        )

        assert mock_database.fetch.await_count == 1
        sql = mock_database.fetch.call_args[0][0]
        assert "ORDER BY embedding <=> $1" in sql

    @pytest.mark.asyncio
    async def test_first_query_and_exact_pass_share_threshold_and_limit(
        self,
        mock_database,
        sample_embedding,
    ):
        # The first query takes the top-k inside its CTE and applies the
        # threshold outside it; the exact pass applies the same threshold.
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=VectorSearchFilter(tickers=["NVDA"]),
        )

        first, exact = (c.args for c in mock_database.fetch.await_args_list)
        assert "LIMIT $4\n" in first[0] and "WHERE 1 - distance >= $3" in first[0]
        assert "WHERE 1 - distance >= $3" in exact[0] and "LIMIT $4" in exact[0]
        assert first[1:] == exact[1:] and first[-2:] == (0.7, 10)

    @pytest.mark.asyncio
    async def test_iterative_scan_runs_in_a_transaction_when_pgvector_supports_it(
        self,
        mock_database,
        sample_embedding,
    ):
        # Without it HNSW post-filters only ef_search (40) candidates, so a
        # platform/authority filter returned a fraction of its matches.
        conn = AsyncMock()
        conn.fetch = AsyncMock(return_value=[_row("doc_1", 0.9)])

        @asynccontextmanager
        async def transaction():
            yield conn

        mock_database.fetchval = AsyncMock(return_value=True)
        mock_database.transaction = transaction
        store = PgVectorStore(database=mock_database)

        for _ in range(2):
            results = await store.search(
                query_embedding=sample_embedding,
                limit=10,
                threshold=0.7,
                filters=VectorSearchFilter(platforms=["substack"], min_authority_score=0.8),
            )

        assert [r.document_id for r in results] == ["doc_1"]
        assert mock_database.fetchval.await_count == 1  # version checked once
        conn.execute.assert_awaited_with(
            "SET LOCAL hnsw.iterative_scan = relaxed_order; SET LOCAL hnsw.max_scan_tuples = 1000"
        )
        assert conn.fetch.await_count == 2
        mock_database.fetch.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pgvector_before_0_8_skips_iterative_scan(
        self,
        mock_database,
        sample_embedding,
    ):
        # Older pgvector rejects SET hnsw.iterative_scan, so it must not be sent.
        mock_database.fetchval = AsyncMock(return_value=False)
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=VectorSearchFilter(platforms=["news"]),
        )

        assert mock_database.fetch.await_count == 1
        mock_database.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unfiltered_search_skips_the_version_check_and_transaction(
        self,
        mock_database,
        sample_embedding,
    ):
        mock_database.fetchval = AsyncMock(return_value=True)
        store = PgVectorStore(database=mock_database)

        await store.search(query_embedding=sample_embedding, limit=10, threshold=0.7)

        mock_database.fetchval.assert_not_awaited()
        assert mock_database.fetch.await_count == 1

    @pytest.mark.asyncio
    async def test_exact_pass_is_capped_and_keeps_hnsw_rows_over_the_cap(
        self,
        mock_database,
        sample_embedding,
    ):
        # The exact pass costs ~12 us per filtered doc, so it ranks at most
        # 2,000 of them (~25 ms). Over the cap it returns nothing and the HNSW
        # rows stand, as on main.
        assert _EXACT_RERANK_MAX_ROWS == 2_000
        mock_database.fetch = AsyncMock(side_effect=[[_row("doc_1", 0.9)], []])
        store = PgVectorStore(database=mock_database)

        results = await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.5,
            filters=VectorSearchFilter(theme_ids=["theme_mid"]),
        )

        exact_sql = mock_database.fetch.await_args_list[1][0][0]
        assert "LIMIT 2001" in exact_sql
        assert "(SELECT count(*) FROM candidates) <= 2000" in exact_sql
        assert [r.document_id for r in results] == ["doc_1"]

    @pytest.mark.asyncio
    async def test_search_with_authority_filter(
        self,
        mock_database,
        sample_embedding,
    ):
        """Test search with authority score filter."""
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        filters = VectorSearchFilter(min_authority_score=0.6)
        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=filters,
        )

        call_args = mock_database.fetch.call_args
        sql = call_args[0][0]
        assert "authority_score >=" in sql

    @pytest.mark.asyncio
    async def test_search_with_exclude_ids(
        self,
        mock_database,
        sample_embedding,
    ):
        """Test search with excluded IDs."""
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        filters = VectorSearchFilter(exclude_ids=["doc_1", "doc_2"])
        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=filters,
        )

        call_args = mock_database.fetch.call_args
        sql = call_args[0][0]
        assert "id != ALL" in sql

    @pytest.mark.asyncio
    async def test_search_with_timestamp_after_filter(
        self,
        mock_database,
        sample_embedding,
    ):
        """Test search with timestamp_after filter."""
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        filters = VectorSearchFilter(timestamp_after=ts)
        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=filters,
        )

        call_args = mock_database.fetch.call_args
        sql = call_args[0][0]
        assert "timestamp >=" in sql

    @pytest.mark.asyncio
    async def test_search_with_timestamp_before_filter(
        self,
        mock_database,
        sample_embedding,
    ):
        """Test search with timestamp_before filter."""
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        ts = datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC)
        filters = VectorSearchFilter(timestamp_before=ts)
        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=filters,
        )

        call_args = mock_database.fetch.call_args
        sql = call_args[0][0]
        assert "timestamp <=" in sql

    @pytest.mark.asyncio
    async def test_search_with_date_range_filter(
        self,
        mock_database,
        sample_embedding,
    ):
        """Test search with both timestamp_after and timestamp_before."""
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        end = datetime(2026, 1, 31, 23, 59, 59, tzinfo=UTC)
        filters = VectorSearchFilter(timestamp_after=start, timestamp_before=end)
        await store.search(
            query_embedding=sample_embedding,
            limit=10,
            threshold=0.7,
            filters=filters,
        )

        call_args = mock_database.fetch.call_args
        sql = call_args[0][0]
        # Both conditions should be present
        assert "timestamp >=" in sql
        assert "timestamp <=" in sql


class TestPgVectorStoreDelete:
    """Tests for PgVectorStore.delete()."""

    @pytest.mark.asyncio
    async def test_delete_documents(self, mock_database):
        """Test deleting documents."""
        mock_database.fetch = AsyncMock(
            return_value=[
                {"id": "doc_1"},
                {"id": "doc_2"},
            ]
        )
        store = PgVectorStore(database=mock_database)

        result = await store.delete(["doc_1", "doc_2", "doc_3"])

        assert result == 2  # Only 2 were actually deleted

    @pytest.mark.asyncio
    async def test_delete_empty_list(self, mock_database):
        """Test deleting with empty list."""
        store = PgVectorStore(database=mock_database)

        result = await store.delete([])

        assert result == 0
        mock_database.fetch.assert_not_called()


class TestPgVectorStoreGetByIds:
    """Tests for PgVectorStore.get_by_ids()."""

    @pytest.mark.asyncio
    async def test_get_by_ids(self, mock_database):
        """Test getting documents by IDs."""
        mock_database.fetch = AsyncMock(
            return_value=[
                {
                    "id": "doc_1",
                    "platform": "twitter",
                    "url": None,
                    "title": "Test",
                    "content": "Content here",
                    "author_name": "user",
                    "author_verified": False,
                    "author_followers": 100,
                    "tickers": ["NVDA"],
                    "theme_ids": [],
                    "spam_score": 0.0,
                    "authority_score": 0.5,
                    "engagement": "{}",
                    "timestamp": datetime.now(UTC),
                }
            ]
        )
        store = PgVectorStore(database=mock_database)

        results = await store.get_by_ids(["doc_1"])

        assert len(results) == 1
        assert results[0].document_id == "doc_1"
        assert results[0].score == 1.0  # Exact match

    @pytest.mark.asyncio
    async def test_get_by_ids_empty(self, mock_database):
        """Test get_by_ids with empty list."""
        store = PgVectorStore(database=mock_database)

        results = await store.get_by_ids([])

        assert results == []
        mock_database.fetch.assert_not_called()


class TestPgVectorStoreDeleteBeforeTimestamp:
    """Tests for PgVectorStore.delete_before_timestamp()."""

    @pytest.mark.asyncio
    async def test_delete_before_timestamp(self, mock_database):
        """Test deleting documents before a cutoff timestamp."""
        mock_database.fetch = AsyncMock(
            return_value=[
                {"id": "old_doc_1"},
                {"id": "old_doc_2"},
                {"id": "old_doc_3"},
            ]
        )
        store = PgVectorStore(database=mock_database)

        cutoff = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        result = await store.delete_before_timestamp(cutoff)

        assert result == 3
        # Verify SQL contains timestamp comparison
        call_args = mock_database.fetch.call_args
        sql = call_args[0][0]
        assert "DELETE FROM documents" in sql
        assert "timestamp < $1" in sql

    @pytest.mark.asyncio
    async def test_delete_before_timestamp_no_matches(self, mock_database):
        """Test delete when no documents match the cutoff."""
        mock_database.fetch = AsyncMock(return_value=[])
        store = PgVectorStore(database=mock_database)

        cutoff = datetime(2020, 1, 1, 0, 0, 0, tzinfo=UTC)
        result = await store.delete_before_timestamp(cutoff)

        assert result == 0
