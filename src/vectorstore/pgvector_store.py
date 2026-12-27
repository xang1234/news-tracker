"""
pgvector implementation of the VectorStore interface.

Wraps the existing DocumentRepository and Database classes to provide
vector operations through the VectorStore abstraction.
"""

from datetime import datetime
from typing import Any

import structlog

from src.storage.database import Database
from src.storage.pgvector import to_pgvector_literal
from src.storage.repository import DocumentRepository
from src.vectorstore.base import VectorSearchFilter, VectorSearchResult, VectorStore
from src.vectorstore.config import VectorStoreConfig

logger = structlog.get_logger(__name__)

# The exact re-rank computes one distance per filtered doc (~12 us each), so it
# runs only when the filters leave at most this many docs (~25 ms worst case).
# A larger filtered set keeps the first query's rows, exactly as on main.
_EXACT_RERANK_MAX_ROWS = 2_000

# An iterative scan expands each visited tuple's HNSW neighbours, so with the
# default cap (20k) a filter whose matches sit far from the query read most of
# the 1.5 GB index: 0.1-29 s per query at 500k docs, cold cache. 1,000 still
# fills a page for filters that keep ~1% of docs, at main's latency.
_MAX_SCAN_TUPLES = 1_000

# hnsw.iterative_scan arrived in pgvector 0.8.0; older builds reject the setting.
_ITERATIVE_SCAN_SUPPORTED_SQL = """
    SELECT string_to_array(extversion, '.')::int[] >= '{0,8}'
    FROM pg_extension WHERE extname = 'vector'
"""


class PgVectorStore(VectorStore):
    """
    pgvector-based vector store implementation.

    Uses the existing DocumentRepository for data access and builds
    dynamic SQL queries for filtered similarity searches.

    Features:
    - HNSW index support for efficient approximate nearest neighbor search
    - Complex metadata filtering (platform, tickers, theme_ids, authority_score)
    - Integration with existing document storage
    """

    def __init__(
        self,
        database: Database,
        repository: DocumentRepository | None = None,
        config: VectorStoreConfig | None = None,
    ):
        """
        Initialize pgvector store.

        Args:
            database: Connected Database instance
            repository: Optional DocumentRepository (created if not provided)
            config: Optional configuration
        """
        self._db = database
        self._repo = repository or DocumentRepository(database)
        self._config = config or VectorStoreConfig()
        self._iterative_scan: bool | None = None

    async def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadata: list[dict[str, Any]] | None = None,
    ) -> int:
        """
        Update embeddings for existing documents.

        Note: This implementation only updates embeddings, not full documents.
        Use DocumentRepository.insert_batch() for full document upserts.

        Args:
            ids: Document IDs
            embeddings: 768-dimensional FinBERT embeddings
            metadata: Ignored (metadata is managed via DocumentRepository)

        Returns:
            Number of documents updated
        """
        if len(ids) != len(embeddings):
            raise ValueError(
                f"ids and embeddings must have same length: {len(ids)} != {len(embeddings)}"
            )

        if not ids:
            return 0

        updated_ids = await self._repo.update_embedding_batch(
            list(zip(ids, embeddings, strict=True)),
            minilm=False,
        )
        updated = sum(doc_id in updated_ids for doc_id in ids)  # per input id, as before

        logger.info(f"Upserted {updated}/{len(ids)} embeddings")
        return updated

    async def search(
        self,
        query_embedding: list[float],
        limit: int = 10,
        threshold: float = 0.7,
        filters: VectorSearchFilter | None = None,
    ) -> list[VectorSearchResult]:
        """
        Search for similar documents using cosine similarity.

        Builds a dynamic SQL query with the pgvector <=> operator
        (cosine distance) and optional filters.

        Args:
            query_embedding: Query vector (768 dimensions for FinBERT)
            limit: Maximum results to return
            threshold: Minimum similarity (0.0-1.0)
            filters: Optional filter criteria

        Returns:
            List of search results sorted by similarity (descending)
        """
        # Convert embedding to pgvector string format
        embedding_str = to_pgvector_literal(query_embedding)

        # Build dynamic query with filters
        conditions = ["embedding IS NOT NULL"]
        params: list[Any] = [embedding_str]
        param_idx = 2

        if filters:
            if filters.platforms:
                conditions.append(f"platform = ANY(${param_idx})")
                params.append(filters.platforms)
                param_idx += 1

            if filters.tickers:
                # Array overlap: document tickers && filter tickers
                conditions.append(f"tickers && ${param_idx}")
                params.append(filters.tickers)
                param_idx += 1

            if filters.theme_ids:
                # Array overlap: document theme_ids && filter theme_ids
                conditions.append(f"theme_ids && ${param_idx}")
                params.append(filters.theme_ids)
                param_idx += 1

            if filters.min_authority_score is not None:
                conditions.append(f"authority_score >= ${param_idx}")
                params.append(filters.min_authority_score)
                param_idx += 1

            if filters.exclude_ids:
                conditions.append(f"id != ALL(${param_idx})")
                params.append(filters.exclude_ids)
                param_idx += 1

            if filters.timestamp_after:
                conditions.append(f"timestamp >= ${param_idx}")
                params.append(filters.timestamp_after)
                param_idx += 1

            if filters.timestamp_before:
                conditions.append(f"timestamp <= ${param_idx}")
                params.append(filters.timestamp_before)
                param_idx += 1

        where_clause = " AND ".join(conditions)

        columns = """
            id, platform, url, title, content, author_name, author_verified,
            author_followers, tickers, theme_ids, spam_score, authority_score,
            engagement, timestamp
        """
        # The threshold sits outside the top-k CTE: distance-ordered rows that
        # pass it are a prefix, so the answer is the same as filtering inside,
        # but an iterative scan stops at LIMIT filter-passing rows instead of
        # walking max_scan_tuples whenever few rows clear the threshold.
        sql = f"""
            WITH nearest AS MATERIALIZED (
                SELECT {columns}, embedding <=> $1 AS distance
                FROM documents
                WHERE {where_clause}
                ORDER BY embedding <=> $1
                LIMIT ${param_idx + 1}
            )
            SELECT *, 1 - distance AS similarity
            FROM nearest
            WHERE 1 - distance >= ${param_idx}
            ORDER BY distance
        """
        params.extend([threshold, limit])

        # Only a filter can reject HNSW candidates; unfiltered skips the transaction.
        rows = await self._fetch_nearest(sql, params, filtered=len(conditions) > 1)

        if len(rows) < limit and filters and (filters.tickers or filters.theme_ids):
            # The iterative scan stops at _MAX_SCAN_TUPLES, so a ticker/theme
            # far from the query can still come back short.
            # Rank a small GIN-filtered set exactly instead; over the cap it
            # returns no rows and the first query's stand. MATERIALIZED keeps
            # the planner from routing the ORDER BY back through the HNSW index.
            exact = await self._db.fetch(
                f"""
                WITH candidates AS MATERIALIZED (
                    SELECT id FROM documents
                    WHERE {where_clause}
                    LIMIT {_EXACT_RERANK_MAX_ROWS + 1}
                ), ranked AS MATERIALIZED (
                    SELECT {columns}, embedding <=> $1 AS distance
                    FROM documents
                    WHERE id IN (SELECT id FROM candidates)
                      AND (SELECT count(*) FROM candidates) <= {_EXACT_RERANK_MAX_ROWS}
                )
                SELECT *, 1 - distance AS similarity
                FROM ranked
                WHERE 1 - distance >= ${param_idx}
                ORDER BY distance
                LIMIT ${param_idx + 1}
                """,
                *params,
            )
            rows = exact or rows

        return [self._row_to_result(row) for row in rows]

    async def _fetch_nearest(self, sql: str, params: list[Any], *, filtered: bool) -> list[Any]:
        """Run the top-k query, letting HNSW scan past filtered-out candidates.

        Without an iterative scan HNSW yields only its ef_search (40) nearest
        candidates and the WHERE filters drop the rest, so a platform,
        authority or common-ticker filter returns a fraction of the matches,
        or none. relaxed_order keeps scanning until LIMIT rows pass or it has
        visited _MAX_SCAN_TUPLES; the CTE's caller re-sorts by distance.
        """
        if not filtered:
            return await self._db.fetch(sql, *params)
        if self._iterative_scan is None:
            self._iterative_scan = bool(await self._db.fetchval(_ITERATIVE_SCAN_SUPPORTED_SQL))
        if not self._iterative_scan:
            return await self._db.fetch(sql, *params)
        async with self._db.transaction() as conn:
            await conn.execute(
                "SET LOCAL hnsw.iterative_scan = relaxed_order;"
                f" SET LOCAL hnsw.max_scan_tuples = {_MAX_SCAN_TUPLES}"
            )
            return await conn.fetch(sql, *params)

    async def search_by_centroid(
        self,
        centroid: list[float],
        limit: int = 100,
        threshold: float = 0.5,
        filters: VectorSearchFilter | None = None,
    ) -> list[VectorSearchResult]:
        """
        Search for documents near a cluster centroid.

        Uses the same implementation as search() but with different defaults.
        """
        return await self.search(
            query_embedding=centroid,
            limit=limit,
            threshold=threshold,
            filters=filters,
        )

    async def delete(self, ids: list[str]) -> int:
        """
        Delete documents by ID.

        Args:
            ids: Document IDs to delete

        Returns:
            Number of documents deleted
        """
        if not ids:
            return 0

        sql = """
            DELETE FROM documents
            WHERE id = ANY($1)
            RETURNING id
        """
        rows = await self._db.fetch(sql, ids)
        deleted = len(rows)

        logger.info(f"Deleted {deleted}/{len(ids)} documents")
        return deleted

    async def get_by_ids(
        self,
        ids: list[str],
        include_embeddings: bool = False,
    ) -> list[VectorSearchResult]:
        """
        Retrieve documents by their IDs.

        Args:
            ids: Document IDs to retrieve
            include_embeddings: Whether to include embedding vectors

        Returns:
            List of results (score is 1.0 for exact ID matches)
        """
        if not ids:
            return []

        # Select embedding column only if requested
        embedding_col = ", embedding" if include_embeddings else ""

        sql = f"""
            SELECT
                id,
                platform,
                url,
                title,
                content,
                author_name,
                author_verified,
                author_followers,
                tickers,
                theme_ids,
                spam_score,
                authority_score,
                engagement,
                timestamp
                {embedding_col}
            FROM documents
            WHERE id = ANY($1)
        """
        rows = await self._db.fetch(sql, ids)

        return [
            self._row_to_result(row, score=1.0, include_embedding=include_embeddings)
            for row in rows
        ]

    async def update_authority_score(
        self,
        doc_id: str,
        authority_score: float,
    ) -> bool:
        """
        Update a document's authority score.

        Args:
            doc_id: Document ID
            authority_score: Computed authority score (0.0-1.0)

        Returns:
            True if document was updated
        """
        sql = """
            UPDATE documents
            SET authority_score = $2, updated_at = NOW()
            WHERE id = $1
            RETURNING id
        """
        result = await self._db.fetchval(sql, doc_id, authority_score)
        return result is not None

    async def delete_before_timestamp(self, cutoff: datetime) -> int:
        """
        Delete documents with timestamp before cutoff.

        Used for storage cleanup to remove stale documents.

        Args:
            cutoff: Documents with timestamp before this will be deleted

        Returns:
            Number of documents deleted
        """
        sql = """
            DELETE FROM documents
            WHERE timestamp < $1
            RETURNING id
        """
        rows = await self._db.fetch(sql, cutoff)
        deleted = len(rows)

        logger.info(f"Deleted {deleted} documents before {cutoff.isoformat()}")
        return deleted

    def _row_to_result(
        self,
        row: Any,
        score: float | None = None,
        include_embedding: bool = False,
    ) -> VectorSearchResult:
        """Convert database row to VectorSearchResult."""
        import json

        # Parse engagement JSON if present
        engagement = row.get("engagement", {})
        if isinstance(engagement, str):
            engagement = json.loads(engagement)

        metadata = {
            "platform": row["platform"],
            "url": row.get("url"),
            "title": row.get("title"),
            "content_preview": (row.get("content") or "")[:200],
            "author_name": row.get("author_name"),
            "author_verified": row.get("author_verified", False),
            "author_followers": row.get("author_followers"),
            "tickers": list(row.get("tickers") or []),
            "theme_ids": list(row.get("theme_ids") or []),
            "spam_score": row.get("spam_score", 0.0),
            "authority_score": row.get("authority_score"),
            "engagement": engagement,
            "timestamp": row.get("timestamp").isoformat() if row.get("timestamp") else None,
        }

        # Get similarity score from row or use provided score
        result_score = score if score is not None else float(row.get("similarity", 0.0))

        # Parse embedding if included
        embedding = None
        if include_embedding and "embedding" in row and row["embedding"]:
            emb_value = row["embedding"]
            if isinstance(emb_value, str):
                embedding = [float(x) for x in emb_value.strip("[]").split(",")]
            elif isinstance(emb_value, list):
                embedding = emb_value

        return VectorSearchResult(
            document_id=row["id"],
            score=result_score,
            metadata=metadata,
            embedding=embedding,
        )
