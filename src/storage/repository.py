"""
Document repository for CRUD operations.

Provides high-level database operations for NormalizedDocument storage.
Uses asyncpg for efficient batch operations and supports pgvector
for future embedding storage.
"""

import json
import logging
from datetime import datetime
from typing import Any

import asyncpg
import numpy as np

from src.ingestion.schemas import EngagementMetrics, NormalizedDocument, Platform
from src.storage.aggregate_cache import AggregateCache, cached_aggregate
from src.storage.database import Database
from src.storage.migrations import apply_migrations
from src.storage.pgvector import to_pgvector_literal

logger = logging.getLogger(__name__)


WRITE_CHUNK_ROWS = 500


def batch_write_chunks(pairs: list[tuple[str, Any]]) -> list[list[tuple[str, Any]]]:
    """Prepare ``(id, value)`` pairs for ``UPDATE ... FROM unnest()`` statements.

    A repeated id keeps its last value, as one write per id did (a join would pick
    an arbitrary row). Ids are sorted so concurrent batch writers lock rows in one
    order, and each statement carries at most ``WRITE_CHUNK_ROWS`` rows.
    """
    ordered = sorted(dict(pairs).items(), key=lambda pair: pair[0])
    return [ordered[i : i + WRITE_CHUNK_ROWS] for i in range(0, len(ordered), WRITE_CHUNK_ROWS)]


class DocumentRepository:
    """
    Repository for document storage and retrieval.

    Provides CRUD operations for NormalizedDocument with:
    - Efficient batch inserts
    - Upsert with conflict resolution
    - Query by platform, ticker, date range
    - Vector similarity search (when embeddings available)

    Tables:
        - documents: Main document storage
        - document_tickers: Many-to-many relationship
    """

    def __init__(self, database: Database):
        """
        Initialize repository.

        Args:
            database: Connected Database instance
        """
        self._db = database
        self._aggregate_caches: dict[str, AggregateCache] = {}

    async def create_tables(self) -> None:
        """
        Backward-compatible schema helper.

        Schema ownership now lives in versioned SQL migrations. This wrapper
        remains for tests and older call sites that still expect an async hook.
        """
        await apply_migrations(self._db)
        logger.info("Database schema verified via migrations")

    async def insert(
        self,
        doc: NormalizedDocument,
        *,
        conn: asyncpg.Connection | None = None,
    ) -> bool:
        """
        Insert a document into the database.

        Uses upsert semantics - updates if document already exists.

        Args:
            doc: Document to insert

        Returns:
            True if inserted, False if updated
        """
        sql = """
        INSERT INTO documents (
            id, platform, url, timestamp, fetched_at,
            author_id, author_name, author_followers, author_verified,
            content, content_type, title,
            engagement, tickers, entities_mentioned, keywords_extracted,
            events_extracted, urls_mentioned,
            spam_score, bot_probability, authority_score,
            embedding, sentiment, theme_ids, raw_data
        ) VALUES (
            $1, $2, $3, $4, $5,
            $6, $7, $8, $9,
            $10, $11, $12,
            $13, $14, $15, $16,
            $17, $18,
            $19, $20, $21,
            $22, $23, $24, $25
        )
        ON CONFLICT (id) DO UPDATE SET
            engagement = EXCLUDED.engagement,
            entities_mentioned = EXCLUDED.entities_mentioned,
            keywords_extracted = EXCLUDED.keywords_extracted,
            events_extracted = EXCLUDED.events_extracted,
            spam_score = EXCLUDED.spam_score,
            bot_probability = EXCLUDED.bot_probability,
            authority_score = EXCLUDED.authority_score,
            updated_at = NOW()
        RETURNING (xmax = 0) AS inserted
        """

        executor = conn or self._db
        result = await executor.fetchval(
            sql,
            doc.id,
            doc.platform.value if isinstance(doc.platform, Platform) else doc.platform,
            doc.url,
            doc.timestamp,
            doc.fetched_at,
            doc.author_id,
            doc.author_name,
            doc.author_followers,
            doc.author_verified,
            doc.content,
            doc.content_type,
            doc.title,
            json.dumps(doc.engagement.model_dump()),
            doc.tickers_mentioned,
            json.dumps(doc.entities_mentioned),
            json.dumps(doc.keywords_extracted),
            json.dumps(doc.events_extracted),
            doc.urls_mentioned,
            doc.spam_score,
            doc.bot_probability,
            doc.authority_score,
            doc.embedding,
            json.dumps(doc.sentiment) if doc.sentiment else None,
            doc.theme_ids,
            json.dumps(doc.raw_data) if doc.raw_data else None,
        )

        return bool(result)

    async def get_dedup_signature_by_exact_fingerprint(
        self,
        exact_fingerprint: str,
        *,
        conn: asyncpg.Connection | None = None,
    ) -> dict[str, Any] | None:
        """Get a persisted dedupe signature by exact fingerprint."""
        query = """
        SELECT document_id, canonical_document_id, exact_fingerprint, minhash_signature
        FROM document_dedup_signatures
        WHERE exact_fingerprint = $1
        """
        executor = conn or self._db
        row = await executor.fetchrow(query, exact_fingerprint)
        return dict(row) if row is not None else None

    async def fetch_dedup_signatures(
        self,
        document_ids: list[str],
        *,
        conn: asyncpg.Connection | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch dedupe signatures for a set of canonical document IDs."""
        if not document_ids:
            return []
        query = """
        SELECT document_id, canonical_document_id, exact_fingerprint, minhash_signature
        FROM document_dedup_signatures
        WHERE document_id = ANY($1::text[])
        """
        executor = conn or self._db
        rows = await executor.fetch(query, document_ids)
        return [dict(row) for row in rows]

    async def list_dedup_signatures(
        self,
        *,
        conn: asyncpg.Connection | None = None,
    ) -> list[dict[str, Any]]:
        """List all persisted dedupe signatures."""
        query = """
        SELECT document_id, canonical_document_id, exact_fingerprint, minhash_signature
        FROM document_dedup_signatures
        ORDER BY created_at ASC
        """
        executor = conn or self._db
        rows = await executor.fetch(query)
        return [dict(row) for row in rows]

    async def upsert_dedup_signature(
        self,
        *,
        document_id: str,
        canonical_document_id: str,
        exact_fingerprint: str,
        minhash_signature: list[str],
        conn: asyncpg.Connection | None = None,
    ) -> None:
        """Persist or refresh the canonical dedupe signature for a stored document."""
        query = """
        INSERT INTO document_dedup_signatures (
            document_id, canonical_document_id, exact_fingerprint, minhash_signature
        ) VALUES ($1, $2, $3, $4)
        ON CONFLICT (document_id) DO UPDATE
        SET canonical_document_id = EXCLUDED.canonical_document_id,
            exact_fingerprint = EXCLUDED.exact_fingerprint,
            minhash_signature = EXCLUDED.minhash_signature,
            updated_at = NOW()
        """
        executor = conn or self._db
        await executor.execute(
            query,
            document_id,
            canonical_document_id,
            exact_fingerprint,
            json.dumps(minhash_signature),
        )

    async def insert_batch(
        self,
        docs: list[NormalizedDocument],
    ) -> tuple[int, int]:
        """
        Insert multiple documents efficiently.

        Uses executemany for batch insertion with upsert semantics.

        Args:
            docs: Documents to insert

        Returns:
            Tuple of (inserted_count, updated_count)
        """
        if not docs:
            return 0, 0

        sql = """
        INSERT INTO documents (
            id, platform, url, timestamp, fetched_at,
            author_id, author_name, author_followers, author_verified,
            content, content_type, title,
            engagement, tickers, entities_mentioned, keywords_extracted,
            events_extracted, urls_mentioned,
            spam_score, bot_probability, authority_score,
            raw_data
        ) VALUES (
            $1, $2, $3, $4, $5,
            $6, $7, $8, $9,
            $10, $11, $12,
            $13, $14, $15, $16,
            $17, $18,
            $19, $20, $21,
            $22
        )
        ON CONFLICT (id) DO UPDATE SET
            engagement = EXCLUDED.engagement,
            entities_mentioned = EXCLUDED.entities_mentioned,
            keywords_extracted = EXCLUDED.keywords_extracted,
            events_extracted = EXCLUDED.events_extracted,
            spam_score = EXCLUDED.spam_score,
            bot_probability = EXCLUDED.bot_probability,
            authority_score = EXCLUDED.authority_score,
            updated_at = NOW()
        """

        # Prepare batch data
        batch_data = [
            (
                doc.id,
                doc.platform.value if isinstance(doc.platform, Platform) else doc.platform,
                doc.url,
                doc.timestamp,
                doc.fetched_at,
                doc.author_id,
                doc.author_name,
                doc.author_followers,
                doc.author_verified,
                doc.content,
                doc.content_type,
                doc.title,
                json.dumps(doc.engagement.model_dump()),
                doc.tickers_mentioned,
                json.dumps(doc.entities_mentioned),
                json.dumps(doc.keywords_extracted),
                json.dumps(doc.events_extracted),
                doc.urls_mentioned,
                doc.spam_score,
                doc.bot_probability,
                doc.authority_score,
                json.dumps(doc.raw_data) if doc.raw_data else None,
            )
            for doc in docs
        ]

        async with self._db.acquire() as conn:
            await conn.executemany(sql, batch_data)

        logger.info(f"Batch inserted {len(docs)} documents")
        return len(docs), 0  # Can't easily distinguish inserts vs updates in batch

    async def get_by_id(self, doc_id: str) -> NormalizedDocument | None:
        """
        Get document by ID.

        Args:
            doc_id: Document ID

        Returns:
            Document or None if not found
        """
        sql = "SELECT * FROM documents WHERE id = $1"
        row = await self._db.fetchrow(sql, doc_id)

        if row is None:
            return None

        return self._row_to_document(row)

    async def get_by_ids(self, doc_ids: list[str]) -> list[NormalizedDocument]:
        """Get documents by IDs in the caller's requested order."""
        if not doc_ids:
            return []

        sql = "SELECT * FROM documents WHERE id = ANY($1::text[])"
        rows = await self._db.fetch(sql, doc_ids)
        documents_by_id = {row["id"]: self._row_to_document(row) for row in rows}
        return [documents_by_id[doc_id] for doc_id in doc_ids if doc_id in documents_by_id]

    async def exists(self, doc_id: str) -> bool:
        """
        Check if document exists.

        Args:
            doc_id: Document ID

        Returns:
            True if document exists
        """
        sql = "SELECT EXISTS(SELECT 1 FROM documents WHERE id = $1)"
        return await self._db.fetchval(sql, doc_id)

    async def get_by_platform(
        self,
        platform: Platform,
        limit: int = 100,
        offset: int = 0,
        since: datetime | None = None,
    ) -> list[NormalizedDocument]:
        """
        Get documents by platform.

        Args:
            platform: Platform to filter by
            limit: Maximum documents to return
            offset: Offset for pagination
            since: Optional timestamp filter

        Returns:
            List of documents
        """
        if since:
            sql = """
                SELECT * FROM documents
                WHERE platform = $1 AND timestamp >= $2
                ORDER BY timestamp DESC
                LIMIT $3 OFFSET $4
            """
            rows = await self._db.fetch(
                sql,
                platform.value,
                since,
                limit,
                offset,
            )
        else:
            sql = """
                SELECT * FROM documents
                WHERE platform = $1
                ORDER BY timestamp DESC
                LIMIT $2 OFFSET $3
            """
            rows = await self._db.fetch(sql, platform.value, limit, offset)

        return [self._row_to_document(row) for row in rows]

    async def get_by_ticker(
        self,
        ticker: str,
        limit: int = 100,
        since: datetime | None = None,
    ) -> list[NormalizedDocument]:
        """
        Get documents mentioning a ticker.

        Args:
            ticker: Ticker symbol
            limit: Maximum documents to return
            since: Optional timestamp filter

        Returns:
            List of documents
        """
        ticker = ticker.upper()

        if since:
            sql = """
                SELECT * FROM documents
                WHERE tickers @> ARRAY[$1]::text[] AND timestamp >= $2
                ORDER BY timestamp DESC
                LIMIT $3
            """
            rows = await self._db.fetch(sql, ticker, since, limit)
        else:
            sql = """
                SELECT * FROM documents
                WHERE tickers @> ARRAY[$1]::text[]
                ORDER BY timestamp DESC
                LIMIT $2
            """
            rows = await self._db.fetch(sql, ticker, limit)

        return [self._row_to_document(row) for row in rows]

    async def search_content(
        self,
        query: str,
        limit: int = 100,
    ) -> list[NormalizedDocument]:
        """
        Full-text search on document content.

        Args:
            query: Search query
            limit: Maximum documents to return

        Returns:
            List of matching documents
        """
        sql = """
            SELECT *, ts_rank_cd(to_tsvector('english', content), query) AS rank
            FROM documents, plainto_tsquery('english', $1) query
            WHERE to_tsvector('english', content) @@ query
            ORDER BY rank DESC
            LIMIT $2
        """
        rows = await self._db.fetch(sql, query, limit)
        return [self._row_to_document(row) for row in rows]

    async def get_document_count(
        self,
        platform: Platform | None = None,
        since: datetime | None = None,
    ) -> int:
        """
        Get count of documents.

        Args:
            platform: Optional platform filter
            since: Optional timestamp filter

        Returns:
            Document count
        """
        conditions = []
        params: list[Any] = []
        param_idx = 1

        if platform:
            conditions.append(f"platform = ${param_idx}")
            params.append(platform.value)
            param_idx += 1

        if since:
            conditions.append(f"timestamp >= ${param_idx}")
            params.append(since)

        where_clause = " AND ".join(conditions) if conditions else "TRUE"
        sql = f"SELECT COUNT(*) FROM documents WHERE {where_clause}"

        return await self._db.fetchval(sql, *params)

    async def delete_old_documents(
        self,
        days: int = 30,
    ) -> int:
        """
        Delete documents older than specified days.

        Args:
            days: Age threshold in days

        Returns:
            Number of deleted documents
        """
        sql = """
            DELETE FROM documents
            WHERE timestamp < NOW() - make_interval(days => $1)
            RETURNING id
        """
        result = await self._db.fetch(sql, days)
        count = len(result)
        logger.info(f"Deleted {count} documents older than {days} days")
        return count

    async def record_metric(
        self,
        name: str,
        value: float,
        dimensions: dict[str, str] | None = None,
    ) -> None:
        """
        Record a processing metric.

        Args:
            name: Metric name
            value: Metric value
            dimensions: Optional dimension labels
        """
        sql = """
            INSERT INTO processing_metrics (metric_name, metric_value, dimensions)
            VALUES ($1, $2, $3)
        """
        await self._db.execute(
            sql,
            name,
            value,
            json.dumps(dimensions or {}),
        )

    # Entity query methods

    async def get_documents_by_entity(
        self,
        entity_type: str,
        entity_normalized: str,
        limit: int = 100,
        since: datetime | None = None,
    ) -> list[NormalizedDocument]:
        """
        Get documents mentioning a specific entity.

        Uses JSONB containment query on entities_mentioned.

        Args:
            entity_type: Entity type (COMPANY, PRODUCT, TECHNOLOGY, METRIC)
            entity_normalized: Normalized entity name to search for
            limit: Maximum documents to return
            since: Optional timestamp filter

        Returns:
            List of documents mentioning the entity
        """
        # Build JSONB containment query
        entity_filter = json.dumps([{"type": entity_type, "normalized": entity_normalized}])

        if since:
            sql = """
                SELECT * FROM documents
                WHERE entities_mentioned @> $1::jsonb
                  AND timestamp >= $2
                ORDER BY timestamp DESC
                LIMIT $3
            """
            rows = await self._db.fetch(sql, entity_filter, since, limit)
        else:
            sql = """
                SELECT * FROM documents
                WHERE entities_mentioned @> $1::jsonb
                ORDER BY timestamp DESC
                LIMIT $2
            """
            rows = await self._db.fetch(sql, entity_filter, limit)

        return [self._row_to_document(row) for row in rows]

    @cached_aggregate
    async def get_entity_counts(
        self,
        entity_type: str | None = None,
        limit: int = 50,
    ) -> list[tuple[str, str, int]]:
        """
        Get counts of entities by type and normalized name.

        Args:
            entity_type: Optional entity type filter
            limit: Maximum results to return

        Returns:
            List of (type, normalized, count) tuples
        """
        if entity_type:
            sql = """
                SELECT
                    entity->>'type' AS type,
                    entity->>'normalized' AS normalized,
                    COUNT(*) AS cnt
                FROM documents,
                     jsonb_array_elements(entities_mentioned) AS entity
                WHERE entity->>'type' = $1
                GROUP BY entity->>'type', entity->>'normalized'
                ORDER BY cnt DESC
                LIMIT $2
            """
            rows = await self._db.fetch(sql, entity_type, limit)
        else:
            sql = """
                SELECT
                    entity->>'type' AS type,
                    entity->>'normalized' AS normalized,
                    COUNT(*) AS cnt
                FROM documents,
                     jsonb_array_elements(entities_mentioned) AS entity
                GROUP BY entity->>'type', entity->>'normalized'
                ORDER BY cnt DESC
                LIMIT $1
            """
            rows = await self._db.fetch(sql, limit)

        return [(row["type"], row["normalized"], row["cnt"]) for row in rows]

    # Embedding methods

    async def update_embedding(
        self,
        doc_id: str,
        embedding: list[float],
    ) -> bool:
        """
        Update a document's FinBERT embedding vector.

        Args:
            doc_id: Document ID
            embedding: 768-dimensional embedding vector

        Returns:
            True if document was updated, False if not found
        """
        # Convert list to pgvector string format
        embedding_str = to_pgvector_literal(embedding)
        sql = """
            UPDATE documents
            SET embedding = $2, updated_at = NOW()
            WHERE id = $1
            RETURNING id
        """
        result = await self._db.fetchval(sql, doc_id, embedding_str)
        return result is not None

    async def update_embedding_minilm(
        self,
        doc_id: str,
        embedding: list[float],
    ) -> bool:
        """
        Update a document's MiniLM embedding vector.

        Args:
            doc_id: Document ID
            embedding: 384-dimensional embedding vector

        Returns:
            True if document was updated, False if not found
        """
        # Convert list to pgvector string format
        embedding_str = to_pgvector_literal(embedding)
        sql = """
            UPDATE documents
            SET embedding_minilm = $2, updated_at = NOW()
            WHERE id = $1
            RETURNING id
        """
        result = await self._db.fetchval(sql, doc_id, embedding_str)
        return result is not None

    async def update_embedding_batch(
        self,
        updates: list[tuple[str, list[float]]],
        *,
        minilm: bool = False,
    ) -> set[str]:
        """
        Batch update document embeddings using a single UNNEST query.

        Args:
            updates: List of (doc_id, embedding) tuples
            minilm: If True, update ``embedding_minilm``; otherwise ``embedding``

        Returns:
            Set of document IDs that were updated
        """
        if not updates:
            return set()
        column = "embedding_minilm" if minilm else "embedding"
        sql = f"""
            UPDATE documents AS d
            SET {column} = v.emb::vector, updated_at = NOW()
            FROM unnest($1::text[], $2::text[]) AS v(id, emb)
            WHERE d.id = v.id
            RETURNING d.id
        """
        updated: set[str] = set()
        for chunk in batch_write_chunks(updates):
            rows = await self._db.fetch(
                sql,
                [doc_id for doc_id, _ in chunk],
                [to_pgvector_literal(embedding) for _, embedding in chunk],
            )
            updated.update(row["id"] for row in rows)
        return updated

    async def update_sentiment(
        self,
        doc_id: str,
        sentiment: dict[str, Any],
    ) -> bool:
        """
        Update a document's sentiment analysis.

        Args:
            doc_id: Document ID
            sentiment: Sentiment analysis result dictionary

        Returns:
            True if document was updated, False if not found
        """
        sql = """
            UPDATE documents
            SET sentiment = $2, updated_at = NOW()
            WHERE id = $1
            RETURNING id
        """
        result = await self._db.fetchval(sql, doc_id, json.dumps(sentiment))
        return result is not None

    async def update_sentiment_batch(
        self,
        updates: list[tuple[str, dict[str, Any]]],
    ) -> set[str]:
        """
        Batch update document sentiment results using a single UNNEST query.

        Args:
            updates: List of (doc_id, sentiment_dict) tuples

        Returns:
            Set of document IDs that were updated
        """
        if not updates:
            return set()
        sql = """
            UPDATE documents AS d
            SET sentiment = v.sent::jsonb, updated_at = NOW()
            FROM unnest($1::text[], $2::text[]) AS v(id, sent)
            WHERE d.id = v.id
            RETURNING d.id
        """
        updated: set[str] = set()
        for chunk in batch_write_chunks(updates):
            rows = await self._db.fetch(
                sql,
                [doc_id for doc_id, _ in chunk],
                [json.dumps(sentiment) for _, sentiment in chunk],
            )
            updated.update(row["id"] for row in rows)
        return updated

    async def update_themes(
        self,
        doc_id: str,
        theme_ids: list[str],
    ) -> bool:
        """
        Add theme IDs to a document's theme_ids array (merge, no duplicates).

        Uses array concatenation + DISTINCT unnest to safely merge
        new theme_ids with any existing ones, supporting concurrent
        workers assigning different themes.

        Args:
            doc_id: Document ID
            theme_ids: Theme IDs to add

        Returns:
            True if document was updated, False if not found
        """
        sql = """
            UPDATE documents
            SET theme_ids = (
                SELECT ARRAY(SELECT DISTINCT unnest(theme_ids || $2))
            ),
            updated_at = NOW()
            WHERE id = $1
            RETURNING id
        """
        result = await self._db.fetchval(sql, doc_id, theme_ids)
        return result is not None

    async def add_theme_batch(
        self,
        assignments: list[tuple[str, str]],
        *,
        conn: asyncpg.Connection | None = None,
    ) -> None:
        """``update_themes`` for many (doc_id, theme_id) pairs in one statement.

        Pairs are grouped per document (an UPDATE ... FROM applies only one
        join row to a target row) and rows are locked in id order, so
        concurrent batches cannot deadlock.
        """
        if not assignments:
            return
        sql = """
            UPDATE documents AS d
            SET theme_ids = (
                SELECT ARRAY(SELECT DISTINCT unnest(d.theme_ids || v.theme_ids))
            ),
            updated_at = NOW()
            FROM (
                SELECT id, array_agg(theme_id) AS theme_ids
                FROM unnest($1::text[], $2::text[]) AS u(id, theme_id)
                GROUP BY id
                ORDER BY id
            ) AS v
            WHERE d.id = v.id
        """
        await (conn or self._db).execute(
            sql, [doc_id for doc_id, _ in assignments], [tid for _, tid in assignments]
        )

    async def get_documents_without_sentiment(
        self,
        limit: int = 100,
        platform: Platform | None = None,
    ) -> list[NormalizedDocument]:
        """
        Get documents that don't have sentiment analysis yet.

        Useful for backfilling sentiment on existing documents.

        Args:
            limit: Maximum documents to return
            platform: Optional platform filter

        Returns:
            List of documents without sentiment
        """
        if platform:
            sql = """
                SELECT * FROM documents
                WHERE sentiment IS NULL AND platform = $1
                ORDER BY created_at DESC
                LIMIT $2
            """
            rows = await self._db.fetch(sql, platform.value, limit)
        else:
            sql = """
                SELECT * FROM documents
                WHERE sentiment IS NULL
                ORDER BY created_at DESC
                LIMIT $1
            """
            rows = await self._db.fetch(sql, limit)

        return [self._row_to_document(row) for row in rows]

    async def get_documents_without_embedding(
        self,
        limit: int = 100,
        platform: Platform | None = None,
    ) -> list[NormalizedDocument]:
        """
        Get documents that don't have embeddings yet.

        Useful for backfilling embeddings on existing documents.

        Args:
            limit: Maximum documents to return
            platform: Optional platform filter

        Returns:
            List of documents without embeddings
        """
        if platform:
            sql = """
                SELECT * FROM documents
                WHERE embedding IS NULL AND platform = $1
                ORDER BY created_at DESC
                LIMIT $2
            """
            rows = await self._db.fetch(sql, platform.value, limit)
        else:
            sql = """
                SELECT * FROM documents
                WHERE embedding IS NULL
                ORDER BY created_at DESC
                LIMIT $1
            """
            rows = await self._db.fetch(sql, limit)

        return [self._row_to_document(row) for row in rows]

    async def similarity_search(
        self,
        embedding: list[float],
        limit: int = 10,
        threshold: float = 0.7,
        platform: Platform | None = None,
        exclude_doc_ids: list[str] | None = None,
    ) -> list[tuple[NormalizedDocument, float]]:
        """
        Find documents similar to a given embedding using cosine similarity.

        Uses pgvector's HNSW index for efficient approximate nearest neighbor search.

        Args:
            embedding: Query embedding vector (768 dimensions)
            limit: Maximum documents to return
            threshold: Minimum similarity score (0-1, higher = more similar)
            platform: Optional platform filter
            exclude_doc_ids: Optional list of document IDs to exclude

        Returns:
            List of (document, similarity_score) tuples, sorted by similarity
        """
        # Build query with optional filters
        conditions = ["embedding IS NOT NULL"]
        params: list[Any] = [embedding]
        param_idx = 2

        if platform:
            conditions.append(f"platform = ${param_idx}")
            params.append(platform.value)
            param_idx += 1

        if exclude_doc_ids:
            conditions.append(f"id != ALL(${param_idx})")
            params.append(exclude_doc_ids)
            param_idx += 1

        where_clause = " AND ".join(conditions)

        # Use cosine distance operator (<=>), convert to similarity (1 - distance)
        sql = f"""
            SELECT *,
                   1 - (embedding <=> $1) AS similarity
            FROM documents
            WHERE {where_clause}
              AND 1 - (embedding <=> $1) >= ${param_idx}
            ORDER BY embedding <=> $1
            LIMIT ${param_idx + 1}
        """
        params.extend([threshold, limit])

        rows = await self._db.fetch(sql, *params)

        return [(self._row_to_document(row), float(row["similarity"])) for row in rows]

    async def similarity_search_minilm(
        self,
        embedding: list[float],
        limit: int = 10,
        threshold: float = 0.7,
        platform: Platform | None = None,
        exclude_doc_ids: list[str] | None = None,
    ) -> list[tuple[NormalizedDocument, float]]:
        """
        Find documents similar to a given MiniLM embedding using cosine similarity.

        Uses pgvector's HNSW index for efficient approximate nearest neighbor search.

        Args:
            embedding: Query embedding vector (384 dimensions)
            limit: Maximum documents to return
            threshold: Minimum similarity score (0-1, higher = more similar)
            platform: Optional platform filter
            exclude_doc_ids: Optional list of document IDs to exclude

        Returns:
            List of (document, similarity_score) tuples, sorted by similarity
        """
        # Build query with optional filters
        conditions = ["embedding_minilm IS NOT NULL"]
        params: list[Any] = [embedding]
        param_idx = 2

        if platform:
            conditions.append(f"platform = ${param_idx}")
            params.append(platform.value)
            param_idx += 1

        if exclude_doc_ids:
            conditions.append(f"id != ALL(${param_idx})")
            params.append(exclude_doc_ids)
            param_idx += 1

        where_clause = " AND ".join(conditions)

        # Use cosine distance operator (<=>), convert to similarity (1 - distance)
        sql = f"""
            SELECT *,
                   1 - (embedding_minilm <=> $1) AS similarity
            FROM documents
            WHERE {where_clause}
              AND 1 - (embedding_minilm <=> $1) >= ${param_idx}
            ORDER BY embedding_minilm <=> $1
            LIMIT ${param_idx + 1}
        """
        params.extend([threshold, limit])

        rows = await self._db.fetch(sql, *params)

        return [(self._row_to_document(row), float(row["similarity"])) for row in rows]

    async def get_embedding_stats(self) -> dict[str, Any]:
        """
        Get statistics about embeddings in the database.

        Returns:
            Dictionary with embedding statistics for both FinBERT and MiniLM
        """
        sql = """
            SELECT
                COUNT(*) AS total_documents,
                COUNT(embedding) AS documents_with_finbert,
                COUNT(embedding_minilm) AS documents_with_minilm,
                COUNT(*) - COUNT(embedding) AS documents_without_finbert,
                COUNT(*) - COUNT(embedding_minilm) AS documents_without_minilm,
                COUNT(embedding) * 100.0 / NULLIF(COUNT(*), 0) AS finbert_coverage_pct,
                COUNT(embedding_minilm) * 100.0 / NULLIF(COUNT(*), 0) AS minilm_coverage_pct
            FROM documents
        """
        row = await self._db.fetchrow(sql)

        return {
            "total_documents": row["total_documents"],
            "documents_with_finbert": row["documents_with_finbert"],
            "documents_with_minilm": row["documents_with_minilm"],
            "documents_without_finbert": row["documents_without_finbert"],
            "documents_without_minilm": row["documents_without_minilm"],
            "finbert_coverage_pct": round(row["finbert_coverage_pct"] or 0, 2),
            "minilm_coverage_pct": round(row["minilm_coverage_pct"] or 0, 2),
        }

    def _parse_embedding(self, value: str | list | None) -> list[float] | None:
        """Parse pgvector string to list of floats."""
        if value is None:
            return None
        if isinstance(value, list):
            return value
        # pgvector returns string like "[0.1,0.2,...]"
        if isinstance(value, str):
            return [float(x) for x in value.strip("[]").split(",")]
        return None

    def _row_to_document(self, row: asyncpg.Record) -> NormalizedDocument:
        """Convert database row to NormalizedDocument."""
        # Parse engagement JSON
        engagement_data = row["engagement"]
        if isinstance(engagement_data, str):
            engagement_data = json.loads(engagement_data)
        engagement = EngagementMetrics(**engagement_data)

        # Parse sentiment JSON
        sentiment = row.get("sentiment")
        if isinstance(sentiment, str):
            sentiment = json.loads(sentiment)

        # Parse raw_data JSON
        raw_data = row.get("raw_data")
        if isinstance(raw_data, str):
            raw_data = json.loads(raw_data)

        # Parse entities_mentioned JSON
        entities_mentioned = row.get("entities_mentioned", [])
        if isinstance(entities_mentioned, str):
            entities_mentioned = json.loads(entities_mentioned)

        # Parse keywords_extracted JSON
        keywords_extracted = row.get("keywords_extracted", [])
        if isinstance(keywords_extracted, str):
            keywords_extracted = json.loads(keywords_extracted)

        # Parse events_extracted JSON
        events_extracted = row.get("events_extracted", [])
        if isinstance(events_extracted, str):
            events_extracted = json.loads(events_extracted)

        return NormalizedDocument(
            id=row["id"],
            platform=Platform(row["platform"]),
            url=row.get("url"),
            timestamp=row["timestamp"],
            fetched_at=row.get("fetched_at", row["timestamp"]),
            author_id=row["author_id"],
            author_name=row["author_name"],
            author_followers=row.get("author_followers"),
            author_verified=row.get("author_verified", False),
            content=row["content"],
            content_type=row.get("content_type", "post"),
            title=row.get("title"),
            engagement=engagement,
            tickers_mentioned=list(row.get("tickers", [])),
            entities_mentioned=entities_mentioned or [],
            keywords_extracted=keywords_extracted or [],
            events_extracted=events_extracted or [],
            urls_mentioned=list(row.get("urls_mentioned", [])),
            spam_score=row.get("spam_score", 0.0),
            bot_probability=row.get("bot_probability", 0.0),
            authority_score=row.get("authority_score"),
            embedding=self._parse_embedding(row.get("embedding")),
            embedding_minilm=self._parse_embedding(row.get("embedding_minilm")),
            sentiment=sentiment,
            theme_ids=list(row.get("theme_ids", [])),
            raw_data=raw_data or {},
        )

    # Projection queries for batch processing

    async def get_with_embeddings_since(
        self,
        since: datetime,
        until: datetime,
        limit: int = 50_000,
    ) -> list[dict[str, Any]]:
        """
        Get lightweight document projections with FinBERT embeddings in a time window.

        Returns only the fields batch clustering reads, avoiding materialization
        of large JSONB blobs and engagement objects for memory efficiency at scale.

        Args:
            since: Start of time window (inclusive).
            until: End of time window (exclusive).
            limit: Maximum documents to return.

        Returns:
            List of dicts with keys: id, content, embedding, authority_score,
            theme_ids. Embedding is a float32 ndarray.
        """
        # vector_send() is pgvector's binary wire format (uint16 dim, uint16
        # unused, big-endian float4s): reading it as bytea avoids parsing ~9 KB
        # of text per row and the 768 boxed floats a list[float] costs.
        sql = """
            SELECT id, content, vector_send(embedding) AS embedding,
                   authority_score, theme_ids
            FROM documents
            WHERE embedding IS NOT NULL
              AND timestamp >= $1
              AND timestamp < $2
            ORDER BY timestamp DESC
            LIMIT $3
        """
        rows = await self._db.fetch(sql, since, until, limit)
        return [
            {
                "id": row["id"],
                "content": row["content"],
                "embedding": np.frombuffer(row["embedding"], dtype=">f4", offset=4).astype(
                    np.float32
                ),
                "authority_score": row["authority_score"],
                "theme_ids": list(row["theme_ids"]),
            }
            for row in rows
        ]

    # Sentiment aggregation query methods

    async def get_sentiments_for_ticker(
        self,
        ticker: str,
        since: datetime,
        until: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """
        Get sentiment data for documents mentioning a ticker.

        Returns lightweight sentiment records for aggregation, not full documents.

        Args:
            ticker: Ticker symbol (case-insensitive)
            since: Start of time window
            until: End of time window (defaults to now)

        Returns:
            List of sentiment records with fields:
            - document_id, timestamp, platform, authority_score,
              sentiment (dict of the stored label/confidence/scores keys)
        """
        return await self._fetch_sentiments("tickers", ticker.upper(), since, until)

    async def get_sentiments_for_theme(
        self,
        theme_id: str,
        since: datetime,
        until: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """
        Get sentiment data for documents in a theme.

        Returns lightweight sentiment records for aggregation, not full documents.

        Args:
            theme_id: Theme identifier
            since: Start of time window
            until: End of time window (defaults to now)

        Returns:
            List of sentiment records with fields:
            - document_id, timestamp, platform, authority_score,
              sentiment (dict of the stored label/confidence/scores keys)
        """
        return await self._fetch_sentiments("theme_ids", theme_id, since, until)

    async def _fetch_sentiments(
        self,
        array_column: str,
        value: str,
        since: datetime,
        until: datetime | None,
    ) -> list[dict[str, Any]]:
        """Sentiment rows for documents whose ``array_column`` contains ``value``.

        ``@>`` (not ``= ANY``) lets the GIN index on the array column drive the
        scan. Only the keys aggregation reads leave the database: the stored
        payload also carries per-entity sentiments with context text, which
        dominated transfer and decode cost. A payload with none of those keys
        comes back whole, as before, so consumers' truthiness checks see the
        same value (non-object payloads are skipped by every consumer either
        way).
        """
        sql = f"""
            SELECT
                id AS document_id,
                timestamp,
                platform,
                authority_score,
                sentiment->'label' AS label,
                sentiment->'confidence' AS confidence,
                sentiment->'scores' AS scores,
                CASE WHEN sentiment ?| ARRAY['label', 'confidence', 'scores']
                     THEN NULL ELSE sentiment END AS raw_sentiment
            FROM documents
            WHERE {array_column} @> ARRAY[$1]::text[]
              AND sentiment IS NOT NULL
              AND timestamp >= $2
              AND timestamp <= $3
            ORDER BY timestamp DESC
        """
        rows = await self._db.fetch(sql, value, since, until or datetime.now())
        return [
            {
                "document_id": row["document_id"],
                "timestamp": row["timestamp"],
                "platform": row["platform"],
                "authority_score": row["authority_score"],
                "sentiment": json.loads(row["raw_sentiment"])
                if row["raw_sentiment"] is not None
                else {
                    key: json.loads(row[key])
                    for key in ("label", "confidence", "scores")
                    if row[key] is not None
                },
            }
            for row in rows
        ]

    async def get_events_by_tickers(
        self,
        tickers: list[str],
        since: datetime,
        until: datetime | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Get events whose tickers overlap with the given list.

        Uses the GIN index on events.tickers with the && (overlap) operator
        for efficient set intersection queries.

        Args:
            tickers: Ticker symbols to match against event tickers.
            since: Start of time window (inclusive).
            until: End of time window (optional, defaults to now).
            event_type: Optional event type filter.
            limit: Maximum events to return.

        Returns:
            List of event dicts with all event table columns.
        """
        if not tickers:
            return []

        until = until or datetime.now()

        conditions = ["tickers && $1::text[]", "created_at >= $2"]
        params: list[Any] = [tickers, since]
        param_idx = 3

        conditions.append(f"created_at <= ${param_idx}")
        params.append(until)
        param_idx += 1

        if event_type:
            conditions.append(f"event_type = ${param_idx}")
            params.append(event_type)
            param_idx += 1

        where_clause = " AND ".join(conditions)
        sql = f"""
            SELECT event_id, doc_id, event_type, actor, action, object,
                   time_ref, quantity, tickers, confidence, span_start,
                   span_end, extractor_version, created_at
            FROM events
            WHERE {where_clause}
            ORDER BY created_at DESC
            LIMIT ${param_idx}
        """
        params.append(limit)

        rows = await self._db.fetch(sql, *params)

        return [
            {
                "event_id": row["event_id"],
                "doc_id": row["doc_id"],
                "event_type": row["event_type"],
                "actor": row["actor"],
                "action": row["action"],
                "object": row["object"],
                "time_ref": row["time_ref"],
                "quantity": row["quantity"],
                "tickers": list(row.get("tickers", [])),
                "confidence": row["confidence"],
                "span_start": row["span_start"],
                "span_end": row["span_end"],
                "extractor_version": row["extractor_version"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    async def get_events_by_tickers_batch(
        self,
        ticker_groups: dict[str, list[str]],
        since: datetime,
        until: datetime | None = None,
        event_type: str | None = None,
        limit_per_group: int = 60,
    ) -> dict[str, list[dict[str, Any]]]:
        """``get_events_by_tickers`` for several ticker groups in one round trip.

        Each group runs that method's query (``tickers && group ORDER BY
        created_at DESC LIMIT n``) as a LATERAL subquery, so at most
        ``len(ticker_groups) * limit_per_group`` rows leave the database.
        """
        result: dict[str, list[dict[str, Any]]] = {gid: [] for gid in ticker_groups}
        pairs = [(gid, ticker) for gid, tickers in ticker_groups.items() for ticker in tickers]
        if not pairs or limit_per_group <= 0:
            return result

        params: list[Any] = [
            [gid for gid, _ in pairs],
            [ticker for _, ticker in pairs],
            since,
            until or datetime.now(),
            limit_per_group,
        ]
        event_type_clause = ""
        if event_type:
            event_type_clause = "AND event_type = $6"
            params.append(event_type)

        sql = f"""
            WITH groups AS (
                SELECT group_id, array_agg(ticker) AS tickers
                FROM unnest($1::text[], $2::text[]) AS g(group_id, ticker)
                GROUP BY group_id
            )
            SELECT g.group_id, e.*
            FROM groups g
            CROSS JOIN LATERAL (
                SELECT event_id, doc_id, event_type, actor, action, object,
                       time_ref, quantity, tickers, confidence, span_start,
                       span_end, extractor_version, created_at
                FROM events
                WHERE tickers && g.tickers
                  AND created_at >= $3
                  AND created_at <= $4
                  {event_type_clause}
                ORDER BY created_at DESC
                LIMIT $5
            ) e
            ORDER BY g.group_id, e.created_at DESC
        """

        rows = await self._db.fetch(sql, *params)
        for row in rows:
            result[row["group_id"]].append(
                {
                    "event_id": row["event_id"],
                    "doc_id": row["doc_id"],
                    "event_type": row["event_type"],
                    "actor": row["actor"],
                    "action": row["action"],
                    "object": row["object"],
                    "time_ref": row["time_ref"],
                    "quantity": row["quantity"],
                    "tickers": list(row.get("tickers", [])),
                    "confidence": row["confidence"],
                    "span_start": row["span_start"],
                    "span_end": row["span_end"],
                    "extractor_version": row["extractor_version"],
                    "created_at": row["created_at"],
                }
            )
        return result

    def _build_document_filters(
        self,
        *,
        platform: str | None = None,
        content_type: str | None = None,
        ticker: str | None = None,
        q: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        max_spam: float | None = None,
        min_authority: float | None = None,
        active_sources_only: bool = False,
        param_idx: int = 1,
    ) -> tuple[str, list[Any], int]:
        """
        Build WHERE clause from optional document filters.

        Returns (where_clause, params, next_param_idx). Reused by
        list_documents and list_documents_count to avoid SQL duplication.
        """
        conditions: list[str] = []
        params: list[Any] = []

        if platform is not None:
            conditions.append(f"platform = ${param_idx}")
            params.append(platform)
            param_idx += 1

        if content_type is not None:
            conditions.append(f"content_type = ${param_idx}")
            params.append(content_type)
            param_idx += 1

        if ticker is not None:
            conditions.append(f"tickers @> ARRAY[${param_idx}]::text[]")
            params.append(ticker.upper())
            param_idx += 1

        if q is not None:
            conditions.append(
                f"to_tsvector('english', content) @@ plainto_tsquery('english', ${param_idx})"
            )
            params.append(q)
            param_idx += 1

        if since is not None:
            conditions.append(f"timestamp >= ${param_idx}")
            params.append(since)
            param_idx += 1

        if until is not None:
            conditions.append(f"timestamp <= ${param_idx}")
            params.append(until)
            param_idx += 1

        if max_spam is not None:
            conditions.append(f"spam_score <= ${param_idx}")
            params.append(max_spam)
            param_idx += 1

        if min_authority is not None:
            conditions.append(f"authority_score >= ${param_idx}")
            params.append(min_authority)
            param_idx += 1

        if active_sources_only:
            conditions.append(
                "NOT EXISTS ("
                "SELECT 1 FROM sources s "
                "WHERE s.platform = documents.platform "
                "AND s.identifier = documents.author_id "
                "AND s.is_active = FALSE"
                ")"
            )

        where_clause = " AND ".join(conditions) if conditions else "TRUE"
        return where_clause, params, param_idx

    async def list_documents(
        self,
        *,
        platform: str | None = None,
        content_type: str | None = None,
        ticker: str | None = None,
        q: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        max_spam: float | None = None,
        min_authority: float | None = None,
        active_sources_only: bool = False,
        sort: str = "timestamp",
        order: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> list[asyncpg.Record]:
        """
        List documents with a lightweight projection (no embeddings/raw_data).

        Returns raw asyncpg Records to avoid materializing full
        NormalizedDocument objects. Content is truncated to 300 chars at DB level.
        """
        where_clause, params, idx = self._build_document_filters(
            platform=platform,
            content_type=content_type,
            ticker=ticker,
            q=q,
            since=since,
            until=until,
            max_spam=max_spam,
            min_authority=min_authority,
            active_sources_only=active_sources_only,
        )

        sql = f"""
            SELECT id, platform, content_type, title, LEFT(content, 300) AS content_preview,
                   url, author_name, author_verified, author_followers, tickers,
                   spam_score, authority_score, sentiment, engagement, theme_ids,
                   timestamp, fetched_at
            FROM documents
            WHERE {where_clause}
            ORDER BY {sort} {order}
            LIMIT ${idx} OFFSET ${idx + 1}
        """
        params.extend([limit, offset])
        return await self._db.fetch(sql, *params)

    async def list_documents_count(
        self,
        *,
        platform: str | None = None,
        content_type: str | None = None,
        ticker: str | None = None,
        q: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        max_spam: float | None = None,
        min_authority: float | None = None,
        active_sources_only: bool = False,
    ) -> int:
        """Count documents matching the same filters as list_documents."""
        where_clause, params, _idx = self._build_document_filters(
            platform=platform,
            content_type=content_type,
            ticker=ticker,
            q=q,
            since=since,
            until=until,
            max_spam=max_spam,
            min_authority=min_authority,
            active_sources_only=active_sources_only,
        )
        sql = f"SELECT COUNT(*) FROM documents WHERE {where_clause}"
        return await self._db.fetchval(sql, *params)

    async def get_document_stats(self) -> dict[str, Any]:
        """
        Get aggregate document statistics for the explorer dashboard.

        Returns dict with total_count, platform_counts, embedding/sentiment
        coverage, and date range. The counts come from the aggregate cache; the
        date range is read live (index endpoints), so "latest ingestion" never lags.
        """
        counts = await self._document_counts()
        bounds = await self._db.fetchrow(
            """
            SELECT MIN(timestamp) AS earliest, MAX(timestamp) AS latest,
                   MAX(fetched_at) AS latest_fetched
            FROM documents
            """
        )
        return {
            **counts,
            "earliest_document": bounds["earliest"].isoformat() if bounds["earliest"] else None,
            "latest_document": bounds["latest"].isoformat() if bounds["latest"] else None,
            "latest_fetched_at": (
                bounds["latest_fetched"].isoformat() if bounds["latest_fetched"] else None
            ),
        }

    @cached_aggregate
    async def _document_counts(self) -> dict[str, Any]:
        """Total, per-platform and coverage counts: a full scan of ``documents``."""
        summary_sql = """
            SELECT
                COUNT(*) AS total,
                COUNT(embedding)::float / GREATEST(COUNT(*), 1) AS finbert_pct,
                COUNT(embedding_minilm)::float / GREATEST(COUNT(*), 1) AS minilm_pct,
                COUNT(sentiment)::float / GREATEST(COUNT(*), 1) AS sentiment_pct
            FROM documents
        """
        platform_sql = """
            SELECT platform, COUNT(*) AS count
            FROM documents
            GROUP BY platform
            ORDER BY count DESC
        """
        summary_row = await self._db.fetchrow(summary_sql)
        platform_rows = await self._db.fetch(platform_sql)

        return {
            "total_count": summary_row["total"],
            "platform_counts": [
                {"platform": r["platform"], "count": r["count"]} for r in platform_rows
            ],
            "embedding_coverage": {
                "finbert_pct": round(summary_row["finbert_pct"], 4),
                "minilm_pct": round(summary_row["minilm_pct"], 4),
            },
            "sentiment_coverage": round(summary_row["sentiment_pct"], 4),
        }

    # ── Entity Explorer Methods ─────────────────────────

    @cached_aggregate
    async def list_entities(
        self,
        entity_type: str | None = None,
        search: str | None = None,
        sort: str = "count",
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Paginated entity directory with optional type filter and search.

        Returns (entities, total) where each entity dict has:
        type, normalized, mention_count, first_seen, last_seen.
        """
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if entity_type:
            conditions.append(f"entity->>'type' = ${idx}")
            params.append(entity_type)
            idx += 1

        if search:
            conditions.append(f"entity->>'normalized' ILIKE ${idx}")
            params.append(f"%{search}%")
            idx += 1

        where_clause = " WHERE " + " AND ".join(conditions) if conditions else ""

        order_col = "mention_count DESC" if sort == "count" else "last_seen DESC"

        count_sql = f"""
            SELECT COUNT(*) FROM (
                SELECT entity->>'type' AS type, entity->>'normalized' AS normalized
                FROM documents, jsonb_array_elements(entities_mentioned) AS entity
                {where_clause}
                GROUP BY entity->>'type', entity->>'normalized'
            ) sub
        """
        total = await self._db.fetchval(count_sql, *params)

        data_sql = f"""
            SELECT
                entity->>'type' AS type,
                entity->>'normalized' AS normalized,
                COUNT(*) AS mention_count,
                MIN(d.timestamp) AS first_seen,
                MAX(d.timestamp) AS last_seen
            FROM documents d, jsonb_array_elements(d.entities_mentioned) AS entity
            {where_clause}
            GROUP BY entity->>'type', entity->>'normalized'
            ORDER BY {order_col}
            LIMIT ${idx} OFFSET ${idx + 1}
        """
        params.extend([limit, offset])
        rows = await self._db.fetch(data_sql, *params)

        entities = [
            {
                "type": r["type"],
                "normalized": r["normalized"],
                "mention_count": r["mention_count"],
                "first_seen": r["first_seen"],
                "last_seen": r["last_seen"],
            }
            for r in rows
        ]
        return entities, total or 0

    @cached_aggregate
    async def count_documents_with_entities(self) -> int:
        """Number of documents that mention at least one entity."""
        return await self._db.fetchval(
            "SELECT COUNT(*) FROM documents WHERE jsonb_array_length(entities_mentioned) > 0"
        )

    @cached_aggregate
    async def get_entity_detail(
        self,
        entity_type: str,
        normalized: str,
    ) -> dict[str, Any] | None:
        """
        Single entity stats: count, first/last seen, platform breakdown.
        """
        entity_filter = json.dumps([{"type": entity_type, "normalized": normalized}])

        sql = """
            SELECT
                COUNT(*) AS mention_count,
                MIN(timestamp) AS first_seen,
                MAX(timestamp) AS last_seen
            FROM documents
            WHERE entities_mentioned @> $1::jsonb
        """
        row = await self._db.fetchrow(sql, entity_filter)
        if not row or row["mention_count"] == 0:
            return None

        platform_sql = """
            SELECT platform, COUNT(*) AS count
            FROM documents
            WHERE entities_mentioned @> $1::jsonb
            GROUP BY platform
            ORDER BY count DESC
        """
        platform_rows = await self._db.fetch(platform_sql, entity_filter)

        return {
            "type": entity_type,
            "normalized": normalized,
            "mention_count": row["mention_count"],
            "first_seen": row["first_seen"],
            "last_seen": row["last_seen"],
            "platforms": {r["platform"]: r["count"] for r in platform_rows},
        }

    async def get_entity_sentiment(
        self,
        entity_type: str,
        normalized: str,
    ) -> dict[str, Any] | None:
        """
        Aggregate sentiment from documents mentioning an entity.

        Each document counts once, by the sentiment worker's score for this
        entity (``entity_sentiments``) when it made one, else by the document's
        own ``label``/``scores``. The score is ``positive - negative``, as in
        theme metrics' ``sentiment_score``.
        """
        entity_filter = json.dumps([{"type": entity_type, "normalized": normalized}])
        entity_vars = json.dumps({"name": normalized, "type": entity_type})

        sql = """
            -- MATERIALIZED: detoast and pick once per row, not once per reference below.
            WITH per_doc AS MATERIALIZED (
                SELECT
                    timestamp,
                    COALESCE(
                        jsonb_path_query_first(
                            sentiment,
                            '$.entity_sentiments[*] ? (@.entity == $name && @.type == $type)',
                            $2::jsonb
                        ),
                        sentiment - 'entity_sentiments'
                    ) AS s
                FROM documents
                WHERE entities_mentioned @> $1::jsonb
                  AND sentiment IS NOT NULL
            ),
            scored AS (
                SELECT
                    timestamp,
                    s->>'label' AS label,
                    (s->'scores'->>'positive')::float
                        - (s->'scores'->>'negative')::float AS score
                FROM per_doc
            )
            SELECT
                AVG(score) AS avg_score,
                COUNT(*) FILTER (WHERE label = 'positive') AS pos_count,
                COUNT(*) FILTER (WHERE label = 'negative') AS neg_count,
                COUNT(*) FILTER (WHERE label = 'neutral') AS neu_count,
                AVG(score) FILTER (
                    WHERE timestamp >= NOW() - INTERVAL '7 days'
                ) AS recent_avg,
                AVG(score) FILTER (
                    WHERE timestamp < NOW() - INTERVAL '7 days'
                      AND timestamp >= NOW() - INTERVAL '30 days'
                ) AS baseline_avg
            FROM scored
        """
        row = await self._db.fetchrow(sql, entity_filter, entity_vars)
        if not row or (row["pos_count"] + row["neg_count"] + row["neu_count"]) == 0:
            return None

        # Determine trend
        trend = "stable"
        if row["recent_avg"] is not None and row["baseline_avg"] is not None:
            delta = row["recent_avg"] - row["baseline_avg"]
            if delta > 0.05:
                trend = "improving"
            elif delta < -0.05:
                trend = "declining"

        return {
            "avg_score": row["avg_score"],
            "pos_count": row["pos_count"],
            "neg_count": row["neg_count"],
            "neu_count": row["neu_count"],
            "trend": trend,
        }

    async def get_trending_entities(
        self,
        hours_recent: int = 24,
        hours_baseline: int = 168,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """
        Entities with mention spikes: compare recent window to baseline.
        """
        sql = """
            WITH recent AS (
                SELECT
                    entity->>'type' AS type,
                    entity->>'normalized' AS normalized,
                    COUNT(*) AS recent_count
                FROM documents d, jsonb_array_elements(d.entities_mentioned) AS entity
                WHERE d.fetched_at >= NOW() - make_interval(hours => $1)
                GROUP BY entity->>'type', entity->>'normalized'
            ),
            baseline AS (
                SELECT
                    entity->>'type' AS type,
                    entity->>'normalized' AS normalized,
                    COUNT(*) AS baseline_count
                FROM documents d, jsonb_array_elements(d.entities_mentioned) AS entity
                WHERE d.fetched_at >= NOW() - make_interval(hours => $2)
                  AND d.fetched_at < NOW() - make_interval(hours => $1)
                GROUP BY entity->>'type', entity->>'normalized'
            )
            SELECT
                r.type,
                r.normalized,
                r.recent_count,
                COALESCE(b.baseline_count, 0) AS baseline_count,
                CASE WHEN COALESCE(b.baseline_count, 0) = 0
                     THEN r.recent_count::float
                     ELSE r.recent_count::float * $2::float / (
                         GREATEST(b.baseline_count, 1) * $1::float
                     )
                END AS spike_ratio
            FROM recent r
            LEFT JOIN baseline b ON r.type = b.type AND r.normalized = b.normalized
            WHERE r.recent_count >= 2
            ORDER BY spike_ratio DESC
            LIMIT $3
        """
        rows = await self._db.fetch(sql, hours_recent, hours_baseline, limit)

        return [
            {
                "type": r["type"],
                "normalized": r["normalized"],
                "recent_count": r["recent_count"],
                "baseline_count": r["baseline_count"],
                "spike_ratio": round(float(r["spike_ratio"]), 2),
            }
            for r in rows
        ]

    async def get_cooccurring_entities(
        self,
        entity_type: str,
        normalized: str,
        limit: int = 20,
        min_count: int = 2,
    ) -> list[dict[str, Any]]:
        """
        Entities frequently appearing in same documents as the target entity.
        """
        entity_filter = json.dumps([{"type": entity_type, "normalized": normalized}])

        sql = """
            WITH target_docs AS (
                SELECT id FROM documents
                WHERE entities_mentioned @> $1::jsonb
            ),
            target_count AS (
                SELECT COUNT(*) AS cnt FROM target_docs
            ),
            cooccur AS (
                SELECT
                    entity->>'type' AS type,
                    entity->>'normalized' AS normalized,
                    COUNT(DISTINCT d.id) AS cooccurrence_count
                FROM target_docs td
                JOIN documents d ON d.id = td.id,
                     jsonb_array_elements(d.entities_mentioned) AS entity
                WHERE NOT (entity->>'type' = $2 AND entity->>'normalized' = $3)
                GROUP BY entity->>'type', entity->>'normalized'
                HAVING COUNT(DISTINCT d.id) >= $4
            )
            SELECT
                c.type,
                c.normalized,
                c.cooccurrence_count,
                ROUND(c.cooccurrence_count::numeric / GREATEST(tc.cnt, 1), 4) AS jaccard
            FROM cooccur c, target_count tc
            ORDER BY c.cooccurrence_count DESC
            LIMIT $5
        """
        rows = await self._db.fetch(sql, entity_filter, entity_type, normalized, min_count, limit)

        return [
            {
                "type": r["type"],
                "normalized": r["normalized"],
                "cooccurrence_count": r["cooccurrence_count"],
                "jaccard": float(r["jaccard"]),
            }
            for r in rows
        ]

    async def merge_entity(
        self,
        from_type: str,
        from_normalized: str,
        to_type: str,
        to_normalized: str,
    ) -> int:
        """
        Rewrite entity references in all matching documents.

        Replaces all occurrences of (from_type, from_normalized) with
        (to_type, to_normalized) in entities_mentioned JSONB arrays.

        Returns the number of affected documents.
        """
        entity_filter = json.dumps([{"type": from_type, "normalized": from_normalized}])

        sql = """
            WITH target_docs AS (
                SELECT id FROM documents
                WHERE entities_mentioned @> $1::jsonb
            ),
            updated AS (
                UPDATE documents d
                SET entities_mentioned = (
                    SELECT jsonb_agg(
                        CASE
                            WHEN elem->>'type' = $2 AND elem->>'normalized' = $3
                            THEN jsonb_set(
                                jsonb_set(elem, '{type}', to_jsonb($4::text)),
                                '{normalized}', to_jsonb($5::text)
                            )
                            ELSE elem
                        END
                    )
                    FROM jsonb_array_elements(d.entities_mentioned) AS elem
                ),
                updated_at = NOW()
                WHERE d.id IN (SELECT id FROM target_docs)
                RETURNING d.id
            )
            SELECT COUNT(*) AS affected FROM updated
        """
        result = await self._db.fetchval(
            sql, entity_filter, from_type, from_normalized, to_type, to_normalized
        )
        self._aggregate_caches.clear()
        return result or 0

    async def get_documents_by_theme(
        self,
        theme_id: str,
        limit: int = 50,
        offset: int = 0,
        platform: str | None = None,
        min_authority: float | None = None,
    ) -> list[NormalizedDocument]:
        """
        Get documents assigned to a theme.

        Uses dynamic SQL builder with optional platform and authority filters.

        Args:
            theme_id: Theme identifier
            limit: Maximum documents to return
            offset: Offset for pagination
            platform: Optional platform filter
            min_authority: Optional minimum authority score filter

        Returns:
            List of documents ordered by timestamp descending
        """
        conditions = ["theme_ids @> ARRAY[$1]::text[]"]
        params: list[Any] = [theme_id]
        param_idx = 2

        if platform:
            conditions.append(f"platform = ${param_idx}")
            params.append(platform)
            param_idx += 1

        if min_authority is not None:
            conditions.append(f"authority_score >= ${param_idx}")
            params.append(min_authority)
            param_idx += 1

        where_clause = " AND ".join(conditions)
        sql = f"""
            SELECT * FROM documents
            WHERE {where_clause}
            ORDER BY timestamp DESC
            LIMIT ${param_idx} OFFSET ${param_idx + 1}
        """
        params.extend([limit, offset])

        rows = await self._db.fetch(sql, *params)
        return [self._row_to_document(row) for row in rows]

    async def list_documents_by_theme(
        self,
        theme_id: str,
        limit: int = 50,
        offset: int = 0,
        platform: str | None = None,
        min_authority: float | None = None,
    ) -> list[dict[str, Any]]:
        """List lightweight document projections assigned to a theme.

        Omits embedding, embedding_minilm, raw_data, and full content
        (truncating content to 300 chars in SQL). ``@>`` (not ``= ANY``) lets a
        GIN index on ``theme_ids`` drive the scan.
        """
        conditions = ["theme_ids @> ARRAY[$1]::text[]"]
        params: list[Any] = [theme_id]
        param_idx = 2

        if platform:
            conditions.append(f"platform = ${param_idx}")
            params.append(platform)
            param_idx += 1

        if min_authority is not None:
            conditions.append(f"authority_score >= ${param_idx}")
            params.append(min_authority)
            param_idx += 1

        where_clause = " AND ".join(conditions)
        sql = f"""
            SELECT id, platform, title, LEFT(content, 300) AS content_preview,
                   url, author_name, tickers, authority_score, sentiment, timestamp
            FROM documents
            WHERE {where_clause}
            ORDER BY timestamp DESC
            LIMIT ${param_idx} OFFSET ${param_idx + 1}
        """
        params.extend([limit, offset])

        rows = await self._db.fetch(sql, *params)
        return [self._row_to_slim_document(row) for row in rows]

    async def list_documents_by_entity(
        self,
        entity_type: str,
        entity_normalized: str,
        limit: int = 50,
        offset: int = 0,
        platform: str | None = None,
        since: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """List lightweight document projections mentioning an entity.

        Pushes platform filter, LIMIT, and OFFSET into SQL and omits
        embedding, embedding_minilm, raw_data, and full content.
        """
        entity_filter = json.dumps([{"type": entity_type, "normalized": entity_normalized}])
        conditions = ["entities_mentioned @> $1::jsonb"]
        params: list[Any] = [entity_filter]
        param_idx = 2

        if platform:
            conditions.append(f"platform = ${param_idx}")
            params.append(platform)
            param_idx += 1

        if since is not None:
            conditions.append(f"timestamp >= ${param_idx}")
            params.append(since)
            param_idx += 1

        where_clause = " AND ".join(conditions)
        sql = f"""
            SELECT id, platform, title, LEFT(content, 300) AS content_preview,
                   url, author_name, tickers, authority_score, sentiment, timestamp
            FROM documents
            WHERE {where_clause}
            ORDER BY timestamp DESC
            LIMIT ${param_idx} OFFSET ${param_idx + 1}
        """
        params.extend([limit, offset])

        rows = await self._db.fetch(sql, *params)
        return [self._row_to_slim_document(row) for row in rows]

    @staticmethod
    def _row_to_slim_document(row: asyncpg.Record) -> dict[str, Any]:
        """Convert a slim document projection row to a dict."""
        sentiment = row.get("sentiment")
        if isinstance(sentiment, str):
            sentiment = json.loads(sentiment)
        tickers: list[str] = []
        seen_tickers: set[str] = set()
        for raw_ticker in row.get("tickers") or ():
            ticker = raw_ticker.upper().strip().lstrip("$")
            if ticker and ticker not in seen_tickers:
                seen_tickers.add(ticker)
                tickers.append(ticker)
        return {
            "id": row["id"],
            "platform": row["platform"],
            "title": row["title"],
            "content_preview": row["content_preview"] or None,
            "url": row["url"],
            "author_name": row["author_name"],
            "tickers": tickers,
            "authority_score": row["authority_score"],
            "sentiment": sentiment,
            "timestamp": row["timestamp"],
        }
