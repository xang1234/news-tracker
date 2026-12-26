"""Repository for the claim retrieval substrate.

Owns the embedding column on ``news_intel.evidence_claims`` (store + pending
lookup) and the pgvector cosine-similarity search. Mirrors the documents
embedding pattern: vectors are passed as pgvector string literals and ranked
with the ``<=>`` distance operator over an HNSW index (migration 045).
"""

from __future__ import annotations

import logging
from typing import Any

from src.claims.repository import claim_from_row
from src.claims.schemas import EvidenceClaim
from src.retrieval.schemas import ClaimRetrievalFilter
from src.storage.database import Database
from src.storage.pgvector import to_pgvector_literal
from src.storage.repository import batch_write_chunks

logger = logging.getLogger(__name__)

# The exact re-rank computes one distance per filtered claim, so it runs only
# when the filters leave at most this many claims; a larger set keeps the first
# query's rows, exactly as on main.
_EXACT_RERANK_MAX_ROWS = 2_000


class ClaimRetrievalRepository:
    """Embedding persistence + semantic search over evidence claims."""

    def __init__(self, database: Database) -> None:
        self._db = database

    async def store_embedding(self, claim_id: str, embedding: list[float]) -> bool:
        """Persist a claim's retrieval embedding. Returns False if not found."""
        result = await self._db.fetchval(
            """
            UPDATE news_intel.evidence_claims
            SET embedding = $2, embedded_at = NOW()
            WHERE claim_id = $1
            RETURNING claim_id
            """,
            claim_id,
            to_pgvector_literal(embedding),
        )
        return result is not None

    async def store_embeddings_batch(
        self,
        pairs: list[tuple[str, list[float]]],
    ) -> int:
        """Persist retrieval embeddings for multiple claims in a single UNNEST query.

        Returns the number of claim rows updated.
        """
        if not pairs:
            return 0
        updated = 0
        for chunk in batch_write_chunks(pairs):
            rows = await self._db.fetch(
                """
                UPDATE news_intel.evidence_claims AS c
                SET embedding = v.emb::vector(384), embedded_at = NOW()
                FROM unnest($1::text[], $2::text[]) AS v(claim_id, emb)
                WHERE c.claim_id = v.claim_id
                RETURNING c.claim_id
                """,
                [claim_id for claim_id, _ in chunk],
                [to_pgvector_literal(embedding) for _, embedding in chunk],
            )
            updated += len(rows)
        return updated

    async def list_unembedded(self, limit: int) -> list[EvidenceClaim]:
        """List active claims that still lack a retrieval embedding."""
        rows = await self._db.fetch(
            """
            SELECT * FROM news_intel.evidence_claims
            WHERE embedding IS NULL AND status = 'active'
            ORDER BY created_at ASC
            LIMIT $1
            """,
            limit,
        )
        return [claim_from_row(row) for row in rows]

    async def search(
        self,
        query_embedding: list[float],
        *,
        limit: int,
        threshold: float,
        filters: ClaimRetrievalFilter | None,
    ) -> list[tuple[EvidenceClaim, float]]:
        """Return ``(claim, similarity)`` pairs ranked by cosine similarity.

        Structured constraints in ``filters`` are applied as SQL predicates
        alongside the similarity threshold; ``theme_id`` is resolved through
        the source document's ``theme_ids`` via a correlated ``EXISTS``. The
        service wraps these pairs into :class:`RetrievedClaim`.
        """
        conditions = ["embedding IS NOT NULL"]
        params: list[Any] = [to_pgvector_literal(query_embedding)]

        if filters is not None:
            if filters.lanes:
                params.append(filters.lanes)
                conditions.append(f"lane = ANY(${len(params)})")
            if filters.status is not None:
                params.append(filters.status)
                conditions.append(f"status = ${len(params)}")
            if filters.min_confidence is not None:
                params.append(filters.min_confidence)
                conditions.append(f"confidence >= ${len(params)}")
            if filters.subject_concept_id is not None:
                params.append(filters.subject_concept_id)
                conditions.append(f"subject_concept_id = ${len(params)}")
            if filters.exclude_claim_ids:
                params.append(filters.exclude_claim_ids)
                conditions.append(f"claim_id != ALL(${len(params)})")
            if filters.theme_id is not None:
                params.append(filters.theme_id)
                conditions.append(
                    "source_type = 'document' AND EXISTS ("
                    "SELECT 1 FROM documents d "
                    "WHERE d.id = source_id "
                    f"AND d.theme_ids && ARRAY[${len(params)}]::text[])"
                )

        params.append(threshold)
        threshold_idx = len(params)
        params.append(limit)
        limit_idx = len(params)

        where_clause = " AND ".join(conditions)
        sql = f"""
            SELECT *, 1 - (embedding <=> $1) AS similarity
            FROM news_intel.evidence_claims
            WHERE {where_clause}
              AND 1 - (embedding <=> $1) >= ${threshold_idx}
            ORDER BY embedding <=> $1
            LIMIT ${limit_idx}
        """
        rows = await self._db.fetch(sql, *params)

        if len(rows) < limit and filters is not None and filters.theme_id is not None:
            # HNSW yields only its ef_search nearest candidates before filters
            # apply, so a theme filter can come back short or empty. Rank a
            # small filtered set exactly instead; over the cap it returns no
            # rows and main's stand. MATERIALIZED keeps the planner from
            # routing the ORDER BY back through the HNSW index.
            exact = await self._db.fetch(
                f"""
                WITH candidates AS MATERIALIZED (
                    SELECT claim_id FROM news_intel.evidence_claims
                    WHERE {where_clause}
                    LIMIT {_EXACT_RERANK_MAX_ROWS + 1}
                ), ranked AS MATERIALIZED (
                    SELECT *, embedding <=> $1 AS distance
                    FROM news_intel.evidence_claims
                    WHERE claim_id IN (SELECT claim_id FROM candidates)
                      AND (SELECT count(*) FROM candidates) <= {_EXACT_RERANK_MAX_ROWS}
                )
                SELECT *, 1 - distance AS similarity
                FROM ranked
                WHERE 1 - distance >= ${threshold_idx}
                ORDER BY distance
                LIMIT ${limit_idx}
                """,
                *params,
            )
            rows = exact or rows
        return [(claim_from_row(row), float(row["similarity"])) for row in rows]
