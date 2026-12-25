"""Persistence layer for causal graph nodes and edges.

Provides asyncpg-based CRUD and traversal operations on the causal_nodes
and causal_edges tables. Graph traversals use recursive CTEs with depth
limiting and cycle detection.
"""

import json
import logging
from typing import Any

from src.storage.database import Database

from .schemas import CausalEdge, CausalEdgeSupport, CausalNode

logger = logging.getLogger(__name__)


def _parse_json(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        return json.loads(value)
    if isinstance(value, dict):
        return value
    return dict(value)


def _row_to_node(row: Any) -> CausalNode:
    """Convert an asyncpg Record to a CausalNode."""
    return CausalNode(
        node_id=row["node_id"],
        node_type=row["node_type"],
        name=row["name"],
        metadata=_parse_json(row["metadata"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_edge(row: Any) -> CausalEdge:
    """Convert an asyncpg Record to a CausalEdge."""
    return CausalEdge(
        source=row["source"],
        target=row["target"],
        relation=row["relation"],
        confidence=row["confidence"],
        source_doc_ids=list(row["source_doc_ids"]),
        created_at=row["created_at"],
        metadata=_parse_json(row["metadata"]),
    )


def _row_to_edge_support(row: Any) -> CausalEdgeSupport:
    """Convert an asyncpg Record to a CausalEdgeSupport."""
    return CausalEdgeSupport(
        source=row["source"],
        target=row["target"],
        relation=row["relation"],
        support_key=row["support_key"],
        origin_kind=row["origin_kind"],
        confidence=row["confidence"],
        source_doc_ids=list(row["source_doc_ids"] or []),
        active=bool(row["active"]),
        metadata=_parse_json(row["metadata"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class GraphRepository:
    """CRUD and traversal operations for the causal graph."""

    def __init__(self, database: Database) -> None:
        self._db = database

    @staticmethod
    def _legacy_support_key(source: str, target: str, relation: str) -> str:
        return f"legacy::{source}::{target}::{relation}"

    # ------------------------------------------------------------------
    # Node operations
    # ------------------------------------------------------------------

    async def upsert_node(self, node: CausalNode) -> CausalNode:
        """Insert or update a node. Returns the persisted node."""
        row = await self._db.fetchrow(
            """
            INSERT INTO causal_nodes (node_id, node_type, name, metadata)
            VALUES ($1, $2, $3, $4)
            ON CONFLICT (node_id) DO UPDATE
                SET node_type = EXCLUDED.node_type,
                    name = EXCLUDED.name,
                    metadata = EXCLUDED.metadata
            RETURNING *
            """,
            node.node_id,
            node.node_type,
            node.name,
            json.dumps(node.metadata),
        )
        return _row_to_node(row)

    async def ensure_nodes_batch(
        self,
        node_ids: list[str],
        node_type: str = "ticker",
    ) -> None:
        """Ensure a batch of nodes exist without overwriting existing records."""
        if not node_ids:
            return
        unique_ids = sorted(set(node_ids))
        await self._db.execute(
            """
            INSERT INTO causal_nodes (node_id, node_type, name, metadata)
            SELECT n, $2, n, '{}'::jsonb
            FROM unnest($1::text[]) AS n
            ON CONFLICT (node_id) DO NOTHING
            """,
            unique_ids,
            node_type,
        )

    async def get_node(self, node_id: str) -> CausalNode | None:
        """Get a node by ID, or None if not found."""
        row = await self._db.fetchrow(
            "SELECT * FROM causal_nodes WHERE node_id = $1",
            node_id,
        )
        return _row_to_node(row) if row else None

    async def delete_node(self, node_id: str) -> bool:
        """Delete a node (cascades to edges). Returns True if deleted."""
        result = await self._db.execute(
            "DELETE FROM causal_nodes WHERE node_id = $1",
            node_id,
        )
        return result == "DELETE 1"

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------

    async def add_edge(
        self,
        source: str,
        target: str,
        relation: str,
        confidence: float = 1.0,
        source_doc_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add or update a legacy/manual edge support and refresh the projection."""
        support_key = self._legacy_support_key(source, target, relation)
        await self.upsert_edge_support(
            source,
            target,
            relation,
            support_key=support_key,
            origin_kind="legacy",
            confidence=confidence,
            source_doc_ids=source_doc_ids,
            metadata=metadata,
        )
        await self.refresh_edge(source, target, relation)

    async def remove_edge(self, source: str, target: str, relation: str) -> bool:
        """Remove the legacy/manual support for an edge and refresh the projection."""
        support_key = self._legacy_support_key(source, target, relation)
        removed = await self.deactivate_edge_support(
            source,
            target,
            relation,
            support_key=support_key,
        )
        await self.refresh_edge(source, target, relation)
        return removed

    async def upsert_edge_support(
        self,
        source: str,
        target: str,
        relation: str,
        *,
        support_key: str,
        origin_kind: str,
        confidence: float = 1.0,
        source_doc_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        active: bool = True,
    ) -> None:
        """Upsert one support row contributing to an aggregated edge."""
        await self._db.execute(
            """
            INSERT INTO causal_edge_supports (
                source, target, relation, support_key, origin_kind,
                confidence, source_doc_ids, active, metadata
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            ON CONFLICT (source, target, relation, support_key) DO UPDATE
                SET origin_kind = EXCLUDED.origin_kind,
                    confidence = EXCLUDED.confidence,
                    source_doc_ids = EXCLUDED.source_doc_ids,
                    active = EXCLUDED.active,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW()
            """,
            source,
            target,
            relation,
            support_key,
            origin_kind,
            confidence,
            source_doc_ids or [],
            active,
            json.dumps(metadata or {}),
        )

    async def deactivate_edge_support(
        self,
        source: str,
        target: str,
        relation: str,
        *,
        support_key: str,
    ) -> bool:
        """Deactivate one support row and return whether it existed."""
        result = await self._db.execute(
            """
            UPDATE causal_edge_supports
            SET active = FALSE,
                updated_at = NOW()
            WHERE source = $1
              AND target = $2
              AND relation = $3
              AND support_key = $4
              AND active = TRUE
            """,
            source,
            target,
            relation,
            support_key,
        )
        return result == "UPDATE 1"

    async def list_edge_supports(
        self,
        source: str,
        target: str,
        relation: str,
        *,
        active_only: bool = False,
    ) -> list[CausalEdgeSupport]:
        """List support rows for an edge triple."""
        query = """
        SELECT *
        FROM causal_edge_supports
        WHERE source = $1 AND target = $2 AND relation = $3
        """
        if active_only:
            query += " AND active = TRUE"
        query += " ORDER BY support_key"
        rows = await self._db.fetch(query, source, target, relation)
        return [_row_to_edge_support(row) for row in rows]

    async def refresh_edge(self, source: str, target: str, relation: str) -> bool:
        """Recompute the aggregated edge from active supports."""
        supports = await self.list_edge_supports(source, target, relation, active_only=True)
        if not supports:
            result = await self._db.execute(
                """
                DELETE FROM causal_edges
                WHERE source = $1 AND target = $2 AND relation = $3
                """,
                source,
                target,
                relation,
            )
            return result == "DELETE 1"

        aggregated_source_ids = sorted(
            {
                source_doc_id
                for support in supports
                for source_doc_id in support.source_doc_ids
                if source_doc_id
            }
        )
        metadata = {
            "support_count": len(supports),
            "support_keys": [support.support_key for support in supports],
            "origin_kinds": sorted({support.origin_kind for support in supports}),
            "supports": [
                {
                    "support_key": support.support_key,
                    "origin_kind": support.origin_kind,
                    "active": support.active,
                    "confidence": support.confidence,
                    "source_doc_ids": support.source_doc_ids,
                    "metadata": support.metadata,
                }
                for support in supports
            ],
        }

        await self._db.execute(
            """
            INSERT INTO causal_edges (
                source, target, relation, confidence, source_doc_ids, metadata
            ) VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (source, target, relation) DO UPDATE
                SET confidence = EXCLUDED.confidence,
                    source_doc_ids = EXCLUDED.source_doc_ids,
                    metadata = EXCLUDED.metadata
            """,
            source,
            target,
            relation,
            max(support.confidence for support in supports),
            aggregated_source_ids,
            json.dumps(metadata),
        )
        return True

    async def list_legacy_edge_triples_batch(
        self,
        triples: list[tuple[str, str, str]],
    ) -> set[tuple[str, str, str]]:
        """Return the subset of (source, target, relation) triples with active legacy support."""
        if not triples:
            return set()
        unique_triples = sorted(set(triples))
        sources = [t[0] for t in unique_triples]
        targets = [t[1] for t in unique_triples]
        relations = [t[2] for t in unique_triples]
        rows = await self._db.fetch(
            """
            SELECT DISTINCT ces.source, ces.target, ces.relation
            FROM causal_edge_supports ces
            JOIN unnest($1::text[], $2::text[], $3::text[]) AS v(source, target, relation)
              ON ces.source = v.source
             AND ces.target = v.target
             AND ces.relation = v.relation
            WHERE ces.active = TRUE
              AND ces.origin_kind = 'legacy'
            """,
            sources,
            targets,
            relations,
        )
        return {(row["source"], row["target"], row["relation"]) for row in rows}

    async def upsert_edge_supports_batch(
        self,
        supports: list[dict[str, Any]],
    ) -> None:
        """Bulk upsert edge support rows in a single unnest statement.

        Deduplicates by (source, target, relation, support_key) keeping the
        last occurrence so PostgreSQL ON CONFLICT DO UPDATE never hits a
        cardinality violation within the same batch.
        """
        if not supports:
            return

        deduped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for item in supports:
            key = (
                item["source"],
                item["target"],
                item["relation"],
                item["support_key"],
            )
            deduped[key] = item

        ordered = list(deduped.values())
        sources = [s["source"] for s in ordered]
        targets = [s["target"] for s in ordered]
        relations = [s["relation"] for s in ordered]
        support_keys = [s["support_key"] for s in ordered]
        origin_kinds = [s["origin_kind"] for s in ordered]
        confidences = [float(s["confidence"]) for s in ordered]
        doc_ids_json = [json.dumps(list(s.get("source_doc_ids") or [])) for s in ordered]
        actives = [bool(s.get("active", True)) for s in ordered]
        metadatas = [json.dumps(s.get("metadata") or {}) for s in ordered]

        await self._db.execute(
            """
            INSERT INTO causal_edge_supports (
                source, target, relation, support_key, origin_kind,
                confidence, source_doc_ids, active, metadata
            )
            SELECT
                v.source,
                v.target,
                v.relation,
                v.support_key,
                v.origin_kind,
                v.confidence,
                ARRAY(SELECT jsonb_array_elements_text(v.doc_ids)),
                v.active,
                v.metadata
            FROM unnest(
                $1::text[],
                $2::text[],
                $3::text[],
                $4::text[],
                $5::text[],
                $6::real[],
                $7::jsonb[],
                $8::boolean[],
                $9::jsonb[]
            ) AS v(
                source, target, relation, support_key, origin_kind,
                confidence, doc_ids, active, metadata
            )
            ON CONFLICT (source, target, relation, support_key) DO UPDATE
                SET origin_kind = EXCLUDED.origin_kind,
                    confidence = EXCLUDED.confidence,
                    source_doc_ids = EXCLUDED.source_doc_ids,
                    active = EXCLUDED.active,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW()
            """,
            sources,
            targets,
            relations,
            support_keys,
            origin_kinds,
            confidences,
            doc_ids_json,
            actives,
            metadatas,
        )

    async def deactivate_edge_supports_batch(
        self,
        items: list[tuple[str, str, str, str]],
    ) -> int:
        """Bulk deactivate active support rows and return number updated."""
        if not items:
            return 0
        unique_items = sorted(set(items))
        sources = [i[0] for i in unique_items]
        targets = [i[1] for i in unique_items]
        relations = [i[2] for i in unique_items]
        support_keys = [i[3] for i in unique_items]

        count = await self._db.fetchval(
            """
            WITH targets(source, target, relation, support_key) AS (
                SELECT DISTINCT s, t, r, k
                FROM unnest($1::text[], $2::text[], $3::text[], $4::text[]) AS v(s, t, r, k)
            ),
            updated AS (
                UPDATE causal_edge_supports ces
                SET active = FALSE,
                    updated_at = NOW()
                FROM targets t
                WHERE ces.source = t.source
                  AND ces.target = t.target
                  AND ces.relation = t.relation
                  AND ces.support_key = t.support_key
                  AND ces.active = TRUE
                RETURNING 1
            )
            SELECT COUNT(*)::int FROM updated
            """,
            sources,
            targets,
            relations,
            support_keys,
        )
        return int(count or 0)

    async def refresh_edges_batch(
        self,
        triples: list[tuple[str, str, str]],
    ) -> None:
        """Set-based recomputation of causal_edges for all affected triples.

        Matches ``refresh_edge()`` semantics exactly: aggregates active
        supports into ``causal_edges`` (max confidence, sorted deduplicated
        source_doc_ids, and structured metadata JSONB) and deletes edges
        that have no remaining active supports.
        """
        if not triples:
            return
        unique_triples = sorted(set(triples))
        sources = [t[0] for t in unique_triples]
        targets = [t[1] for t in unique_triples]
        relations = [t[2] for t in unique_triples]

        await self._db.execute(
            """
            WITH affected(source, target, relation) AS (
                SELECT DISTINCT s, t, r
                FROM unnest($1::text[], $2::text[], $3::text[]) AS v(s, t, r)
            ),
            active_supports AS MATERIALIZED (
                SELECT
                    ces.source,
                    ces.target,
                    ces.relation,
                    ces.support_key,
                    ces.origin_kind,
                    ces.active,
                    ces.confidence,
                    ces.source_doc_ids,
                    ces.metadata
                FROM causal_edge_supports ces
                JOIN affected a
                  ON a.source = ces.source
                 AND a.target = ces.target
                 AND a.relation = ces.relation
                WHERE ces.active = TRUE
            ),
            agg_base AS (
                SELECT
                    source,
                    target,
                    relation,
                    MAX(confidence) AS confidence,
                    COUNT(*)::int AS support_count,
                    array_agg(support_key ORDER BY support_key) AS support_keys,
                    array_agg(DISTINCT origin_kind ORDER BY origin_kind) AS origin_kinds,
                    jsonb_agg(
                        jsonb_build_object(
                            'support_key', support_key,
                            'origin_kind', origin_kind,
                            'active', active,
                            'confidence', confidence,
                            'source_doc_ids', to_jsonb(source_doc_ids),
                            'metadata', metadata
                        )
                        ORDER BY support_key
                    ) AS supports_json
                FROM active_supports
                GROUP BY source, target, relation
            ),
            agg_docs AS (
                SELECT
                    s.source,
                    s.target,
                    s.relation,
                    array_agg(DISTINCT doc_id ORDER BY doc_id) AS source_doc_ids
                FROM active_supports s,
                     unnest(s.source_doc_ids) AS doc_id
                WHERE doc_id IS NOT NULL AND doc_id <> ''
                GROUP BY s.source, s.target, s.relation
            ),
            upserted AS (
                INSERT INTO causal_edges (
                    source, target, relation, confidence, source_doc_ids, metadata
                )
                SELECT
                    b.source,
                    b.target,
                    b.relation,
                    b.confidence,
                    COALESCE(d.source_doc_ids, '{}'::text[]),
                    jsonb_build_object(
                        'support_count', b.support_count,
                        'support_keys', to_jsonb(b.support_keys),
                        'origin_kinds', to_jsonb(b.origin_kinds),
                        'supports', b.supports_json
                    )
                FROM agg_base b
                LEFT JOIN agg_docs d
                  ON d.source = b.source
                 AND d.target = b.target
                 AND d.relation = b.relation
                ON CONFLICT (source, target, relation) DO UPDATE
                    SET confidence = EXCLUDED.confidence,
                        source_doc_ids = EXCLUDED.source_doc_ids,
                        metadata = EXCLUDED.metadata
                RETURNING source, target, relation
            )
            DELETE FROM causal_edges ce
            USING affected a
            WHERE ce.source = a.source
              AND ce.target = a.target
              AND ce.relation = a.relation
              AND NOT EXISTS (
                  SELECT 1
                  FROM agg_base b
                  WHERE b.source = a.source
                    AND b.target = a.target
                    AND b.relation = a.relation
              )
            """,
            sources,
            targets,
            relations,
        )

    async def get_edge(self, source: str, target: str, relation: str) -> CausalEdge | None:
        """Get a specific edge, or None if not found."""
        row = await self._db.fetchrow(
            """
            SELECT * FROM causal_edges
            WHERE source = $1 AND target = $2 AND relation = $3
            """,
            source,
            target,
            relation,
        )
        return _row_to_edge(row) if row else None

    # ------------------------------------------------------------------
    # Graph traversal
    # ------------------------------------------------------------------

    async def get_outgoing_edges_rows(
        self,
        sources: list[str],
    ) -> list[Any]:
        """Fetch outgoing edges for a frontier of source nodes in deterministic order.

        Uses the ``idx_causal_edges_source`` index via ``source = ANY($1::text[])``
        so callers can perform O(1) visited-set frontier BFS in Python without
        O(|visited|) SQL array scans or exponential path enumeration.
        """
        if not sources:
            return []
        return await self._db.fetch(
            """
            SELECT source, target, relation, confidence
            FROM causal_edges
            WHERE source = ANY($1::text[])
            ORDER BY source, target, relation
            """,
            sources,
        )

    async def get_all_edges_adjacency(
        self,
    ) -> dict[str, list[tuple[str, str, float]]]:
        """Load the full causal graph adjacency list in deterministic order.

        Useful for batch callers running multiple traversals or sentiment
        propagations against the same graph snapshot without repeated DB queries.

        Returns:
            Dict mapping source node_id to list of (target, relation, confidence).
        """
        rows = await self._db.fetch(
            """
            SELECT source, target, relation, confidence
            FROM causal_edges
            ORDER BY source, target, relation
            """
        )
        adjacency: dict[str, list[tuple[str, str, float]]] = {}
        for row in rows:
            adjacency.setdefault(row["source"], []).append(
                (row["target"], row["relation"], float(row["confidence"]))
            )
        return adjacency

    async def get_downstream_edges(
        self, node_id: str, max_depth: int = 2
    ) -> list[tuple[str, str, str, float, int]]:
        """Get all edges reachable by following outgoing edges with full edge info.

        Uses level-by-level frontier BFS inside a recursive CTE so each
        reachable node is expanded at most once (O(V + E) instead of
        exponential O(d^depth) path enumeration).

        Returns:
            List of (source, target, relation, confidence, depth) tuples,
            ordered deterministically by depth, source, target, relation.
        """
        if max_depth <= 0:
            return []

        rows = await self._db.fetch(
            """
            WITH RECURSIVE bfs(depth, frontier, visited) AS (
                SELECT
                    0 AS depth,
                    ARRAY[$1::text] AS frontier,
                    ARRAY[$1::text] AS visited

                UNION ALL

                SELECT
                    b.depth + 1,
                    nl.next_frontier,
                    b.visited || nl.next_frontier
                FROM bfs b
                CROSS JOIN LATERAL (
                    SELECT COALESCE(ARRAY_AGG(DISTINCT e.target), ARRAY[]::text[]) AS next_frontier
                    FROM causal_edges e
                    WHERE e.source = ANY(b.frontier)
                      AND NOT (e.target = ANY(b.visited))
                ) AS nl
                WHERE b.depth < $2 - 1
                  AND cardinality(b.frontier) > 0
                  AND cardinality(nl.next_frontier) > 0
            )
            SELECT
                e.source,
                e.target,
                e.relation,
                e.confidence,
                (b.depth + 1) AS depth
            FROM bfs b
            JOIN causal_edges e
              ON e.source = ANY(b.frontier)
            WHERE b.depth < $2
              AND cardinality(b.frontier) > 0
              AND NOT (e.target = ANY(b.visited))
            ORDER BY depth, e.source, e.target, e.relation
            """,
            node_id,
            max_depth,
        )
        return [
            (row["source"], row["target"], row["relation"], row["confidence"], row["depth"])
            for row in rows
        ]

    async def get_downstream(self, node_id: str, max_depth: int = 2) -> list[tuple[str, int]]:
        """Get all nodes reachable by following outgoing edges.

        Uses level-by-level frontier BFS to avoid exponential path blowup.

        Returns:
            List of (node_id, depth) tuples, ordered by node_id then depth.
        """
        if max_depth <= 0:
            return []

        rows = await self._db.fetch(
            """
            WITH RECURSIVE bfs(depth, frontier, visited) AS (
                SELECT
                    0 AS depth,
                    ARRAY[$1::text] AS frontier,
                    ARRAY[$1::text] AS visited

                UNION ALL

                SELECT
                    b.depth + 1,
                    nl.next_frontier,
                    b.visited || nl.next_frontier
                FROM bfs b
                CROSS JOIN LATERAL (
                    SELECT COALESCE(ARRAY_AGG(DISTINCT e.target), ARRAY[]::text[]) AS next_frontier
                    FROM causal_edges e
                    WHERE e.source = ANY(b.frontier)
                      AND NOT (e.target = ANY(b.visited))
                ) AS nl
                WHERE b.depth < $2
                  AND cardinality(b.frontier) > 0
                  AND cardinality(nl.next_frontier) > 0
            )
            SELECT node_id, depth
            FROM bfs,
                 unnest(bfs.frontier) AS node_id
            WHERE bfs.depth > 0
            ORDER BY node_id, depth
            """,
            node_id,
            max_depth,
        )
        return [(row["node_id"], row["depth"]) for row in rows]

    async def get_upstream(self, node_id: str, max_depth: int = 2) -> list[tuple[str, int]]:
        """Get all nodes that can reach this node via outgoing edges.

        Follows edges in reverse direction (target→source) using
        level-by-level frontier BFS to avoid exponential path blowup.

        Returns:
            List of (node_id, depth) tuples, ordered by node_id then depth.
        """
        if max_depth <= 0:
            return []

        rows = await self._db.fetch(
            """
            WITH RECURSIVE bfs(depth, frontier, visited) AS (
                SELECT
                    0 AS depth,
                    ARRAY[$1::text] AS frontier,
                    ARRAY[$1::text] AS visited

                UNION ALL

                SELECT
                    b.depth + 1,
                    nl.next_frontier,
                    b.visited || nl.next_frontier
                FROM bfs b
                CROSS JOIN LATERAL (
                    SELECT COALESCE(ARRAY_AGG(DISTINCT e.source), ARRAY[]::text[]) AS next_frontier
                    FROM causal_edges e
                    WHERE e.target = ANY(b.frontier)
                      AND NOT (e.source = ANY(b.visited))
                ) AS nl
                WHERE b.depth < $2
                  AND cardinality(b.frontier) > 0
                  AND cardinality(nl.next_frontier) > 0
            )
            SELECT node_id, depth
            FROM bfs,
                 unnest(bfs.frontier) AS node_id
            WHERE bfs.depth > 0
            ORDER BY node_id, depth
            """,
            node_id,
            max_depth,
        )
        return [(row["node_id"], row["depth"]) for row in rows]

    async def get_neighbors(
        self,
        node_id: str,
        relations: list[str] | None = None,
    ) -> list[tuple[str, str]]:
        """Get immediate neighbors (both directions) with their relation type.

        Args:
            node_id: The node to query.
            relations: Optional filter to specific relation types.

        Returns:
            List of (neighbor_node_id, relation) tuples.
        """
        if relations:
            rows = await self._db.fetch(
                """
                SELECT target AS neighbor, relation FROM causal_edges
                WHERE source = $1 AND relation = ANY($2)
                UNION ALL
                SELECT source AS neighbor, relation FROM causal_edges
                WHERE target = $1 AND relation = ANY($2)
                """,
                node_id,
                relations,
            )
        else:
            rows = await self._db.fetch(
                """
                SELECT target AS neighbor, relation FROM causal_edges
                WHERE source = $1
                UNION ALL
                SELECT source AS neighbor, relation FROM causal_edges
                WHERE target = $1
                """,
                node_id,
            )
        return [(row["neighbor"], row["relation"]) for row in rows]

    async def find_path(self, source: str, target: str, max_depth: int = 5) -> list[str] | None:
        """Find shortest path between two nodes (BFS via recursive CTE).

        Returns:
            List of node IDs from source to target, or None if no path exists.
        """
        row = await self._db.fetchrow(
            """
            WITH RECURSIVE search AS (
                SELECT
                    e.target AS node_id,
                    ARRAY[e.source, e.target] AS path,
                    1 AS depth
                FROM causal_edges e
                WHERE e.source = $1

                UNION ALL

                SELECT
                    e.target,
                    s.path || e.target,
                    s.depth + 1
                FROM causal_edges e
                JOIN search s ON e.source = s.node_id
                WHERE s.depth < $3
                  AND NOT e.target = ANY(s.path)
            )
            SELECT path
            FROM search
            WHERE node_id = $2
            ORDER BY depth
            LIMIT 1
            """,
            source,
            target,
            max_depth,
        )
        return list(row["path"]) if row else None

    async def get_all_nodes(
        self,
        node_type: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[CausalNode]:
        """List all graph nodes with optional type filter.

        Args:
            node_type: Optional filter to a specific node type (ticker, theme, technology).
            limit: Maximum number of nodes to return.
            offset: Row offset for pagination.

        Returns:
            List of CausalNode objects.
        """
        if node_type:
            rows = await self._db.fetch(
                (
                    "SELECT * FROM causal_nodes WHERE node_type = $1 "
                    "ORDER BY name, node_id LIMIT $2 OFFSET $3"
                ),
                node_type,
                limit,
                offset,
            )
        else:
            rows = await self._db.fetch(
                "SELECT * FROM causal_nodes ORDER BY name, node_id LIMIT $1 OFFSET $2",
                limit,
                offset,
            )
        return [_row_to_node(r) for r in rows]

    async def get_subgraph(self, node_id: str, depth: int = 2) -> dict[str, Any]:
        """Extract a local subgraph around a node.

        Returns:
            Dict with "nodes" (list of CausalNode dicts) and
            "edges" (list of CausalEdge dicts).
        """
        # Collect reachable node IDs in both directions
        downstream = await self.get_downstream(node_id, max_depth=depth)
        upstream = await self.get_upstream(node_id, max_depth=depth)

        node_ids = {node_id}
        for nid, _ in downstream:
            node_ids.add(nid)
        for nid, _ in upstream:
            node_ids.add(nid)

        if not node_ids:
            return {"nodes": [], "edges": []}

        id_list = list(node_ids)

        # Fetch node records
        node_rows = await self._db.fetch(
            "SELECT * FROM causal_nodes WHERE node_id = ANY($1)",
            id_list,
        )
        nodes = [_row_to_node(r) for r in node_rows]

        # Fetch edges between the collected nodes
        edge_rows = await self._db.fetch(
            """
            SELECT * FROM causal_edges
            WHERE source = ANY($1) AND target = ANY($1)
            """,
            id_list,
        )
        edges = [_row_to_edge(r) for r in edge_rows]

        return {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "node_type": n.node_type,
                    "name": n.name,
                    "metadata": n.metadata,
                }
                for n in nodes
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "relation": e.relation,
                    "confidence": e.confidence,
                }
                for e in edges
            ],
        }
