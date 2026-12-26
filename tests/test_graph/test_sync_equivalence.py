"""The batched graph sync must leave exactly the rows main's per-edge sync leaves.

``GraphSyncService`` still carries main's per-edge loop as its fallback, so each
test runs the same assertions through both paths and compares:

- in memory (always): the batched path makes the same skip, write, deactivate
  and refresh decisions as the per-edge loop, legacy guards and competes_with
  included;
- on Postgres (integration, opt-in via ``GRAPH_SYNC_TEST_DATABASE_URL``): the
  batched SQL writes byte-identical node, support and edge rows, and several
  syncs running at once end where one sync ends. These tests only touch rows
  whose ids start with ``eqv_``.
"""

from __future__ import annotations

import asyncio
import os
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from src.assertions.schemas import ResolvedAssertion
from src.graph.schemas import CausalNode
from src.graph.storage import GraphRepository
from src.graph.sync import _PREDICATE_TO_RELATION, MIN_EVIDENCE_TO_SUPERSEDE, GraphSyncService

NODES = [f"eqv_n{i}" for i in range(10)]
PREDICATES = [
    "supplies_to",
    "depends_on",
    "competes_with",
    "competes_with",
    "drives",
    "blocks",
    "customer_of",  # maps onto depends_on, colliding with real depends_on edges
    "produces",
    "mentions",  # unmappable: skipped
]
# Mixed case, punctuation and non-ASCII: Python's sort and en_US collation disagree.
DOC_IDS = ["Doc-B", "doc_a", "doc-a", "DOC.c", "émile", "zeta", "a b", ""]


def _assertion(rng: random.Random, i: int, status: str) -> ResolvedAssertion:
    subject, obj = rng.sample(NODES, 2)
    return ResolvedAssertion(
        assertion_id=f"eqv_a{i}",
        subject_concept_id=subject,
        predicate=rng.choice(PREDICATES),
        object_concept_id=obj,
        confidence=rng.choice([0.85, 0.7, 0.33333334, 0.9, 1.0]),
        status=status,
        support_count=rng.choice([1, 2, MIN_EVIDENCE_TO_SUPERSEDE, 7]),
        contradiction_count=rng.randint(0, 2),
        source_diversity=rng.randint(1, 3),
        metadata={"source_doc_ids": rng.sample(DOC_IDS, rng.randint(0, 4))},
    )


def _scenario(seed: int) -> tuple[list[ResolvedAssertion], ...]:
    rng = random.Random(seed)
    active = [_assertion(rng, i, "active") for i in range(30)]
    disputed = [_assertion(rng, i, "disputed") for i in range(30, 36)]
    # Half the retractions target supports seeded below, half match nothing.
    retracted = [_assertion(rng, i, "retracted") for i in range(36, 46)]
    return active, disputed, retracted


async def _seed(repo: GraphRepository, graph_ensure, seed: int) -> None:
    """Legacy seed edges, a custom node, and supports for the first retractions."""
    rng = random.Random(seed + 1)
    await repo.upsert_node(
        CausalNode(node_id="eqv_n0", node_type="theme", name="Custom", metadata={"k": 1})
    )
    for _ in range(8):
        source, target = rng.sample(NODES, 2)
        relation = rng.choice(["supplies_to", "depends_on", "competes_with", "drives"])
        for node in (source, target):
            if await repo.get_node(node) is None:
                await graph_ensure(node)
        await repo.add_edge(source, target, relation, confidence=0.6, source_doc_ids=["seed"])
    _, _, retracted = _scenario(seed)
    for assertion in retracted[:5]:
        relation = _PREDICATE_TO_RELATION.get(assertion.predicate)
        if relation is None:
            continue
        pairs = [(assertion.subject_concept_id, assertion.object_concept_id)]
        if relation == "competes_with":
            pairs.append(pairs[0][::-1])
        for source, target in pairs:
            for node in (source, target):
                if await repo.get_node(node) is None:
                    await graph_ensure(node)
            await repo.upsert_edge_support(
                source,
                target,
                relation,
                support_key=assertion.assertion_id,
                origin_kind="assertion",
                confidence=0.5,
                source_doc_ids=["old"],
            )
            await repo.refresh_edge(source, target, relation)


def _service(database, repo: GraphRepository, seed: int) -> GraphSyncService:
    service = GraphSyncService(database)
    service._graph._repo = repo
    service._graph_repo = repo
    active, disputed, retracted = _scenario(seed)
    by_status = {"active": active, "disputed": disputed, "retracted": retracted}
    service._assertion_repo.list_assertions = AsyncMock(
        side_effect=lambda status, limit: by_status[status]
    )
    return service


async def _per_edge(service: GraphSyncService):
    """main's sync: the per-edge loop, which the service falls back to."""
    with patch.object(GraphSyncService, "_try_sync_batched", AsyncMock(return_value=False)):
        return await service.sync()


# -- In memory: decisions ------------------------------------------------------


class MemoryGraph(GraphRepository):
    """main's per-row repository semantics over dicts; the batch methods are
    plain loops over them, so only the service's batching logic is under test."""

    def __init__(self) -> None:
        super().__init__(MagicMock())
        self.nodes: dict[str, tuple] = {}
        self.supports: dict[tuple, dict] = {}
        self.edges: dict[tuple, tuple] = {}

    async def get_node(self, node_id):
        return self.nodes.get(node_id)

    async def upsert_node(self, node):
        self.nodes[node.node_id] = (node.node_type, node.name, node.metadata)
        return node

    async def list_edge_supports(self, source, target, relation, *, active_only=False):
        return [
            SimpleNamespace(support_key=key[3], **row)
            for key, row in sorted(self.supports.items())
            if key[:3] == (source, target, relation) and (row["active"] or not active_only)
        ]

    async def upsert_edge_support(self, source, target, relation, *, support_key, **row):
        self.supports[(source, target, relation, support_key)] = {
            "origin_kind": row["origin_kind"],
            "confidence": float(np.float32(row.get("confidence", 1.0))),
            "source_doc_ids": list(row.get("source_doc_ids") or []),
            "active": row.get("active", True),
            "metadata": row.get("metadata") or {},
        }

    async def deactivate_edge_support(self, source, target, relation, *, support_key):
        row = self.supports.get((source, target, relation, support_key))
        if row is None or not row["active"]:
            return False
        row["active"] = False
        return True

    async def refresh_edge(self, source, target, relation):
        supports = await self.list_edge_supports(source, target, relation, active_only=True)
        if not supports:
            return self.edges.pop((source, target, relation), None) is not None
        self.edges[(source, target, relation)] = (
            max(s.confidence for s in supports),
            sorted({d for s in supports for d in s.source_doc_ids if d}),
            [(s.support_key, s.origin_kind, s.confidence, s.metadata) for s in supports],
        )
        return True

    async def ensure_nodes_batch(self, node_ids):
        for node_id in node_ids:
            self.nodes.setdefault(node_id, ("ticker", node_id, {}))

    async def list_legacy_edge_triples_batch(self, triples):
        return {
            key[:3]
            for key, row in self.supports.items()
            if key[:3] in set(triples) and row["active"] and row["origin_kind"] == "legacy"
        }

    async def upsert_edge_supports_batch(self, supports):
        for row in supports:
            await self.upsert_edge_support(**row)

    async def deactivate_edge_supports_batch(self, items):
        return sum(
            [
                await self.deactivate_edge_support(s, t, r, support_key=k)
                for s, t, r, k in sorted(set(items))
            ]
        )

    async def refresh_edges_batch(self, triples):
        for triple in sorted(set(triples)):
            await self.refresh_edge(*triple)

    def state(self):
        return self.nodes, self.supports, self.edges


async def _batched_in_memory(self, current, retracted, result):
    await self._sync_batched(self._graph_repo, current, retracted, result)
    return True


class TestBatchedDecisions:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", range(12))
    async def test_batched_sync_matches_per_edge(self, seed):
        main_repo = MemoryGraph()
        main_service = _service(MagicMock(), main_repo, seed)
        await _seed(main_repo, main_service._graph.ensure_node, seed)
        main_result = await _per_edge(main_service)

        batched_repo = MemoryGraph()
        batched_service = _service(MagicMock(), batched_repo, seed)
        await _seed(batched_repo, batched_service._graph.ensure_node, seed)
        with patch.object(GraphSyncService, "_try_sync_batched", _batched_in_memory):
            batched_result = await batched_service.sync()

        assert batched_result == main_result
        assert batched_repo.state() == main_repo.state()
        assert main_result.edges_skipped and main_result.edges_removed  # guards exercised


# -- Postgres: rows and concurrency (integration) ------------------------------

DATABASE_URL = os.environ.get("GRAPH_SYNC_TEST_DATABASE_URL")


@pytest.fixture
async def pg():
    if not DATABASE_URL:
        pytest.skip("set GRAPH_SYNC_TEST_DATABASE_URL to a disposable database")
    from src.storage.database import Database
    from src.storage.migrations import apply_migrations

    db = Database(database_url=DATABASE_URL)
    await db.connect()
    await apply_migrations(db)
    try:
        yield db
    finally:
        await db.execute("DELETE FROM causal_nodes WHERE node_id LIKE 'eqv\\_%'")
        await db.close()


async def _reset_and_seed(db, seed: int) -> GraphSyncService:
    await db.execute("DELETE FROM causal_nodes WHERE node_id LIKE 'eqv\\_%'")
    service = _service(db, GraphRepository(db), seed)
    await _seed(service._graph_repo, service._graph.ensure_node, seed)
    return service


async def _snapshot(db) -> tuple:
    """Every column a sync writes, timestamps aside; JSON compared as stored text."""
    return (
        await db.fetch(
            "SELECT node_id, node_type, name, metadata::text FROM causal_nodes "
            "WHERE node_id LIKE 'eqv\\_%' ORDER BY node_id"
        ),
        await db.fetch(
            "SELECT source, target, relation, support_key, origin_kind, confidence, "
            "source_doc_ids, active, metadata::text FROM causal_edge_supports "
            "WHERE source LIKE 'eqv\\_%' ORDER BY 1, 2, 3, 4"
        ),
        await db.fetch(
            "SELECT source, target, relation, confidence, source_doc_ids, metadata::text "
            "FROM causal_edges WHERE source LIKE 'eqv\\_%' ORDER BY 1, 2, 3"
        ),
    )


@pytest.mark.integration
class TestBatchedRowsOnPostgres:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", range(6))
    async def test_batched_rows_match_per_edge(self, pg, seed):
        main_result = await _per_edge(await _reset_and_seed(pg, seed))
        main_rows = await _snapshot(pg)

        service = await _reset_and_seed(pg, seed)
        batched_result = await service.sync()
        batched_rows = await _snapshot(pg)

        assert batched_result == main_result
        assert batched_rows == main_rows
        assert main_rows[2]  # edges were written

    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", range(3))
    async def test_concurrent_syncs_end_where_one_sync_ends(self, pg, seed):
        await _per_edge(await _reset_and_seed(pg, seed))
        main_rows = await _snapshot(pg)

        await _reset_and_seed(pg, seed)
        services = [_service(pg, GraphRepository(pg), seed) for _ in range(4)]
        results = await asyncio.gather(*(s.sync() for s in services))

        assert all(r.errors == [] for r in results)
        assert await _snapshot(pg) == main_rows
