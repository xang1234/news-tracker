"""Tests for sentiment propagation through the causal graph.

Tests the core BFS algorithm, edge-type weighting, decay, confidence
attenuation, cycle detection, and min_impact filtering.
"""

import random
from unittest.mock import AsyncMock

import pytest

from src.graph.causal_graph import CausalGraph
from src.graph.config import GraphConfig
from src.graph.propagation import PropagationImpact, SentimentPropagation
from src.graph.seed_data import ALL_EDGES
from src.graph.storage import GraphRepository


@pytest.fixture
def mock_database() -> AsyncMock:
    """Mock Database instance."""
    db = AsyncMock()
    db.fetch = AsyncMock(return_value=[])
    db.fetchval = AsyncMock(return_value=None)
    db.fetchrow = AsyncMock(return_value=None)
    db.execute = AsyncMock(return_value="DELETE 0")
    return db


@pytest.fixture
def config() -> GraphConfig:
    """Default graph config for tests."""
    return GraphConfig()


@pytest.fixture
def graph(mock_database, config) -> CausalGraph:
    """CausalGraph with mocked database."""
    return CausalGraph(mock_database, config=config)


@pytest.fixture
def propagation(graph, config) -> SentimentPropagation:
    """SentimentPropagation service with mocked graph."""
    return SentimentPropagation(graph=graph, config=config)


# ── Core Propagation Algorithm ──────────────────────────


class TestSentimentPropagation:
    """Test the BFS propagation algorithm."""

    @pytest.mark.asyncio
    async def test_linear_chain_decay(self, propagation, mock_database):
        """A→B→C chain: impact decays at each hop via edge_weight * confidence * decay."""
        # A --depends_on(conf=1.0)--> B --depends_on(conf=1.0)--> C
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "depends_on", "confidence": 1.0, "depth": 1},
            {"source": "B", "target": "C", "relation": "depends_on", "confidence": 1.0, "depth": 2},
        ]

        impacts = await propagation.propagate("A", -0.5)

        assert "B" in impacts
        assert "C" in impacts

        # B: -0.5 * 0.8 (depends_on weight) * 1.0 (confidence) * 0.7 (decay) = -0.28
        assert impacts["B"].impact == pytest.approx(-0.28, abs=1e-4)
        assert impacts["B"].depth == 1

        # C: -0.28 * 0.8 * 1.0 * 0.7 = -0.1568
        assert impacts["C"].impact == pytest.approx(-0.1568, abs=1e-4)
        assert impacts["C"].depth == 2

    @pytest.mark.asyncio
    async def test_branching_both_receive_impact(self, propagation, mock_database):
        """A→B and A→C: both branches receive independent impact."""
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "depends_on", "confidence": 1.0, "depth": 1},
            {
                "source": "A",
                "target": "C",
                "relation": "supplies_to",
                "confidence": 1.0,
                "depth": 1,
            },
        ]

        impacts = await propagation.propagate("A", -0.5)

        assert "B" in impacts
        assert "C" in impacts

        # B: -0.5 * 0.8 (depends_on) * 1.0 * 0.7 = -0.28
        assert impacts["B"].impact == pytest.approx(-0.28, abs=1e-4)
        # C: -0.5 * 0.6 (supplies_to) * 1.0 * 0.7 = -0.21
        assert impacts["C"].impact == pytest.approx(-0.21, abs=1e-4)

    @pytest.mark.asyncio
    async def test_competes_with_flips_sign(self, propagation, mock_database):
        """competes_with edge flips the sentiment sign."""
        mock_database.fetch.return_value = [
            {
                "source": "AMD",
                "target": "NVDA",
                "relation": "competes_with",
                "confidence": 1.0,
                "depth": 1,
            },
        ]

        impacts = await propagation.propagate("AMD", -0.5)

        assert "NVDA" in impacts
        # -0.5 * (-0.3) * 1.0 * 0.7 = +0.105
        assert impacts["NVDA"].impact == pytest.approx(0.105, abs=1e-4)
        assert impacts["NVDA"].path_relation == "competes_with"

    @pytest.mark.asyncio
    async def test_blocks_edge_flips_sign(self, propagation, mock_database):
        """blocks edge inverts the impact direction."""
        mock_database.fetch.return_value = [
            {"source": "X", "target": "Y", "relation": "blocks", "confidence": 0.8, "depth": 1},
        ]

        impacts = await propagation.propagate("X", 0.4)

        assert "Y" in impacts
        # 0.4 * (-0.4) * 0.8 * 0.7 = -0.0896
        assert impacts["Y"].impact == pytest.approx(-0.0896, abs=1e-4)

    @pytest.mark.asyncio
    async def test_min_impact_filtering(self, propagation, mock_database):
        """Impacts below min_impact threshold are excluded."""
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "drives", "confidence": 0.01, "depth": 1},
        ]

        # 0.1 * 0.5 (drives) * 0.01 * 0.7 = 0.00035 < 0.01 min_impact
        impacts = await propagation.propagate("A", 0.1)

        assert "B" not in impacts

    @pytest.mark.asyncio
    async def test_custom_min_impact(self, propagation, mock_database):
        """Custom min_impact override works."""
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "depends_on", "confidence": 1.0, "depth": 1},
        ]

        # -0.1 * 0.8 * 1.0 * 0.7 = -0.056
        # With min_impact=0.1, this should be filtered out
        impacts = await propagation.propagate("A", -0.1, min_impact=0.1)
        assert "B" not in impacts

        # With min_impact=0.01, this should pass
        impacts = await propagation.propagate("A", -0.1, min_impact=0.01)
        assert "B" in impacts

    @pytest.mark.asyncio
    async def test_no_downstream_returns_empty(self, propagation, mock_database):
        """Node with no outgoing edges returns empty dict."""
        mock_database.fetch.return_value = []

        impacts = await propagation.propagate("ISOLATED_NODE", -0.5)

        assert impacts == {}

    @pytest.mark.asyncio
    async def test_first_arrival_wins(self, propagation, mock_database):
        """When a node is reachable via multiple paths, shallowest wins."""
        # A→B (depth 1) and A→C→B (depth 2) — B should keep depth-1 impact
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "depends_on", "confidence": 1.0, "depth": 1},
            {"source": "A", "target": "C", "relation": "depends_on", "confidence": 1.0, "depth": 1},
            {
                "source": "C",
                "target": "B",
                "relation": "supplies_to",
                "confidence": 1.0,
                "depth": 2,
            },
        ]

        impacts = await propagation.propagate("A", -0.5)

        assert impacts["B"].depth == 1
        # Depth-1 impact: -0.5 * 0.8 * 1.0 * 0.7 = -0.28
        assert impacts["B"].impact == pytest.approx(-0.28, abs=1e-4)

    @pytest.mark.asyncio
    async def test_edge_confidence_attenuates(self, propagation, mock_database):
        """Low confidence edge halves the impact."""
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "depends_on", "confidence": 0.5, "depth": 1},
        ]

        impacts = await propagation.propagate("A", -0.5)

        assert "B" in impacts
        # -0.5 * 0.8 * 0.5 * 0.7 = -0.14
        assert impacts["B"].impact == pytest.approx(-0.14, abs=1e-4)
        assert impacts["B"].edge_confidence == 0.5

    @pytest.mark.asyncio
    async def test_mixed_edge_types(self, propagation, mock_database):
        """Different edge types apply their respective weights."""
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "depends_on", "confidence": 1.0, "depth": 1},
            {
                "source": "A",
                "target": "C",
                "relation": "competes_with",
                "confidence": 1.0,
                "depth": 1,
            },
            {"source": "A", "target": "D", "relation": "drives", "confidence": 1.0, "depth": 1},
        ]

        impacts = await propagation.propagate("A", -0.5)

        # depends_on: -0.5 * 0.8 * 0.7 = -0.28
        assert impacts["B"].impact == pytest.approx(-0.28, abs=1e-4)
        # competes_with: -0.5 * (-0.3) * 0.7 = +0.105
        assert impacts["C"].impact == pytest.approx(0.105, abs=1e-4)
        # drives: -0.5 * 0.5 * 0.7 = -0.175
        assert impacts["D"].impact == pytest.approx(-0.175, abs=1e-4)

    @pytest.mark.asyncio
    async def test_propagation_impact_dataclass(self):
        """PropagationImpact is frozen and has correct fields."""
        impact = PropagationImpact(
            node_id="NVDA",
            impact=-0.14,
            depth=1,
            path_relation="depends_on",
            edge_confidence=0.9,
        )
        assert impact.node_id == "NVDA"
        assert impact.impact == -0.14
        assert impact.depth == 1

    @pytest.mark.asyncio
    async def test_unknown_relation_zero_weight(self, propagation, mock_database):
        """Unknown edge relation type gets zero weight → filtered out."""
        mock_database.fetch.return_value = [
            {
                "source": "A",
                "target": "B",
                "relation": "unknown_rel",
                "confidence": 1.0,
                "depth": 1,
            },
        ]

        impacts = await propagation.propagate("A", -0.5)
        # 0.0 weight → impact = 0 → below min_impact threshold
        assert "B" not in impacts

    @pytest.mark.asyncio
    async def test_positive_sentiment_propagates(self, propagation, mock_database):
        """Positive sentiment delta propagates correctly."""
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "depends_on", "confidence": 1.0, "depth": 1},
        ]

        impacts = await propagation.propagate("A", 0.3)

        assert "B" in impacts
        # 0.3 * 0.8 * 1.0 * 0.7 = 0.168
        assert impacts["B"].impact == pytest.approx(0.168, abs=1e-4)
        assert impacts["B"].impact > 0


# ── get_downstream_edges Repository Method ──────────────


class TestGetDownstreamEdges:
    """Test the repository-level get_downstream_edges method."""

    @pytest.mark.asyncio
    async def test_returns_edge_tuples(self, mock_database):
        """get_downstream_edges returns (source, target, relation, confidence, depth)."""
        mock_database.fetch.return_value = [
            {
                "source": "TSMC",
                "target": "NVDA",
                "relation": "supplies_to",
                "confidence": 0.9,
                "depth": 1,
            },
            {
                "source": "NVDA",
                "target": "MSFT",
                "relation": "supplies_to",
                "confidence": 0.8,
                "depth": 2,
            },
        ]

        repo = GraphRepository(mock_database)
        edges = await repo.get_downstream_edges("TSMC", max_depth=3)

        assert len(edges) == 2
        assert edges[0] == ("TSMC", "NVDA", "supplies_to", 0.9, 1)
        assert edges[1] == ("NVDA", "MSFT", "supplies_to", 0.8, 2)

    @pytest.mark.asyncio
    async def test_empty_when_no_edges(self, mock_database):
        """Isolated node returns empty list."""
        mock_database.fetch.return_value = []

        repo = GraphRepository(mock_database)
        edges = await repo.get_downstream_edges("ISOLATED", max_depth=3)

        assert edges == []

    @pytest.mark.asyncio
    async def test_depth_passed_to_query(self, mock_database):
        """Max depth parameter is forwarded to the SQL query."""
        mock_database.fetch.return_value = []

        repo = GraphRepository(mock_database)
        await repo.get_downstream_edges("A", max_depth=5)

        # Verify the depth parameter was passed
        call_args = mock_database.fetch.call_args
        assert call_args[0][1] == "A"
        assert call_args[0][2] == 5

    @pytest.mark.asyncio
    async def test_causal_graph_wrapper_clamps_depth(self, mock_database):
        """CausalGraph wrapper clamps depth to max_traversal_depth."""
        config = GraphConfig(max_traversal_depth=3)
        cg = CausalGraph(mock_database, config=config)
        mock_database.fetch.return_value = []

        await cg.get_downstream_edges("A", max_depth=10)

        call_args = mock_database.fetch.call_args
        # Should be clamped to 3
        assert call_args[0][2] == 3


# ── Batch propagation over a prefetched adjacency ───────


def _cte_rows(edges: dict[str, list[tuple[str, str, float]]], source: str, max_depth: int):
    """Rows main's ``get_downstream_edges`` CTE returns: every simple path, by depth."""
    rows, paths = [], [[source]]
    for depth in range(1, max_depth + 1):
        next_paths = []
        for path in paths:
            for target, relation, confidence in edges.get(path[-1], ()):
                if depth > 1 and target in path:
                    continue
                rows.append(
                    {
                        "source": path[-1],
                        "target": target,
                        "relation": relation,
                        "confidence": confidence,
                        "depth": depth,
                    }
                )
                next_paths.append([*path, target])
        paths = next_paths
    return rows


# Diamond (A→B, A→C→B), a cycle back to the source (C→A), and a node one
# hop past the propagation depth (F→G, four hops out).
_GRAPH = {
    "A": [("B", "depends_on", 1.0), ("C", "drives", 0.9)],
    "B": [("E", "depends_on", 0.7)],
    "C": [("A", "blocks", 1.0), ("B", "supplies_to", 1.0), ("D", "competes_with", 0.8)],
    "D": [("E", "drives", 1.0)],
    "E": [("F", "depends_on", 1.0)],
    "F": [("G", "depends_on", 1.0)],
}


class TestPropagateFromAdjacency:
    @pytest.mark.asyncio
    async def test_matches_propagate_on_same_graph(self, propagation, mock_database):
        mock_database.fetch.return_value = _cte_rows(_GRAPH, "A", 3)
        expected = await propagation.propagate("A", 0.5)

        assert set(expected) == {"B", "C", "D", "E", "F"}
        assert propagation.propagate_from_adjacency(_GRAPH, "A", 0.5) == expected

    def test_shared_adjacency_does_not_extend_depth(self, propagation):
        # X→D puts D's out-edges in an adjacency fetched for both A and X; A
        # must still stop three hops out.
        chain = {
            "A": [("B", "depends_on", 1.0)],
            "B": [("C", "depends_on", 1.0)],
            "C": [("D", "depends_on", 1.0)],
            "D": [("E", "depends_on", 1.0)],
            "X": [("D", "depends_on", 1.0)],
        }

        impacts = propagation.propagate_from_adjacency(chain, "A", -0.5)

        assert {node: impact.depth for node, impact in impacts.items()} == {
            "B": 1,
            "C": 2,
            "D": 3,
        }

    @pytest.mark.asyncio
    async def test_load_clamps_depth_to_traversal_limit(self, mock_database):
        config = GraphConfig(propagation_max_depth=3, max_traversal_depth=2)
        propagation = SentimentPropagation(CausalGraph(mock_database, config=config), config)
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "drives", "confidence": 1.0},
        ]

        adjacency = await propagation.load_downstream_adjacency(["A"])

        assert adjacency == {"A": [("B", "drives", 1.0)]}
        assert mock_database.fetch.call_args[0][1:] == (["A"], 2)


# ── Tie-break rule: strongest arrival wins ─────────────

# (source, target, relation, confidence, depth) rows of the recursive CTE. Postgres
# returns rows inside a depth in whatever order its plan produces, so every test
# also runs on the reversed rows.
_DIAMONDS: dict[str, list[tuple]] = {
    "one_level": [
        ("S", "n", "competes_with", 1.0, 1),
        ("S", "p", "supplies_to", 1.0, 1),
        ("n", "D", "drives", 1.0, 2),
        ("p", "D", "drives", 1.0, 2),
    ],
    "two_hops": [
        ("S", "A", "supplies_to", 1.0, 1),
        ("S", "B", "supplies_to", 1.0, 1),
        ("A", "z", "supplies_to", 1.0, 2),
        ("B", "m", "competes_with", 1.0, 2),
        ("z", "D", "drives", 1.0, 3),
        ("m", "D", "drives", 1.0, 3),
    ],
    "pruned": [
        ("S", "X", "blocks", 0.03, 1),  # |impact| below min_impact: pruned
        ("S", "A", "depends_on", 1.0, 1),
        ("X", "Y", "depends_on", 1.0, 2),  # X not reached yet at this row
        ("A", "X", "depends_on", 1.0, 2),
        ("X", "Y", "depends_on", 1.0, 3),
    ],
}


def _rows(edges: list[tuple], reverse: bool = False) -> list[dict]:
    keys = ("source", "target", "relation", "confidence", "depth")
    rows = [dict(zip(keys, edge, strict=True)) for edge in edges]
    return rows[::-1] if reverse else rows


def _summary(impacts: dict[str, PropagationImpact]) -> dict[str, tuple[float, int]]:
    return {node: (i.impact, i.depth) for node, i in impacts.items()}


def _full(impacts: dict[str, PropagationImpact]) -> dict[str, tuple]:
    return {
        node: (i.impact, i.depth, tuple((h.from_node, h.to_node, h.relation) for h in i.path))
        for node, i in impacts.items()
    }


@pytest.mark.parametrize("reverse", [False, True])
class TestStrongestArrivalWins:
    """A node takes the strongest |impact| among the edges that reach it at its shallowest
    level; an exact tie goes to the smaller (parent node_id, relation). Row order is irrelevant.
    """

    async def test_signs_meet_at_one_level(self, propagation, mock_database, reverse):
        mock_database.fetch.return_value = _rows(_DIAMONDS["one_level"], reverse)
        impacts = await propagation.propagate("S", 1.0)
        # via p: 0.42 * 0.5 * 0.7 = +0.147 outweighs via n: -0.21 * 0.5 * 0.7 = -0.0735
        assert _summary(impacts) == {"n": (-0.21, 1), "p": (0.42, 1), "D": (0.147, 2)}
        assert [hop.from_node for hop in impacts["D"].path] == ["S", "p"]

    async def test_signs_meet_after_two_hops(self, propagation, mock_database, reverse):
        mock_database.fetch.return_value = _rows(_DIAMONDS["two_hops"], reverse)
        impacts = await propagation.propagate("S", 1.0)
        assert _summary(impacts) == {
            "A": (0.42, 1),
            "B": (0.42, 1),
            "z": (0.1764, 2),
            "m": (-0.0882, 2),
            "D": (0.06174, 3),  # via z; via m it would be -0.03087
        }
        assert [hop.from_node for hop in impacts["D"].path] == ["S", "A", "z"]

    async def test_node_pruned_at_one_level_is_reached_at_the_next(
        self, propagation, mock_database, reverse
    ):
        mock_database.fetch.return_value = _rows(_DIAMONDS["pruned"], reverse)
        impacts = await propagation.propagate("S", 1.0)
        # X first clears min_impact at level 2, so its edge to Y is a level-3 arrival.
        assert _summary(impacts) == {"A": (0.56, 1), "X": (0.3136, 2), "Y": (0.175616, 3)}
        assert all(len(i.path) == i.depth for i in impacts.values())

    async def test_stronger_relation_wins_between_the_same_pair(
        self, propagation, mock_database, reverse
    ):
        # Seed graph: TSM supplies_to INTC (0.6 weight) and competes_with INTC (-0.3).
        mock_database.fetch.return_value = _rows(
            [
                ("TSM", "INTC", "competes_with", 0.7, 1),
                ("TSM", "INTC", "supplies_to", 0.7, 1),
            ],
            reverse,
        )
        impacts = await propagation.propagate("TSM", -0.5)
        assert _summary(impacts) == {"INTC": (-0.147, 1)}
        assert impacts["INTC"].path_relation == "supplies_to"

    async def test_exact_tie_goes_to_smaller_parent_then_relation(
        self, propagation, mock_database, reverse
    ):
        # p and q both reach T with |impact| 0.0735; from p, supplies_to at 0.5 confidence
        # ties competes_with at 1.0 (0.6 * 0.5 == 0.3 * 1.0) with the opposite sign.
        mock_database.fetch.return_value = _rows(
            [
                ("S", "q", "drives", 1.0, 1),
                ("S", "p", "drives", 1.0, 1),
                ("q", "T", "supplies_to", 0.5, 2),
                ("p", "T", "supplies_to", 0.5, 2),
                ("p", "T", "competes_with", 1.0, 2),
            ],
            reverse,
        )
        impacts = await propagation.propagate("S", 1.0)
        assert _summary(impacts)["T"] == (-0.0735, 2)
        assert [(h.from_node, h.relation) for h in impacts["T"].path] == [
            ("S", "drives"),
            ("p", "competes_with"),
        ]

    async def test_source_self_loop_is_not_an_impact(self, propagation, mock_database, reverse):
        mock_database.fetch.return_value = _rows(
            [("S", "S", "depends_on", 1.0, 1), ("S", "A", "depends_on", 1.0, 1)], reverse
        )
        impacts = await propagation.propagate("S", 1.0)
        assert _summary(impacts) == {"A": (0.56, 1)}


class TestSeedGraphRowOrder:
    async def test_every_source_ignores_row_order(self, propagation, mock_database):
        """Shuffled CTE rows give the BFS result over the full adjacency, for every source."""
        adjacency: dict[str, list[tuple[str, str, float]]] = {}
        for edge in ALL_EDGES:
            adjacency.setdefault(edge.source, []).append(
                (edge.target, edge.relation, edge.confidence)
            )

        for source in sorted(adjacency):
            expected = _full(propagation.propagate_from_adjacency(adjacency, source, -0.5))
            rows = _cte_rows(adjacency, source, 3)
            for seed in range(3):
                random.Random(seed).shuffle(rows)
                mock_database.fetch.return_value = list(rows)
                assert _full(await propagation.propagate(source, -0.5)) == expected, source


@pytest.mark.integration
class TestSeedGraphOnPostgres:
    async def test_insert_order_does_not_change_impacts_or_paths(self, pg):
        edges = [
            (f"eqv_{e.source}", f"eqv_{e.target}", e.relation, e.confidence) for e in ALL_EDGES
        ]
        nodes = sorted({node for edge in edges for node in edge[:2]})
        sources = sorted({edge[0] for edge in edges})
        propagation = SentimentPropagation(CausalGraph(pg))

        results = []
        for seed in range(4):
            random.Random(seed).shuffle(edges)
            await pg.execute("DELETE FROM causal_nodes WHERE node_id LIKE 'eqv\\_%'")
            await pg.pool.executemany(
                "INSERT INTO causal_nodes (node_id, node_type, name) VALUES ($1, 'ticker', $1)",
                [(node,) for node in nodes],
            )
            await pg.pool.executemany(
                "INSERT INTO causal_edges (source, target, relation, confidence) "
                "VALUES ($1, $2, $3, $4)",
                edges,
            )
            results.append({s: _full(await propagation.propagate(s, -0.5)) for s in sources})

        assert all(result == results[0] for result in results[1:])
        assert results[0]["eqv_TSM"]["eqv_INTC"][:2] == (-0.147, 1)

    @pytest.mark.parametrize("name", list(_DIAMONDS))
    async def test_postgres_traversal_matches_the_algorithm_over_its_rows(self, pg, name):
        """On Postgres, propagate() equals the algorithm over the rows the CTE returns."""
        graph = CausalGraph(pg)
        for source, target, relation, confidence, _ in _DIAMONDS[name]:
            source, target = f"eqv_{name}_{source}", f"eqv_{name}_{target}"
            await graph.ensure_node(source)
            await graph.ensure_node(target)
            await graph.repository.add_edge(source, target, relation, confidence)

        origin = f"eqv_{name}_S"
        stub = AsyncMock()
        stub.get_downstream_edges.return_value = await graph.get_downstream_edges(
            origin, max_depth=3
        )
        expected = await SentimentPropagation(stub).propagate(origin, 1.0)
        actual = await SentimentPropagation(graph).propagate(origin, 1.0)

        assert _summary(actual) == _summary(expected)
        assert set(actual) == {f"eqv_{name}_{edge[1]}" for edge in _DIAMONDS[name]}


# ── Edge Weight Lookup ──────────────────────────────────


class TestEdgeWeightLookup:
    """Test the _get_edge_weight helper."""

    def test_all_known_relations(self, propagation):
        """All 5 relation types return their configured weight."""
        assert propagation._get_edge_weight("depends_on") == 0.8
        assert propagation._get_edge_weight("supplies_to") == 0.6
        assert propagation._get_edge_weight("competes_with") == -0.3
        assert propagation._get_edge_weight("drives") == 0.5
        assert propagation._get_edge_weight("blocks") == -0.4

    def test_unknown_relation_returns_zero(self, propagation):
        """Unknown relation type returns 0.0."""
        assert propagation._get_edge_weight("some_unknown") == 0.0

    def test_custom_config_weights(self, graph):
        """Custom config overrides default weights."""
        custom_config = GraphConfig(propagation_weight_depends_on=0.95)
        prop = SentimentPropagation(graph=graph, config=custom_config)
        assert prop._get_edge_weight("depends_on") == 0.95


class TestPropagationPath:
    """Causal path reconstruction (o59.3): ordered edges with per-hop detail."""

    @pytest.mark.asyncio
    async def test_linear_chain_records_ordered_path(self, propagation, mock_database):
        # A --depends_on--> B --supplies_to--> C
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "depends_on", "confidence": 1.0, "depth": 1},
            {
                "source": "B",
                "target": "C",
                "relation": "supplies_to",
                "confidence": 0.9,
                "depth": 2,
            },
        ]

        impacts = await propagation.propagate("A", -0.5)

        # B is one hop from the source.
        b_path = impacts["B"].path
        assert [(h.from_node, h.to_node, h.relation) for h in b_path] == [("A", "B", "depends_on")]
        assert b_path[0].edge_confidence == 1.0

        # C carries the full ordered chain A→B→C.
        c_path = impacts["C"].path
        assert [(h.from_node, h.to_node, h.relation) for h in c_path] == [
            ("A", "B", "depends_on"),
            ("B", "C", "supplies_to"),
        ]
        assert c_path[-1].edge_confidence == 0.9
        # len(path) == depth, and the reaching edge is path[-1].
        assert len(c_path) == impacts["C"].depth == 2
        assert c_path[-1].relation == impacts["C"].path_relation

    @pytest.mark.asyncio
    async def test_depth_one_path_has_single_hop(self, propagation, mock_database):
        mock_database.fetch.return_value = [
            {
                "source": "AMD",
                "target": "NVDA",
                "relation": "competes_with",
                "confidence": 0.8,
                "depth": 1,
            },
        ]

        impacts = await propagation.propagate("AMD", -0.5)

        path = impacts["NVDA"].path
        assert len(path) == 1
        assert path[0].from_node == "AMD"
        assert path[0].to_node == "NVDA"
        assert path[0].relation == "competes_with"
        assert path[0].edge_confidence == 0.8

    @pytest.mark.asyncio
    async def test_branches_have_independent_paths(self, propagation, mock_database):
        # A→B and A→C→D: D's path must not include B.
        mock_database.fetch.return_value = [
            {"source": "A", "target": "B", "relation": "depends_on", "confidence": 1.0, "depth": 1},
            {"source": "A", "target": "C", "relation": "depends_on", "confidence": 1.0, "depth": 1},
            {"source": "C", "target": "D", "relation": "depends_on", "confidence": 1.0, "depth": 2},
        ]

        impacts = await propagation.propagate("A", -0.5)

        assert [h.to_node for h in impacts["D"].path] == ["C", "D"]
        assert [h.to_node for h in impacts["B"].path] == ["B"]
