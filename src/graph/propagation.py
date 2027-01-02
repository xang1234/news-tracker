"""Sentiment propagation through the causal graph.

Implements edge-type-aware BFS to propagate sentiment deltas from a source
node to downstream nodes. Each edge type has a configurable weight (with sign)
and edge confidence attenuates the signal.

Which path sets a node's impact (a total order, so the same graph always gives
the same impacts and paths whatever order Postgres returns its edges in):

1. Shallowest level wins. A node is reached at the first BFS level where an
   arrival clears ``min_impact``; deeper paths to it are ignored.
2. Strongest arrival wins within that level. Among the edges from the previous
   level's nodes, the largest ``|impact|`` (rounded to the reported 6 places)
   wins, whatever its sign. Each hop only scales its parent's impact, so this
   is the strongest shallowest path.
3. An exact tie goes to the smaller ``(parent node_id, relation)``.

Only the previous level's nodes are parents, so ``len(path) == depth``, and the
source is never its own impact.

Example:
    propagation = SentimentPropagation(causal_graph)
    impacts = await propagation.propagate("theme_hbm_demand", -0.2)
    # → {"NVDA": PropagationImpact(impact=-0.14, depth=1, ...), ...}
"""

import logging
from collections import defaultdict
from dataclasses import dataclass

from .causal_graph import CausalGraph
from .config import GraphConfig

logger = logging.getLogger(__name__)

# Mapping from relation type to config field name suffix
_WEIGHT_FIELD_MAP = {
    "depends_on": "propagation_weight_depends_on",
    "supplies_to": "propagation_weight_supplies_to",
    "competes_with": "propagation_weight_competes_with",
    "drives": "propagation_weight_drives",
    "blocks": "propagation_weight_blocks",
}


@dataclass(frozen=True)
class PropagationHop:
    """One edge traversed on the path from the source to an affected node.

    Attributes:
        from_node: Upstream node of this hop.
        to_node: Downstream node of this hop.
        relation: Edge type traversed (e.g. ``supplies_to``).
        edge_confidence: Confidence of this edge.
    """

    from_node: str
    to_node: str
    relation: str
    edge_confidence: float


@dataclass(frozen=True)
class PropagationImpact:
    """Impact of sentiment propagation on a single node.

    Attributes:
        node_id: The affected node.
        impact: Propagated sentiment delta (sign preserved through edge weights).
        depth: Number of hops from the source node.
        path_relation: Edge type of the hop that reached this node.
        edge_confidence: Confidence of that reaching edge.
        path: Ordered edges from the source to this node (the causal chain);
            ``path[-1]`` is the reaching hop, so ``len(path) == depth``.
    """

    node_id: str
    impact: float
    depth: int
    path_relation: str
    edge_confidence: float
    path: tuple[PropagationHop, ...] = ()


class SentimentPropagation:
    """Propagate sentiment changes through the causal graph.

    Uses level-by-level BFS with edge-type-aware weights:
    - depends_on (+0.8): downstream dependency inherits impact
    - supplies_to (+0.6): supplier impact flows to customer
    - competes_with (-0.3): competitor impact inverts
    - drives (+0.5): driver impact flows forward
    - blocks (-0.4): blocker impact inverts
    """

    def __init__(
        self,
        graph: CausalGraph,
        config: GraphConfig | None = None,
    ) -> None:
        self._graph = graph
        self._config = config or GraphConfig()

    def _max_depth(self) -> int:
        return min(self._config.propagation_max_depth, self._config.max_traversal_depth)

    async def load_downstream_adjacency(
        self, source_nodes: list[str]
    ) -> dict[str, list[tuple[str, str, float]]]:
        """Fetch, in one query, every edge ``propagate_from_adjacency`` can walk."""
        return await self._graph.repository.get_downstream_adjacency(
            source_nodes, self._max_depth()
        )

    def propagate_from_adjacency(
        self,
        adjacency: dict[str, list[tuple[str, str, float]]],
        source_node: str,
        sentiment_delta: float,
        max_depth: int | None = None,
        min_impact: float | None = None,
    ) -> dict[str, PropagationImpact]:
        """``propagate()`` over a ``load_downstream_adjacency()`` result, with no I/O.

        Same BFS and tie-break rule (module docstring), so one adjacency fetch
        serves any number of source nodes.
        """
        depth = max_depth if max_depth is not None else self._max_depth()
        threshold = min_impact if min_impact is not None else self._config.propagation_min_impact
        decay = self._config.propagation_default_decay

        impacts: dict[str, PropagationImpact] = {}
        frontier: dict[str, tuple[float, tuple[PropagationHop, ...]]] = {
            source_node: (sentiment_delta, ())
        }
        for level in range(1, depth + 1):
            # target -> (-|impact|, parent, relation, impact, confidence): the smallest
            # tuple is the winning arrival, per the module docstring's rule.
            best: dict[str, tuple[float, str, str, float, float]] = {}
            for parent, (parent_impact, _) in frontier.items():
                for target, relation, confidence in adjacency.get(parent, ()):
                    if target == source_node or target in impacts:
                        continue
                    impact = parent_impact * self._get_edge_weight(relation) * confidence * decay
                    if abs(impact) < threshold:
                        continue
                    impact = round(impact, 6)
                    arrival = (-abs(impact), parent, relation, impact, confidence)
                    if target not in best or arrival < best[target]:
                        best[target] = arrival

            parents, frontier = frontier, {}
            for target in sorted(best):
                _, parent, relation, impact, confidence = best[target]
                path = (*parents[parent][1], PropagationHop(parent, target, relation, confidence))
                impacts[target] = PropagationImpact(
                    node_id=target,
                    impact=impact,
                    depth=level,
                    path_relation=relation,
                    edge_confidence=confidence,
                    path=path,
                )
                frontier[target] = (impact, path)
        return impacts

    def _get_edge_weight(self, relation: str) -> float:
        """Look up the propagation weight for an edge type."""
        field_name = _WEIGHT_FIELD_MAP.get(relation)
        if field_name is None:
            return 0.0
        return getattr(self._config, field_name)

    async def propagate(
        self,
        source_node: str,
        sentiment_delta: float,
        max_depth: int | None = None,
        min_impact: float | None = None,
    ) -> dict[str, PropagationImpact]:
        """Propagate a sentiment delta through downstream edges.

        Fetches the downstream edges via ``get_downstream_edges()``, then runs the
        BFS of ``propagate_from_adjacency()`` over them: impact per hop is
        ``parent_impact * edge_weight * confidence * decay``, arrivals below
        ``min_impact`` are dropped, and the module docstring's rule picks the path.

        Args:
            source_node: Node where sentiment changed.
            sentiment_delta: Magnitude of sentiment change (e.g., -0.2).
            max_depth: Override config propagation_max_depth.
            min_impact: Override config propagation_min_impact.

        Returns:
            Dict mapping node_id to PropagationImpact for all affected nodes.
        """
        requested = max_depth if max_depth is not None else self._config.propagation_max_depth
        depth = min(requested, self._config.max_traversal_depth)

        edges = await self._graph.get_downstream_edges(source_node, max_depth=depth)

        if not edges:
            return {}

        # The CTE returns an edge once per simple path that reaches it; the BFS
        # needs each edge once, in any order.
        adjacency: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        for (source, target, relation), confidence in {e[:3]: e[3] for e in edges}.items():
            adjacency[source].append((target, relation, confidence))

        impacts = self.propagate_from_adjacency(
            adjacency, source_node, sentiment_delta, max_depth=depth, min_impact=min_impact
        )

        logger.info(
            "Sentiment propagation complete",
            source_node=source_node,
            sentiment_delta=sentiment_delta,
            affected_nodes=len(impacts),
            max_depth=depth,
        )

        return impacts
