"""1-hop and 2-hop path scoring with decomposed factors.

Scores structural paths using four decomposed factors per edge:
confidence, freshness, corroboration, and sign. Path scores
compound across hops with configurable decay.

This is NOT sentiment propagation — it evaluates the strength
of structural connections, not the impact of a signal. The
outputs are explanation-ready: each scored path carries a full
breakdown of how the factors contributed.

Scoring formula per edge:
    edge_score = confidence * freshness_factor * corroboration_factor

Path composite:
    path_score = product(edge_scores) * hop_decay^(hops-1)
    path_sign = product(edge_signs)

All functions are stateless — the caller provides a
StructuralSnapshot and a source concept.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from src.graph.structural import StructuralRelation, StructuralSnapshot

# -- Configuration defaults ---------------------------------------------------

DEFAULT_HOP_DECAY = 0.7
DEFAULT_FRESHNESS_HALF_LIFE_DAYS = 90.0
DEFAULT_FRESHNESS_UNKNOWN = 0.5
DEFAULT_DIVERSITY_CEILING = 3
DEFAULT_VOLUME_CEILING = 5
DEFAULT_MIN_PATH_SCORE = 0.01

_LN2 = math.log(2)


# -- Scored edge ---------------------------------------------------------------


@dataclass(frozen=True)
class ScoredEdge:
    """A single edge scored with decomposed factors.

    Attributes:
        relation: The underlying structural relation.
        freshness_factor: 0-1 from temporal decay.
        corroboration_factor: 0-1 from evidence diversity/volume/agreement.
        edge_score: confidence * freshness * corroboration.
    """

    relation: StructuralRelation
    freshness_factor: float
    corroboration_factor: float
    edge_score: float


# -- Path score breakdown ------------------------------------------------------


@dataclass(frozen=True)
class PathScoreBreakdown:
    """Decomposed path score for explanation UIs.

    Attributes:
        confidence_product: Product of edge confidences.
        freshness_product: Product of freshness factors.
        corroboration_product: Product of corroboration factors.
        hop_decay: Decay factor applied for path length.
    """

    confidence_product: float
    freshness_product: float
    corroboration_product: float
    hop_decay: float


# -- Scored path ---------------------------------------------------------------


@dataclass(frozen=True)
class ScoredPath:
    """A scored 1-hop or 2-hop path through the structural graph.

    Attributes:
        source_concept_id: Path start.
        target_concept_id: Path end.
        hops: Number of edges (1 or 2).
        path_score: Composite score (0-1, higher = stronger connection).
        path_sign: Net sign (+1 cooperative, -1 competitive).
        breakdown: Decomposed score factors.
        edges: Scored edges in path order.
        intermediate_concept_id: The middle node (2-hop paths only).
    """

    source_concept_id: str
    target_concept_id: str
    hops: int
    path_score: float
    path_sign: int
    breakdown: PathScoreBreakdown
    edges: list[ScoredEdge] = field(default_factory=list)
    intermediate_concept_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize for publication and explanation UIs."""
        return {
            "source_concept_id": self.source_concept_id,
            "target_concept_id": self.target_concept_id,
            "hops": self.hops,
            "path_score": round(self.path_score, 4),
            "path_sign": self.path_sign,
            "breakdown": {
                "confidence_product": round(self.breakdown.confidence_product, 4),
                "freshness_product": round(self.breakdown.freshness_product, 4),
                "corroboration_product": round(self.breakdown.corroboration_product, 4),
                "hop_decay": round(self.breakdown.hop_decay, 4),
            },
            "intermediate_concept_id": self.intermediate_concept_id,
            "edge_predicates": [e.relation.predicate for e in self.edges],
        }


# -- Factor computation (stateless) -------------------------------------------


def compute_freshness_factor(
    valid_from: datetime | None,
    now: datetime,
    *,
    half_life_days: float = DEFAULT_FRESHNESS_HALF_LIFE_DAYS,
) -> float:
    """Exponential decay from relationship start to now.

    More recent relationships score higher. Unknown validity
    gets a moderate default.
    """
    if valid_from is None:
        return DEFAULT_FRESHNESS_UNKNOWN
    days = max(0.0, (now - valid_from).total_seconds() / 86400)
    return math.exp(-_LN2 * days / half_life_days)


def compute_corroboration_factor(
    support_count: int,
    contradiction_count: int,
    source_diversity: int,
    *,
    diversity_ceiling: int = DEFAULT_DIVERSITY_CEILING,
    volume_ceiling: int = DEFAULT_VOLUME_CEILING,
) -> float:
    """Evidence quality from diversity, volume, and agreement.

    Three sub-factors multiplied:
        - support_ratio: support / (support + contradiction)
        - diversity: min(1.0, source_diversity / ceiling)
        - volume: min(1.0, support / ceiling)
    """
    total = support_count + contradiction_count
    if total == 0:
        return 0.0

    support_ratio = support_count / total
    diversity = min(1.0, source_diversity / diversity_ceiling)
    volume = min(1.0, support_count / volume_ceiling)
    return support_ratio * diversity * volume


# -- Edge scoring --------------------------------------------------------------


def score_edge(
    relation: StructuralRelation,
    now: datetime,
    *,
    half_life_days: float = DEFAULT_FRESHNESS_HALF_LIFE_DAYS,
    diversity_ceiling: int = DEFAULT_DIVERSITY_CEILING,
    volume_ceiling: int = DEFAULT_VOLUME_CEILING,
) -> ScoredEdge:
    """Score a single structural relation with decomposed factors."""
    freshness = compute_freshness_factor(
        relation.valid_from,
        now,
        half_life_days=half_life_days,
    )
    corroboration = compute_corroboration_factor(
        relation.support_count,
        relation.contradiction_count,
        relation.source_diversity,
        diversity_ceiling=diversity_ceiling,
        volume_ceiling=volume_ceiling,
    )
    return ScoredEdge(
        relation=relation,
        freshness_factor=round(freshness, 4),
        corroboration_factor=round(corroboration, 4),
        edge_score=round(relation.confidence * freshness * corroboration, 4),
    )


# -- Adjacency & pre-scored edge index -----------------------------------------


@dataclass(frozen=True)
class ScoredPathIndex:
    """Pre-indexed, pre-scored outgoing adjacency for a StructuralSnapshot.

    Build once via ``build_scored_index(snapshot, now=...)`` and pass to
    repeated ``score_paths_from(..., scored_index=idx)`` calls to avoid
    rebuilding adjacency (O(E)) and re-scoring edges on every source query.
    """

    adjacency: dict[str, tuple[ScoredEdge, ...]]
    now: datetime
    half_life_days: float = DEFAULT_FRESHNESS_HALF_LIFE_DAYS
    diversity_ceiling: int = DEFAULT_DIVERSITY_CEILING
    volume_ceiling: int = DEFAULT_VOLUME_CEILING


# Weak-ref caches keyed by id(StructuralSnapshot) with cleanup callbacks so
# repeated score_paths_from() calls on the same snapshot reuse adjacency &
# scored edges automatically without requiring hashability or retaining
# snapshots past their natural lifetime.
_ADJACENCY_CACHE: dict[
    int,
    tuple[weakref.ref[StructuralSnapshot], int, dict[str, list[StructuralRelation]]],
] = {}

_SCORED_EDGE_CACHE: dict[
    int,
    tuple[
        weakref.ref[StructuralSnapshot],
        int,
        dict[tuple[datetime, float, int, int], dict[int, ScoredEdge]],
    ],
] = {}

_MAX_SCORED_PARAM_KEYS_PER_SNAPSHOT = 4


def _build_adjacency(
    relations: list[StructuralRelation],
) -> dict[str, list[StructuralRelation]]:
    """Build outgoing adjacency index from current relations."""
    adj: dict[str, list[StructuralRelation]] = {}
    for rel in relations:
        adj.setdefault(rel.source_concept_id, []).append(rel)
    return adj


def _get_cached_adjacency(
    snapshot: StructuralSnapshot,
) -> dict[str, list[StructuralRelation]]:
    """Return cached outgoing adjacency for a snapshot, building it once."""
    snap_id = id(snapshot)
    current = snapshot.current
    current_len = len(current)
    cached = _ADJACENCY_CACHE.get(snap_id)
    if cached is not None and cached[0]() is snapshot and cached[1] == current_len:
        return cached[2]
    adj = _build_adjacency(current)

    def _evict(_ref: weakref.ref[StructuralSnapshot], key: int = snap_id) -> None:
        _ADJACENCY_CACHE.pop(key, None)

    _ADJACENCY_CACHE[snap_id] = (weakref.ref(snapshot, _evict), current_len, adj)
    return adj


def _get_scored_edge_cache(
    snapshot: StructuralSnapshot,
    param_key: tuple[datetime, float, int, int],
) -> dict[int, ScoredEdge]:
    """Return per-(snapshot, scoring-params) lazy ScoredEdge cache."""
    snap_id = id(snapshot)
    current_len = len(snapshot.current)
    entry = _SCORED_EDGE_CACHE.get(snap_id)
    if entry is not None and entry[0]() is snapshot and entry[1] == current_len:
        per_snapshot_scores = entry[2]
    else:
        per_snapshot_scores = {}

        def _evict(_ref: weakref.ref[StructuralSnapshot], key: int = snap_id) -> None:
            _SCORED_EDGE_CACHE.pop(key, None)

        _SCORED_EDGE_CACHE[snap_id] = (
            weakref.ref(snapshot, _evict),
            current_len,
            per_snapshot_scores,
        )

    edge_cache = per_snapshot_scores.get(param_key)
    if edge_cache is None:
        if len(per_snapshot_scores) >= _MAX_SCORED_PARAM_KEYS_PER_SNAPSHOT:
            per_snapshot_scores.clear()
        edge_cache = {}
        per_snapshot_scores[param_key] = edge_cache
    return edge_cache


def build_scored_index(
    snapshot: StructuralSnapshot,
    *,
    now: datetime | None = None,
    half_life_days: float = DEFAULT_FRESHNESS_HALF_LIFE_DAYS,
    diversity_ceiling: int = DEFAULT_DIVERSITY_CEILING,
    volume_ceiling: int = DEFAULT_VOLUME_CEILING,
) -> ScoredPathIndex:
    """Build a pre-indexed, pre-scored adjacency map for repeated path queries."""
    if now is None:
        now = datetime.now(UTC)

    grouped: dict[str, list[ScoredEdge]] = {}
    neg_ln2_over_hl = -_LN2 / half_life_days
    exp = math.exp
    _round = round
    scored_edge_cls = ScoredEdge

    for rel in snapshot.current:
        valid_from = rel.valid_from
        if valid_from is None:
            freshness = DEFAULT_FRESHNESS_UNKNOWN
        else:
            days = (now - valid_from).total_seconds() / 86400.0
            freshness = exp(neg_ln2_over_hl * (days if days > 0.0 else 0.0))

        sup = rel.support_count
        total = sup + rel.contradiction_count
        if total == 0:
            corroboration = 0.0
        else:
            div = rel.source_diversity / diversity_ceiling
            if div > 1.0:
                div = 1.0
            vol = sup / volume_ceiling
            if vol > 1.0:
                vol = 1.0
            corroboration = (sup / total) * div * vol

        se = scored_edge_cls(
            relation=rel,
            freshness_factor=_round(freshness, 4),
            corroboration_factor=_round(corroboration, 4),
            edge_score=_round(rel.confidence * freshness * corroboration, 4),
        )
        src = rel.source_concept_id
        bucket = grouped.get(src)
        if bucket is None:
            grouped[src] = [se]
        else:
            bucket.append(se)

    return ScoredPathIndex(
        adjacency={k: tuple(v) for k, v in grouped.items()},
        now=now,
        half_life_days=half_life_days,
        diversity_ceiling=diversity_ceiling,
        volume_ceiling=volume_ceiling,
    )


def _make_path(
    scored_edges: list[ScoredEdge],
    hop_decay: float,
) -> ScoredPath:
    """Construct a ScoredPath from a sequence of scored edges."""
    hops = len(scored_edges)
    decay = hop_decay ** max(0, hops - 1)

    conf_prod = math.prod(e.relation.confidence for e in scored_edges)
    fresh_prod = math.prod(e.freshness_factor for e in scored_edges)
    corr_prod = math.prod(e.corroboration_factor for e in scored_edges)
    sign = math.prod(e.relation.sign for e in scored_edges)

    composite = math.prod(e.edge_score for e in scored_edges) * decay

    return ScoredPath(
        source_concept_id=scored_edges[0].relation.source_concept_id,
        target_concept_id=scored_edges[-1].relation.target_concept_id,
        hops=hops,
        path_score=round(composite, 4),
        path_sign=sign,
        breakdown=PathScoreBreakdown(
            confidence_product=round(conf_prod, 4),
            freshness_product=round(fresh_prod, 4),
            corroboration_product=round(corr_prod, 4),
            hop_decay=round(decay, 4),
        ),
        edges=list(scored_edges),
        intermediate_concept_id=(scored_edges[0].relation.target_concept_id if hops == 2 else None),
    )


def _make_one_hop_path(se: ScoredEdge) -> ScoredPath:
    """Fast-path constructor for 1-hop ScoredPath."""
    rel = se.relation
    return ScoredPath(
        source_concept_id=rel.source_concept_id,
        target_concept_id=rel.target_concept_id,
        hops=1,
        path_score=round(se.edge_score, 4),
        path_sign=rel.sign,
        breakdown=PathScoreBreakdown(
            confidence_product=round(rel.confidence, 4),
            freshness_product=round(se.freshness_factor, 4),
            corroboration_product=round(se.corroboration_factor, 4),
            hop_decay=1.0,
        ),
        edges=[se],
        intermediate_concept_id=None,
    )


def _make_two_hop_path(
    se1: ScoredEdge,
    se2: ScoredEdge,
    hop_decay: float,
    rounded_decay: float,
    path_score: float,
) -> ScoredPath:
    """Fast-path constructor for 2-hop ScoredPath."""
    rel1 = se1.relation
    rel2 = se2.relation
    return ScoredPath(
        source_concept_id=rel1.source_concept_id,
        target_concept_id=rel2.target_concept_id,
        hops=2,
        path_score=path_score,
        path_sign=rel1.sign * rel2.sign,
        breakdown=PathScoreBreakdown(
            confidence_product=round(rel1.confidence * rel2.confidence, 4),
            freshness_product=round(se1.freshness_factor * se2.freshness_factor, 4),
            corroboration_product=round(se1.corroboration_factor * se2.corroboration_factor, 4),
            hop_decay=rounded_decay,
        ),
        edges=[se1, se2],
        intermediate_concept_id=rel1.target_concept_id,
    )


def score_paths_from(
    snapshot: StructuralSnapshot,
    source_concept_id: str,
    *,
    max_hops: int = 2,
    hop_decay: float = DEFAULT_HOP_DECAY,
    half_life_days: float = DEFAULT_FRESHNESS_HALF_LIFE_DAYS,
    diversity_ceiling: int = DEFAULT_DIVERSITY_CEILING,
    volume_ceiling: int = DEFAULT_VOLUME_CEILING,
    min_path_score: float = DEFAULT_MIN_PATH_SCORE,
    now: datetime | None = None,
    scored_index: ScoredPathIndex | None = None,
) -> list[ScoredPath]:
    """Find and score all 1-hop and 2-hop paths from a source concept.

    Uses the snapshot's current relations to build (or reuse cached) adjacency,
    scores each edge, and constructs paths with composite scores. Paths
    below min_path_score are excluded.

    Args:
        snapshot: Structural state with current relations.
        source_concept_id: Starting concept for path search.
        max_hops: Maximum path length (1 or 2).
        hop_decay: Score decay per additional hop.
        half_life_days: Half-life for freshness exponential decay.
        diversity_ceiling: Max source_diversity for full credit.
        volume_ceiling: Max support_count for full credit.
        min_path_score: Minimum composite score to include a path.
        now: Current time for freshness computation.
        scored_index: Optional pre-built ScoredPathIndex from ``build_scored_index()``.

    Returns:
        List of ScoredPath sorted by path_score descending.
    """
    paths: list[ScoredPath] = []
    _round = round
    rounded_decay = _round(hop_decay, 4)
    scored_path_cls = ScoredPath
    breakdown_cls = PathScoreBreakdown

    if scored_index is not None:
        scored_adj = scored_index.adjacency
        first_hop_scored = scored_adj.get(source_concept_id, ())
        for se1 in first_hop_scored:
            es1 = se1.edge_score
            if es1 >= min_path_score:
                rel1 = se1.relation
                paths.append(
                    scored_path_cls(
                        source_concept_id=rel1.source_concept_id,
                        target_concept_id=rel1.target_concept_id,
                        hops=1,
                        path_score=es1,
                        path_sign=rel1.sign,
                        breakdown=breakdown_cls(
                            confidence_product=_round(rel1.confidence, 4),
                            freshness_product=se1.freshness_factor,
                            corroboration_product=se1.corroboration_factor,
                            hop_decay=1.0,
                        ),
                        edges=[se1],
                        intermediate_concept_id=None,
                    )
                )

        if max_hops >= 2:
            for se1 in first_hop_scored:
                rel1 = se1.relation
                mid = rel1.target_concept_id
                if mid == source_concept_id:
                    continue
                mid_edges = scored_adj.get(mid)
                if not mid_edges:
                    continue
                se1_score_decay = se1.edge_score * hop_decay
                c1 = rel1.confidence
                f1 = se1.freshness_factor
                cr1 = se1.corroboration_factor
                s1 = rel1.sign
                for se2 in mid_edges:
                    rel2 = se2.relation
                    tgt = rel2.target_concept_id
                    if tgt in (source_concept_id, mid):
                        continue
                    path_score = _round(se1_score_decay * se2.edge_score, 4)
                    if path_score >= min_path_score:
                        paths.append(
                            scored_path_cls(
                                source_concept_id=source_concept_id,
                                target_concept_id=tgt,
                                hops=2,
                                path_score=path_score,
                                path_sign=s1 * rel2.sign,
                                breakdown=breakdown_cls(
                                    confidence_product=_round(c1 * rel2.confidence, 4),
                                    freshness_product=_round(f1 * se2.freshness_factor, 4),
                                    corroboration_product=_round(
                                        cr1 * se2.corroboration_factor, 4
                                    ),
                                    hop_decay=rounded_decay,
                                ),
                                edges=[se1, se2],
                                intermediate_concept_id=mid,
                            )
                        )

        paths.sort(key=lambda p: -p.path_score)
        return paths

    if now is None:
        now = datetime.now(UTC)

    adj = _get_cached_adjacency(snapshot)
    outgoing = adj.get(source_concept_id)
    if not outgoing:
        return []

    param_key = (now, half_life_days, diversity_ceiling, volume_ceiling)
    edge_cache = _get_scored_edge_cache(snapshot, param_key)

    def _get_scored(rel: StructuralRelation) -> ScoredEdge:
        rid = id(rel)
        se = edge_cache.get(rid)
        if se is None:
            se = score_edge(
                rel,
                now,
                half_life_days=half_life_days,
                diversity_ceiling=diversity_ceiling,
                volume_ceiling=volume_ceiling,
            )
            edge_cache[rid] = se
        return se

    first_hop: list[tuple[StructuralRelation, ScoredEdge]] = [
        (rel, _get_scored(rel)) for rel in outgoing
    ]

    for _rel, se in first_hop:
        if round(se.edge_score, 4) >= min_path_score:
            paths.append(_make_one_hop_path(se))

    if max_hops >= 2:
        for rel1, se1 in first_hop:
            mid = rel1.target_concept_id
            if mid == source_concept_id:
                continue
            mid_edges = adj.get(mid)
            if not mid_edges:
                continue
            se1_score_decay = se1.edge_score * hop_decay
            for rel2 in mid_edges:
                tgt = rel2.target_concept_id
                if tgt in (source_concept_id, mid):
                    continue
                se2 = _get_scored(rel2)
                path_score = round(se1_score_decay * se2.edge_score, 4)
                if path_score >= min_path_score:
                    paths.append(_make_two_hop_path(se1, se2, hop_decay, rounded_decay, path_score))

    paths.sort(key=lambda p: -p.path_score)
    return paths
