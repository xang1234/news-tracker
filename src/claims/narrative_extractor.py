"""Narrative claim extractor — converts document events and entity
co-occurrences into evidence claims.

This is the missing LANE_NARRATIVE claim producer.  It reads documents
that already have ``events_extracted`` and ``entities_mentioned``
populated by the preprocessing pipeline and converts them into
``EvidenceClaim`` objects that feed into the assertion layer.

Two extraction paths:

1. **Event → Claim**: Each extracted event (SVO triplet from
   ``PatternExtractor``) becomes one claim whose predicate is derived
   from the event type.

2. **Entity co-occurrence → Claim**: When two COMPANY entities appear
   near each other alongside a supply-chain verb, a lower-confidence
   relationship claim is emitted.

All claims use deterministic keys (``make_claim_key``) so re-processing
the same document is idempotent.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from src.claims.numeric import infer_metric, infer_modality, parse_quantity
from src.claims.schemas import EvidenceClaim, make_claim_id, make_claim_key
from src.contracts.intelligence.lanes import LANE_NARRATIVE
from src.event_extraction.normalizer import TimeNormalizer

logger = logging.getLogger(__name__)

# Stateless normalizer reused across extractions for period derivation.
_TIME_NORMALIZER = TimeNormalizer()

# -- Event type → predicate mapping ----------------------------------------

EVENT_TYPE_TO_PREDICATE: dict[str, str] = {
    "capacity_expansion": "expands_capacity",
    "capacity_constraint": "constrains_capacity",
    "product_launch": "launches_product",
    "product_delay": "delays_product",
    "price_change": "changes_pricing",
    "guidance_change": "revises_guidance",
}

# -- Co-occurrence verb patterns -------------------------------------------

_SUPPLY_VERBS = re.compile(
    r"\b(?:suppl(?:y|ies|ied|ying)|provid(?:e|es|ed|ing)|manufactur(?:e|es|ed|ing)|"
    r"fabricat(?:e|es|ed|ing)|produc(?:e|es|ed|ing))\b",
    re.IGNORECASE,
)
_CUSTOMER_VERBS = re.compile(
    r"\b(?:us(?:e|es|ed|ing)|adopt(?:s|ed|ing)?|purchas(?:e|es|ed|ing)|"
    r"bu(?:y|ys|ying|ought)|order(?:s|ed|ing)?|sourc(?:e|es|ed|ing))\b",
    re.IGNORECASE,
)
_COMPETE_VERBS = re.compile(
    r"\b(?:compet(?:e|es|ed|ing)|rival(?:s|ed|ing)?|challeng(?:e|es|ed|ing)|"
    r"undercut(?:s|ting)?|displac(?:e|es|ed|ing))\b",
    re.IGNORECASE,
)
_PARTNER_VERBS = re.compile(
    r"\b(?:partner(?:s|ed|ing)?|collaborat(?:e|es|ed|ing)|"
    r"joint(?:ly)?|co-develop(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)

_VERB_TO_PREDICATE: list[tuple[re.Pattern[str], str]] = [
    (_SUPPLY_VERBS, "supplies_to"),
    (_CUSTOMER_VERBS, "customer_of"),
    (_COMPETE_VERBS, "competes_with"),
    (_PARTNER_VERBS, "depends_on"),
]

# The narrative lane's predicate vocabulary — the union of event-derived and
# co-occurrence predicates above. Exposed as the single source of truth so the
# LLM extraction pass (7th.2) constrains itself to the same vocabulary the rule
# extractor uses, keeping claim_keys (hence the ON CONFLICT dedup) comparable.
NARRATIVE_PREDICATES: frozenset[str] = frozenset(EVENT_TYPE_TO_PREDICATE.values()) | {
    predicate for _, predicate in _VERB_TO_PREDICATE
}

# Maximum character window for co-occurrence detection
_COOCCURRENCE_WINDOW = 300


def extract_claims_from_events(
    doc_id: str,
    events: list[dict[str, Any]],
    *,
    run_id: str | None = None,
    published_at: Any | None = None,
) -> list[EvidenceClaim]:
    """Convert extracted events into evidence claims.

    Each event with an ``actor`` becomes one claim.  The predicate is
    derived from the event type via ``EVENT_TYPE_TO_PREDICATE``.

    Args:
        doc_id: Source document ID.
        events: List of event dicts (as stored in ``events_extracted`` JSONB).
        run_id: Optional lane run identifier.
        published_at: Document publication timestamp.

    Returns:
        List of ``EvidenceClaim`` objects (may be empty).
    """
    claims: list[EvidenceClaim] = []

    for event in events:
        actor = (event.get("actor") or "").strip()
        if not actor:
            continue

        event_type = event.get("event_type", "")
        predicate = EVENT_TYPE_TO_PREDICATE.get(event_type)
        if predicate is None:
            continue

        object_text = (event.get("object") or "").strip() or None
        confidence = float(event.get("confidence") or 0.7)
        span_start = event.get("span_start")
        span_end = event.get("span_end")

        # Promote the captured quantity/time reference to typed numeric fields
        # so the fact is stored as first-class, comparable data on the claim.
        action = event.get("action")
        parsed = parse_quantity(event.get("quantity"))
        value = parsed.value if parsed else None
        unit = parsed.unit if parsed else None
        metric = infer_metric(event_type, action=action, unit=unit)
        time_ref = event.get("time_ref")
        period = _TIME_NORMALIZER.normalize(time_ref) if time_ref else None
        modality = infer_modality(action, event_type=event_type)

        claim_key = make_claim_key(
            LANE_NARRATIVE,
            doc_id,
            actor,
            predicate,
            object_text,
        )
        claim_id = make_claim_id(claim_key)

        claims.append(
            EvidenceClaim(
                claim_id=claim_id,
                claim_key=claim_key,
                lane=LANE_NARRATIVE,
                run_id=run_id,
                source_id=doc_id,
                source_type="document",
                source_span_start=span_start,
                source_span_end=span_end,
                source_text=action,
                subject_text=actor,
                predicate=predicate,
                object_text=object_text,
                confidence=confidence,
                extraction_method="rule",
                metric=metric,
                numeric_value=value,
                unit=unit,
                period=period,
                modality=modality,
                source_published_at=published_at,
                metadata={
                    "event_type": event_type,
                    "tickers": event.get("tickers", []),
                    "time_ref": event.get("time_ref"),
                    "quantity": event.get("quantity"),
                },
            )
        )

    return claims


def extract_claims_from_cooccurrence(
    doc_id: str,
    entities: list[dict[str, Any]],
    content: str,
    *,
    run_id: str | None = None,
    published_at: Any | None = None,
) -> list[EvidenceClaim]:
    """Infer relationship claims from entity co-occurrence.

    When two COMPANY (or TICKER) entities appear within a text window
    that also contains a supply-chain verb, emit a lower-confidence
    relationship claim.

    Args:
        doc_id: Source document ID.
        entities: List of entity dicts from ``entities_mentioned``.
        content: Full document text for verb scanning.
        run_id: Optional lane run identifier.
        published_at: Document publication timestamp.

    Returns:
        List of ``EvidenceClaim`` objects (may be empty).
    """
    # Collect company/ticker entities with their text positions
    company_entities: list[tuple[str, int]] = []
    for ent in entities:
        ent_type = (ent.get("type") or ent.get("entity_type") or "").upper()
        if ent_type not in ("COMPANY", "TICKER", "ORG"):
            continue
        text = (ent.get("text") or ent.get("name") or "").strip()
        if not text:
            continue
        start = ent.get("start", 0) or 0
        company_entities.append((text, start))

    n = len(company_entities)
    if n < 2:
        return []

    # Entity pairs within the window, found from a position sort instead of
    # testing all n^2 pairs, then visited in list order (i < j): the first
    # pair to claim a (pair, predicate) decides the claim's text and span.
    by_pos = sorted(range(n), key=lambda k: company_entities[k][1])
    close_pairs: list[tuple[int, int]] = []
    for a, i in enumerate(by_pos):
        pos_i = company_entities[i][1]
        for j in by_pos[a + 1 :]:
            if company_entities[j][1] - pos_i > _COOCCURRENCE_WINDOW:
                break
            close_pairs.append((i, j) if i < j else (j, i))
    close_pairs.sort()

    lowered = [text.lower() for text, _ in company_entities]
    # window_start -> (window_end, window_text, predicates whose verbs it contains)
    windows: dict[int, tuple[int, str, list[str]]] = {}

    claims: list[EvidenceClaim] = []
    seen_pairs: set[tuple[str, str, str]] = set()

    for i, j in close_pairs:
        (entity_a, pos_a), (entity_b, pos_b) = company_entities[i], company_entities[j]
        low_a, low_b = lowered[i], lowered[j]
        if low_a == low_b:
            continue

        # Extract text window covering both entities and surrounding context.
        # Extends to the full co-occurrence window so verbs appearing just
        # after the later entity are still captured.
        window_start = min(pos_a, pos_b)
        window = windows.get(window_start)
        if window is None:
            window_end = min(window_start + _COOCCURRENCE_WINDOW, len(content))
            window_text = content[window_start:window_end]
            # Scan for supply-chain verbs
            predicates = [
                pred for pattern, pred in _VERB_TO_PREDICATE if pattern.search(window_text)
            ]
            window = windows[window_start] = (window_end, window_text, predicates)
        window_end, window_text, predicates = window

        for predicate in predicates:
            # Normalize order so (A,B) and (B,A) are treated as the same pair
            pair_key = (min(low_a, low_b), max(low_a, low_b), predicate)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            claim_key = make_claim_key(
                LANE_NARRATIVE,
                doc_id,
                entity_a,
                predicate,
                entity_b,
            )
            claim_id = make_claim_id(claim_key)

            claims.append(
                EvidenceClaim(
                    claim_id=claim_id,
                    claim_key=claim_key,
                    lane=LANE_NARRATIVE,
                    run_id=run_id,
                    source_id=doc_id,
                    source_type="document",
                    source_span_start=window_start,
                    source_span_end=window_end,
                    source_text=window_text[:200],
                    subject_text=entity_a,
                    predicate=predicate,
                    object_text=entity_b,
                    confidence=0.45,
                    extraction_method="rule",
                    source_published_at=published_at,
                    metadata={"detection": "cooccurrence"},
                )
            )
            break  # one predicate per entity pair

    return claims


def extract_claims_from_document(
    doc_id: str,
    events: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    content: str,
    *,
    run_id: str | None = None,
    published_at: Any | None = None,
) -> list[EvidenceClaim]:
    """Extract all narrative claims from a single document.

    Combines event-based and co-occurrence-based extraction.

    Args:
        doc_id: Source document ID.
        events: ``events_extracted`` JSONB list.
        entities: ``entities_mentioned`` JSONB list.
        content: Full document text.
        run_id: Optional lane run identifier.
        published_at: Document publication timestamp.

    Returns:
        Combined list of claims (deduplicated by claim_key).
    """
    event_claims = extract_claims_from_events(
        doc_id,
        events,
        run_id=run_id,
        published_at=published_at,
    )
    cooccurrence_claims = extract_claims_from_cooccurrence(
        doc_id,
        entities,
        content,
        run_id=run_id,
        published_at=published_at,
    )

    # Deduplicate by claim_key (event claims take priority)
    seen_keys: set[str] = set()
    combined: list[EvidenceClaim] = []

    for claim in event_claims:
        if claim.claim_key not in seen_keys:
            seen_keys.add(claim.claim_key)
            combined.append(claim)

    for claim in cooccurrence_claims:
        if claim.claim_key not in seen_keys:
            seen_keys.add(claim.claim_key)
            combined.append(claim)

    return combined
