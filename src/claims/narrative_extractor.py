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

import bisect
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

# Single-pass combined verb regex (patterns are mutually disjoint) so each
# co-occurrence window union is scanned once instead of four times.
_COMBINED_COOCCURRENCE_VERBS = re.compile(
    r"\b(?:"
    r"(?P<supplies_to>suppl(?:y|ies|ied|ying)|provid(?:e|es|ed|ing)|manufactur(?:e|es|ed|ing)|fabricat(?:e|es|ed|ing)|produc(?:e|es|ed|ing))|"
    r"(?P<customer_of>us(?:e|es|ed|ing)|adopt(?:s|ed|ing)?|purchas(?:e|es|ed|ing)|bu(?:y|ys|ying|ought)|order(?:s|ed|ing)?|sourc(?:e|es|ed|ing))|"
    r"(?P<competes_with>compet(?:e|es|ed|ing)|rival(?:s|ed|ing)?|challeng(?:e|es|ed|ing)|undercut(?:s|ting)?|displac(?:e|es|ed|ing))|"
    r"(?P<depends_on>partner(?:s|ed|ing)?|collaborat(?:e|es|ed|ing)|joint(?:ly)?|co-develop(?:s|ed|ing)?)"
    r")\b",
    re.IGNORECASE,
)

# Max length of any single co-occurrence verb (e.g. "manufacturing" = 13 chars)
_MAX_VERB_LEN = 16
_WORD_CHAR_RE = re.compile(r"\w")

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
    # Collect company/ticker entities with their text positions and original order
    company_entities: list[tuple[int, int, str, str]] = []
    for orig_idx, ent in enumerate(entities):
        ent_type = (ent.get("type") or ent.get("entity_type") or "").upper()
        if ent_type not in ("COMPANY", "TICKER", "ORG"):
            continue
        text = (ent.get("text") or ent.get("name") or "").strip()
        if not text:
            continue
        start = ent.get("start", 0) or 0
        company_entities.append((start, orig_idx, text, text.lower()))

    n = len(company_entities)
    if n < 2:
        return []

    # Sort by start position (stable on orig_idx) so inner loop breaks at > _COOCCURRENCE_WINDOW
    company_entities.sort(key=lambda item: (item[0], item[1]))

    clen = len(content)

    # Build merged windows covering all entities that have at least one neighbor within 300 chars
    merged_windows: list[tuple[int, int]] = []
    for i in range(n - 1):
        pos_a = company_entities[i][0]
        if company_entities[i + 1][0] - pos_a > _COOCCURRENCE_WINDOW:
            continue
        w_start = max(0, pos_a)
        w_end = min(pos_a + _COOCCURRENCE_WINDOW, clen)
        if w_start >= w_end:
            continue
        if merged_windows and w_start <= merged_windows[-1][1]:
            if w_end > merged_windows[-1][1]:
                merged_windows[-1] = (merged_windows[-1][0], w_end)
        else:
            merged_windows.append((w_start, w_end))

    if not merged_windows:
        return []

    # Pre-scan verbs once across the merged entity windows
    verb_starts_by_pred: dict[str, list[int]] = {pred: [] for _, pred in _VERB_TO_PREDICATE}
    verb_ends_by_pred: dict[str, list[int]] = {pred: [] for _, pred in _VERB_TO_PREDICATE}
    for w_start, w_end in merged_windows:
        for match in _COMBINED_COOCCURRENCE_VERBS.finditer(content, w_start, w_end):
            pred = match.lastgroup
            if pred is not None:
                verb_starts_by_pred[pred].append(match.start())
                verb_ends_by_pred[pred].append(match.end())

    verb_index: list[tuple[re.Pattern[str], str, list[int], list[int]]] = [
        (pattern, pred, verb_starts_by_pred[pred], verb_ends_by_pred[pred])
        for pattern, pred in _VERB_TO_PREDICATE
    ]

    claims: list[EvidenceClaim] = []
    seen_pairs: set[tuple[str, str, str]] = set()

    for i in range(n - 1):
        pos_a, orig_a, entity_a, low_a = company_entities[i]
        if company_entities[i + 1][0] - pos_a > _COOCCURRENCE_WINDOW:
            continue

        # Since entities are sorted by start, min(pos_a, pos_b) == pos_a for every j > i,
        # so the window [pos_a, window_end) and its matching predicates are identical for all j.
        window_start = pos_a
        window_end = min(pos_a + _COOCCURRENCE_WINDOW, clen)

        # Check mid-word boundary slices only when window_start or window_end splits a \w token
        # (preserves 100% parity with baseline's content[window_start:window_end] slicing).
        start_slice = (
            content[window_start : min(window_start + _MAX_VERB_LEN, window_end)]
            if window_start > 0
            and window_start < clen
            and _WORD_CHAR_RE.match(content[window_start - 1]) is not None
            and _WORD_CHAR_RE.match(content[window_start]) is not None
            else None
        )
        end_slice = (
            content[max(window_start, window_end - _MAX_VERB_LEN) : window_end]
            if 0 < window_end < clen
            and _WORD_CHAR_RE.match(content[window_end - 1]) is not None
            and _WORD_CHAR_RE.match(content[window_end]) is not None
            else None
        )

        matched_predicates: list[str] = []
        for pattern, predicate, v_starts, v_ends in verb_index:
            has_verb = False
            if v_starts:
                idx = bisect.bisect_left(v_starts, window_start)
                if idx < len(v_starts) and v_starts[idx] < window_end and v_ends[idx] <= window_end:
                    has_verb = True
            if not has_verb and start_slice is not None and pattern.search(start_slice) is not None:
                has_verb = True
            if not has_verb and end_slice is not None and pattern.search(end_slice) is not None:
                has_verb = True
            if has_verb:
                matched_predicates.append(predicate)

        if not matched_predicates:
            continue

        source_snippet = content[window_start : min(window_start + 200, window_end)]

        for j in range(i + 1, n):
            pos_b, orig_b, entity_b, low_b = company_entities[j]
            if pos_b - pos_a > _COOCCURRENCE_WINDOW:
                break
            if low_a == low_b:
                continue

            sub_text, obj_text = (
                (entity_a, entity_b) if orig_a < orig_b else (entity_b, entity_a)
            )
            pair_lo, pair_hi = (low_a, low_b) if low_a < low_b else (low_b, low_a)

            for predicate in matched_predicates:
                pair_key = (pair_lo, pair_hi, predicate)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                claim_key = make_claim_key(
                    LANE_NARRATIVE,
                    doc_id,
                    sub_text,
                    predicate,
                    obj_text,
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
                        source_text=source_snippet,
                        subject_text=sub_text,
                        predicate=predicate,
                        object_text=obj_text,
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
