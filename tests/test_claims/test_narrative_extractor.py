"""Tests for the narrative claim extractor.

Validates event→claim conversion, co-occurrence extraction, and
deduplication via claim_key.
"""

from __future__ import annotations

import pytest

from src.claims.narrative_extractor import (
    EVENT_TYPE_TO_PREDICATE,
    extract_claims_from_cooccurrence,
    extract_claims_from_document,
    extract_claims_from_events,
)
from src.contracts.intelligence.lanes import LANE_NARRATIVE


class TestNumericFieldExtraction:
    """Events carrying quantities populate typed numeric fields on claims."""

    def test_guidance_quantity_populates_typed_fields(self) -> None:
        events = [
            {
                "event_type": "guidance_change",
                "actor": "TSMC",
                "action": "raised guidance",
                "object": "capex",
                "confidence": 0.9,
                "quantity": "$42 billion",
                "time_ref": "Q3 2026",
            }
        ]
        claim = extract_claims_from_events("doc_1", events)[0]
        assert claim.metric == "guidance"
        assert claim.numeric_value == pytest.approx(42e9)
        assert claim.unit == "USD"
        assert claim.period == "2026-Q3"
        assert claim.modality == "guided"

    def test_investment_quantity_is_capex(self) -> None:
        events = [
            {
                "event_type": "capacity_expansion",
                "actor": "Intel",
                "action": "invests",
                "object": "Arizona fab",
                "quantity": "$20 billion",
                "time_ref": "2026",
            }
        ]
        claim = extract_claims_from_events("doc_2", events)[0]
        assert claim.metric == "capex"
        assert claim.numeric_value == pytest.approx(20e9)
        assert claim.unit == "USD"
        assert claim.period == "2026"

    def test_non_numeric_event_has_no_value(self) -> None:
        events = [
            {
                "event_type": "product_launch",
                "actor": "NVIDIA",
                "action": "launched",
                "object": "H200",
            }
        ]
        claim = extract_claims_from_events("doc_3", events)[0]
        assert claim.numeric_value is None
        assert claim.unit is None
        # Metric label still derived from the event type.
        assert claim.metric == "product_timing"

    def test_backward_compatible_metadata_retained(self) -> None:
        events = [
            {
                "event_type": "guidance_change",
                "actor": "TSMC",
                "action": "raised guidance",
                "object": "capex",
                "quantity": "$42 billion",
                "time_ref": "Q3 2026",
            }
        ]
        claim = extract_claims_from_events("doc_1", events)[0]
        # The raw quantity stays in metadata for audit/back-compat.
        assert claim.metadata["quantity"] == "$42 billion"


# -- Event → Claim tests -----------------------------------------------------


class TestExtractClaimsFromEvents:
    def test_basic_event_extraction(self):
        events = [
            {
                "event_type": "capacity_expansion",
                "actor": "TSMC",
                "action": "is expanding",
                "object": "3nm fab capacity",
                "confidence": 0.85,
                "span_start": 10,
                "span_end": 50,
                "tickers": ["TSM"],
            },
        ]

        claims = extract_claims_from_events("doc_123", events)

        assert len(claims) == 1
        claim = claims[0]
        assert claim.lane == LANE_NARRATIVE
        assert claim.source_id == "doc_123"
        assert claim.subject_text == "TSMC"
        assert claim.predicate == "expands_capacity"
        assert claim.object_text == "3nm fab capacity"
        assert claim.confidence == 0.85
        assert claim.extraction_method == "rule"
        assert claim.metadata["event_type"] == "capacity_expansion"
        assert claim.metadata["tickers"] == ["TSM"]

    def test_all_event_types_mapped(self):
        for event_type, predicate in EVENT_TYPE_TO_PREDICATE.items():
            events = [
                {
                    "event_type": event_type,
                    "actor": "Intel",
                    "action": "does something",
                    "object": "thing",
                    "confidence": 0.7,
                    "span_start": 0,
                    "span_end": 10,
                },
            ]
            claims = extract_claims_from_events("doc_1", events)
            assert len(claims) == 1
            assert claims[0].predicate == predicate

    def test_skips_event_without_actor(self):
        events = [
            {
                "event_type": "capacity_expansion",
                "actor": "",
                "action": "expanding",
                "object": "capacity",
                "confidence": 0.8,
                "span_start": 0,
                "span_end": 10,
            },
        ]
        claims = extract_claims_from_events("doc_1", events)
        assert len(claims) == 0

    def test_skips_unknown_event_type(self):
        events = [
            {
                "event_type": "unknown_type",
                "actor": "TSMC",
                "action": "does",
                "object": "thing",
                "confidence": 0.7,
                "span_start": 0,
                "span_end": 10,
            },
        ]
        claims = extract_claims_from_events("doc_1", events)
        assert len(claims) == 0

    def test_deterministic_claim_key(self):
        events = [
            {
                "event_type": "product_launch",
                "actor": "NVIDIA",
                "action": "launches",
                "object": "H200",
                "confidence": 0.9,
                "span_start": 0,
                "span_end": 10,
            },
        ]
        claims_1 = extract_claims_from_events("doc_1", events)
        claims_2 = extract_claims_from_events("doc_1", events)
        assert claims_1[0].claim_key == claims_2[0].claim_key

    def test_multiple_events(self):
        events = [
            {
                "event_type": "capacity_expansion",
                "actor": "TSMC",
                "action": "expands",
                "object": "3nm",
                "confidence": 0.8,
                "span_start": 0,
                "span_end": 10,
            },
            {
                "event_type": "product_launch",
                "actor": "NVIDIA",
                "action": "launches",
                "object": "H200",
                "confidence": 0.9,
                "span_start": 50,
                "span_end": 80,
            },
        ]
        claims = extract_claims_from_events("doc_1", events)
        assert len(claims) == 2
        assert claims[0].subject_text == "TSMC"
        assert claims[1].subject_text == "NVIDIA"


# -- Co-occurrence → Claim tests ----------------------------------------------


class TestExtractClaimsFromCooccurrence:
    def test_supply_verb_detection(self):
        entities = [
            {"type": "COMPANY", "text": "TSMC", "start": 0},
            {"type": "COMPANY", "text": "NVIDIA", "start": 30},
        ]
        content = "TSMC supplies advanced chips to NVIDIA for AI training."

        claims = extract_claims_from_cooccurrence("doc_1", entities, content)

        assert len(claims) == 1
        assert claims[0].subject_text == "TSMC"
        assert claims[0].predicate == "supplies_to"
        assert claims[0].object_text == "NVIDIA"
        assert claims[0].confidence == 0.45
        assert claims[0].metadata["detection"] == "cooccurrence"

    def test_compete_verb_detection(self):
        entities = [
            {"type": "COMPANY", "text": "AMD", "start": 0},
            {"type": "COMPANY", "text": "Intel", "start": 30},
        ]
        content = "AMD competes aggressively with Intel in the server market."

        claims = extract_claims_from_cooccurrence("doc_1", entities, content)

        assert len(claims) == 1
        assert claims[0].predicate == "competes_with"

    def test_no_verb_no_claim(self):
        entities = [
            {"type": "COMPANY", "text": "Apple", "start": 0},
            {"type": "COMPANY", "text": "Google", "start": 20},
        ]
        content = "Apple and Google were mentioned."

        claims = extract_claims_from_cooccurrence("doc_1", entities, content)
        assert len(claims) == 0

    def test_too_far_apart(self):
        entities = [
            {"type": "COMPANY", "text": "TSMC", "start": 0},
            {"type": "COMPANY", "text": "NVIDIA", "start": 500},
        ]
        content = "TSMC " + "x" * 480 + " supplies NVIDIA"

        claims = extract_claims_from_cooccurrence("doc_1", entities, content)
        assert len(claims) == 0

    def test_same_entity_skipped(self):
        entities = [
            {"type": "COMPANY", "text": "TSMC", "start": 0},
            {"type": "COMPANY", "text": "TSMC", "start": 30},
        ]
        content = "TSMC supplies chips, and TSMC expands capacity."

        claims = extract_claims_from_cooccurrence("doc_1", entities, content)
        assert len(claims) == 0

    def test_single_entity_returns_empty(self):
        entities = [
            {"type": "COMPANY", "text": "TSMC", "start": 0},
        ]
        claims = extract_claims_from_cooccurrence("doc_1", entities, "TSMC supplies chips.")
        assert len(claims) == 0

    def test_non_company_entities_skipped(self):
        entities = [
            {"type": "TECHNOLOGY", "text": "EUV", "start": 0},
            {"type": "PRODUCT", "text": "H200", "start": 30},
        ]
        content = "EUV supplies advanced H200 chips."
        claims = extract_claims_from_cooccurrence("doc_1", entities, content)
        assert len(claims) == 0


# -- Combined extraction tests ------------------------------------------------


class TestExtractClaimsFromDocument:
    def test_combines_event_and_cooccurrence(self):
        events = [
            {
                "event_type": "capacity_expansion",
                "actor": "TSMC",
                "action": "expands",
                "object": "capacity",
                "confidence": 0.8,
                "span_start": 0,
                "span_end": 30,
            },
        ]
        content = "TSMC expands capacity. AMD competes with Intel in CPUs."
        # Entity positions match their actual offset in content
        amd_pos = content.index("AMD")
        intel_pos = content.index("Intel")
        entities = [
            {"type": "COMPANY", "text": "AMD", "start": amd_pos},
            {"type": "COMPANY", "text": "Intel", "start": intel_pos},
        ]

        claims = extract_claims_from_document(
            "doc_1",
            events,
            entities,
            content,
        )

        # 1 event claim + 1 co-occurrence claim
        assert len(claims) == 2
        predicates = {c.predicate for c in claims}
        assert "expands_capacity" in predicates
        assert "competes_with" in predicates

    def test_deduplication_by_claim_key(self):
        # Same actor/predicate from both event and co-occurrence
        events = [
            {
                "event_type": "capacity_expansion",
                "actor": "TSMC",
                "action": "expands",
                "object": "capacity",
                "confidence": 0.8,
                "span_start": 0,
                "span_end": 30,
            },
        ]
        claims = extract_claims_from_document("doc_1", events, [], "text")
        keys = [c.claim_key for c in claims]
        assert len(keys) == len(set(keys)), "Duplicate claim keys"

    def test_empty_inputs(self):
        claims = extract_claims_from_document("doc_1", [], [], "some text")
        assert len(claims) == 0


class TestCooccurrenceSlidingWindowRegression:
    """Regression tests for sliding-window + bisect co-occurrence extraction."""

    def test_unsorted_entities_preserve_subject_object_order(self):
        """Unsorted entity inputs keep original subject/object ordering."""
        content = "TSMC supplies advanced 3nm wafers to NVIDIA for AI GPUs."
        entities = [
            {"type": "COMPANY", "text": "NVIDIA", "start": content.index("NVIDIA")},
            {"type": "COMPANY", "text": "TSMC", "start": content.index("TSMC")},
        ]
        claims = extract_claims_from_cooccurrence("doc_unsorted", entities, content)
        assert len(claims) == 1
        assert claims[0].subject_text == "NVIDIA"
        assert claims[0].object_text == "TSMC"
        assert claims[0].predicate == "supplies_to"

    def test_50kb_document_with_500_entities(self):
        """Sliding-window co-occurrence handles 50KB docs with 500 entities accurately."""
        chunk = (
            "TSMC supplies leading-edge 2nm wafers to NVIDIA while AMD competes with Intel "
            "and Broadcom partners with Micron on custom HBM packaging solutions. "
        )
        content = chunk * 360  # >50KB
        entities = [
            {"type": "COMPANY", "text": f"Company{i % 40}", "start": i * 95, "end": i * 95 + 9}
            for i in range(500)
        ]
        claims = extract_claims_from_cooccurrence("doc_50kb", entities, content)
        assert len(claims) > 0
        # Verify every claim's span obeys the 300-char co-occurrence window
        for claim in claims:
            assert 0 <= claim.source_span_start < claim.source_span_end <= len(content)
            assert claim.source_span_end - claim.source_span_start <= 300


def _reference_cooccurrence(entities, content):
    """origin/main's O(n^2) co-occurrence loop: the behaviour the fast path must keep."""
    from src.claims.narrative_extractor import _COOCCURRENCE_WINDOW, _VERB_TO_PREDICATE

    company = []
    for ent in entities:
        ent_type = (ent.get("type") or ent.get("entity_type") or "").upper()
        text = (ent.get("text") or ent.get("name") or "").strip()
        if ent_type in ("COMPANY", "TICKER", "ORG") and text:
            company.append((text, ent.get("start", 0) or 0))
    out, seen = [], set()
    for i, (a, pos_a) in enumerate(company):
        for b, pos_b in company[i + 1 :]:
            if a.lower() == b.lower() or abs(pos_a - pos_b) > _COOCCURRENCE_WINDOW:
                continue
            ws = min(pos_a, pos_b)
            we = min(ws + _COOCCURRENCE_WINDOW, len(content))
            window = content[ws:we]
            for pattern, predicate in _VERB_TO_PREDICATE:
                if not pattern.search(window):
                    continue
                key = (min(a.lower(), b.lower()), max(a.lower(), b.lower()), predicate)
                if key in seen:
                    continue
                seen.add(key)
                out.append((a, predicate, b, ws, we, window[:200]))
                break
    return out


class TestCooccurrenceMatchesMain:
    """The windowed pair search must emit exactly what main's n^2 scan emitted."""

    def test_randomized_corpus(self):
        import random

        rng = random.Random(1234)
        names = ["TSMC", "tsmc", "Nvidia", "NVIDIA", "AMD", "Intel", "Micron", "ASML", "Apple"]
        filler = [
            "supplies",
            "uses",
            "competes with",
            "partnered with",
            "refuses",
            "outsources",
            "abuses",
            "supplying",
            "and",
            "the",
            "quarter",
            "   ",
            "\n",
            "co-developed",
        ]
        for _ in range(300):
            words = [rng.choice(names + filler) for _ in range(rng.randint(5, 400))]
            content = " ".join(words)
            entities = []
            for _ in range(rng.randint(0, 60)):
                name = rng.choice(names)
                start = rng.choice(
                    [content.find(name), rng.randint(0, max(0, len(content) - 1)), 0, None]
                )
                entities.append(
                    {
                        "type": rng.choice(["COMPANY", "ORG", "TICKER", "PERSON"]),
                        "text": name,
                        "start": start,
                    }
                )
            rng.shuffle(entities)

            claims = extract_claims_from_cooccurrence("doc", entities, content)
            got = [
                (
                    c.subject_text,
                    c.predicate,
                    c.object_text,
                    c.source_span_start,
                    c.source_span_end,
                    c.source_text,
                )
                for c in claims
            ]
            assert got == _reference_cooccurrence(entities, content)

    def test_same_pair_in_two_windows_keeps_main_first_pair(self):
        """Unsorted input: the claim comes from the first pair in list order, as on main."""
        late = 1000
        content = "Nvidia uses TSMC." + " " * (late - 17) + "NVIDIA uses tsmc."
        entities = [
            {"type": "COMPANY", "text": "NVIDIA", "start": late},
            {"type": "COMPANY", "text": "tsmc", "start": late + 12},
            {"type": "COMPANY", "text": "Nvidia", "start": 0},
            {"type": "COMPANY", "text": "TSMC", "start": 12},
        ]
        claims = extract_claims_from_cooccurrence("doc", entities, content)
        assert [(c.subject_text, c.object_text, c.source_span_start) for c in claims] == [
            ("NVIDIA", "tsmc", late)
        ]
