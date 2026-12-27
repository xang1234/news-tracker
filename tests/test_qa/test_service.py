"""Tests for CitedQAService orchestration.

Fakes retrieval + the LLM seam to exercise: retrieve -> sufficiency gate ->
LLM (guarded) -> validate citations -> wrap; and every fallback (insufficient
grounding refusal, breaker-open/no-key templated low-confidence). No model, no DB.
"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

from src.claims.schemas import EvidenceClaim, make_claim_key
from src.qa.config import QAConfig
from src.qa.schemas import (
    CONFIDENCE_HIGH,
    CONFIDENCE_INSUFFICIENT,
    CONFIDENCE_LOW,
    CitedAnswer,
)
from src.qa.service import CitedQAService
from src.retrieval.schemas import RetrievedClaim


def _claim(claim_id: str) -> EvidenceClaim:
    key = make_claim_key("narrative", claim_id, "SK Hynix", "supplies_to", "NVIDIA")
    return EvidenceClaim(
        claim_id=claim_id,
        claim_key=key,
        lane="narrative",
        source_id=claim_id,
        predicate="supplies_to",
        subject_text="SK Hynix",
        object_text="NVIDIA",
        contract_version="v1",
    )


class _FakeRetrieval:
    def __init__(self, scored: list[tuple[str, float]]) -> None:
        self._scored = scored
        self.last_filter: Any = None
        self.last_limit: int | None = None

    async def retrieve(self, query, *, limit=None, filters=None):
        self.last_filter = filters
        self.last_limit = limit
        return [RetrievedClaim(claim=_claim(cid), score=score) for cid, score in self._scored]


class _FakeScoringConfig:
    openai_model = "gpt-4o-mini"
    openai_api_key = "sk-test"
    llm_timeout = 30.0
    circuit_failure_threshold = 5
    circuit_recovery_timeout = 60.0
    interactive_llm_deadline: float | None = None


class _FakeLLM:
    """Stand-in for JsonLLMClient: a sync responder behind the async seam."""

    def __init__(self, responder, *, api_key: bool, model: str = "gpt-4o-mini") -> None:
        self._responder = responder
        self._api_key = api_key
        self.model = model

    @property
    def has_api_key(self) -> bool:
        return self._api_key

    def forget(self, prompt: str) -> None:
        pass

    async def complete_json(self, prompt: str) -> Any:
        return self._responder(prompt)


def _service(*, retrieval, config=None, llm=None, api_key="sk-test") -> CitedQAService:
    responder = llm if llm is not None else (lambda prompt: None)
    return CitedQAService(
        retrieval_service=retrieval,
        scoring_config=_FakeScoringConfig(),
        config=config or QAConfig(),
        llm=_FakeLLM(responder, api_key=api_key is not None),
    )


class TestSufficiencyGate:
    async def test_no_claims_is_insufficient(self) -> None:
        svc = _service(retrieval=_FakeRetrieval([]))
        ans = await svc.answer("what is the latest on HBM?")
        assert isinstance(ans, CitedAnswer)
        assert ans.confidence == CONFIDENCE_INSUFFICIENT
        assert ans.segments == []
        assert ans.is_grounded is False

    async def test_weak_top_score_is_insufficient(self) -> None:
        # Top similarity below min_grounding_score → refuse even though claims exist.
        svc = _service(
            retrieval=_FakeRetrieval([("claim_a", 0.20), ("claim_b", 0.10)]),
            config=QAConfig(min_grounding_score=0.35),
            llm=lambda p: {"segments": [{"text": "x", "claim_ids": ["claim_a"]}]},
        )
        ans = await svc.answer("q")
        assert ans.confidence == CONFIDENCE_INSUFFICIENT
        assert ans.segments == []


class TestAnswer:
    async def test_llm_path_high_confidence(self) -> None:
        svc = _service(
            retrieval=_FakeRetrieval([("claim_a", 0.9), ("claim_b", 0.8)]),
            llm=lambda p: {
                "segments": [{"text": "SK Hynix supplies NVIDIA.", "claim_ids": ["claim_a"]}]
            },
        )
        ans = await svc.answer("who supplies HBM to NVIDIA?")
        assert ans.confidence == CONFIDENCE_HIGH
        assert ans.generated_by == "llm"
        assert ans.claim_count == 2
        assert ans.segments[0].claim_ids == ["claim_a"]

    async def test_no_theme_filter_corpus_wide(self) -> None:
        retrieval = _FakeRetrieval([("claim_a", 0.9)])
        svc = _service(
            retrieval=retrieval,
            config=QAConfig(max_claims=8, min_confidence=0.4),
            llm=lambda p: {"segments": [{"text": "x.", "claim_ids": ["claim_a"]}]},
        )
        await svc.answer("q")
        assert retrieval.last_limit == 8
        assert retrieval.last_filter.theme_id is None  # ask-anything: corpus-wide
        assert retrieval.last_filter.min_confidence == 0.4

    async def test_templated_low_confidence_when_llm_unavailable(self) -> None:
        svc = _service(
            retrieval=_FakeRetrieval([("claim_a", 0.9), ("claim_b", 0.8)]),
            llm=lambda p: None,  # breaker open / API error
        )
        ans = await svc.answer("q")
        assert ans.confidence == CONFIDENCE_LOW
        assert ans.generated_by == "template"
        assert ans.segments[0].claim_ids == ["claim_a"]

    async def test_templated_low_confidence_when_no_api_key(self) -> None:
        called = False

        def llm(p):
            nonlocal called
            called = True
            return {"segments": [{"text": "x", "claim_ids": ["claim_a"]}]}

        svc = _service(retrieval=_FakeRetrieval([("claim_a", 0.9)]), llm=llm, api_key=None)
        ans = await svc.answer("q")
        assert ans.confidence == CONFIDENCE_LOW
        assert called is False

    async def test_falls_back_when_llm_all_hallucinated(self) -> None:
        svc = _service(
            retrieval=_FakeRetrieval([("claim_a", 0.9)]),
            llm=lambda p: {"segments": [{"text": "bogus", "claim_ids": ["ghost"]}]},
        )
        ans = await svc.answer("q")
        assert ans.confidence == CONFIDENCE_LOW
        assert ans.generated_by == "template"
        assert ans.segments[0].claim_ids == ["claim_a"]

    async def test_every_segment_cited_on_all_paths(self) -> None:
        svc = _service(
            retrieval=_FakeRetrieval([("claim_a", 0.9), ("claim_b", 0.8)]),
            llm=lambda p: {
                "segments": [
                    {"text": "cited", "claim_ids": ["claim_a"]},
                    {"text": "uncited", "claim_ids": []},
                ]
            },
        )
        ans = await svc.answer("q")
        assert all(s.claim_ids for s in ans.segments)


class _SeqCompletions:
    """Replies with each content in turn (the last repeats) and counts calls."""

    def __init__(self, *contents: str) -> None:
        self.contents = contents
        self.calls = 0

    async def create(self, **kwargs):
        content = self.contents[min(self.calls, len(self.contents) - 1)]
        self.calls += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class TestRejectedReplyIsNotReused:
    async def test_bad_reply_then_good_reply_recovers_on_next_request(self) -> None:
        # Real JsonLLMClient: its cache must not keep a reply the citation gate rejected.
        svc = CitedQAService(
            retrieval_service=_FakeRetrieval([("claim_a", 0.9)]),
            scoring_config=_FakeScoringConfig(),
        )
        completions = _SeqCompletions(
            json.dumps({"segments": [{"text": "Made up.", "claim_ids": ["ghost"]}]}),
            json.dumps({"segments": [{"text": "TSMC supplies NVIDIA.", "claim_ids": ["claim_a"]}]}),
        )
        svc._llm._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        assert (await svc.answer("Who supplies NVIDIA?")).confidence == CONFIDENCE_LOW
        assert (await svc.answer("Who supplies NVIDIA?")).generated_by == "llm"
        assert completions.calls == 2


class _SlowCompletions:
    """Answers validly, but only after 2 s, well past the test's deadline."""

    async def create(self, **kwargs):
        await asyncio.sleep(2)
        content = json.dumps({"segments": [{"text": "x.", "claim_ids": ["claim_a"]}]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class _DeadlineScoringConfig(_FakeScoringConfig):
    interactive_llm_deadline = 0.05


class TestInteractiveDeadline:
    async def test_slow_llm_falls_back_to_low_confidence_within_deadline(self) -> None:
        # Real JsonLLMClient (no llm= injected), so this covers the deadline wiring.
        svc = CitedQAService(
            retrieval_service=_FakeRetrieval([("claim_a", 0.9)]),
            scoring_config=_DeadlineScoringConfig(),
        )
        svc._llm._client = SimpleNamespace(chat=SimpleNamespace(completions=_SlowCompletions()))
        start = time.monotonic()
        answer = await svc.answer("Who supplies NVIDIA?")
        assert time.monotonic() - start < 1.0
        assert (answer.generated_by, answer.confidence) == ("template", CONFIDENCE_LOW)
