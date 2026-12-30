"""Tests for the semantic contradiction tier.

The tier applies only to *residual* claims (resolved subject, non-numeric, no
antonym predicate) — the space the deterministic tiers don't cover. It asks an
injected judge whether same-subject/same-predicate claims contradict, emitting
a ``contradiction`` opinion only for high-confidence ``contradicts`` verdicts.
A fake judge is injected so no live API is touched.
"""

from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace

import pytest

from src.assertions.reconciliation_engine import SemanticTier
from src.assertions.semantic_judge import ContradictionVerdict
from src.claims.schemas import EvidenceClaim, make_claim_key


def _claim(
    claim_id: str,
    *,
    predicate: str = "changes_pricing",
    subject_concept_id: str | None = "concept_tsmc",
    source_text: str | None = None,
    numeric_value: float | None = None,
    metric: str | None = None,
) -> EvidenceClaim:
    key = make_claim_key("narrative", claim_id, "TSMC", predicate, "")
    return EvidenceClaim(
        claim_id=claim_id,
        claim_key=key,
        lane="narrative",
        source_id=claim_id,
        predicate=predicate,
        subject_text="TSMC",
        subject_concept_id=subject_concept_id,
        source_text=source_text,
        numeric_value=numeric_value,
        metric=metric,
    )


class FakeJudge:
    """Returns a canned verdict keyed by the second (candidate) text."""

    def __init__(self, by_candidate: dict[str, ContradictionVerdict]) -> None:
        self._by_candidate = by_candidate
        self.calls: list[tuple[str, str]] = []

    async def judge(self, text_a: str, text_b: str) -> ContradictionVerdict | None:
        self.calls.append((text_a, text_b))
        return self._by_candidate.get(text_b)


class TestAppliesTo:
    def test_residual_relationship_claim_applies(self):
        tier = SemanticTier(FakeJudge({}))
        assert tier.applies_to(_claim("c1", predicate="changes_pricing")) is True

    def test_numeric_claim_does_not_apply(self):
        tier = SemanticTier(FakeJudge({}))
        assert tier.applies_to(_claim("c1", numeric_value=42.0, metric="price")) is False

    def test_antonym_predicate_does_not_apply(self):
        tier = SemanticTier(FakeJudge({}))
        assert tier.applies_to(_claim("c1", predicate="expands_capacity")) is False

    def test_unresolved_subject_does_not_apply(self):
        tier = SemanticTier(FakeJudge({}))
        assert tier.applies_to(_claim("c1", subject_concept_id=None)) is False


@pytest.mark.asyncio
async def test_high_confidence_contradiction_is_flagged():
    incoming = _claim("c1", source_text="TSMC will raise wafer prices")
    other = _claim("c2", source_text="TSMC will cut wafer prices")
    judge = FakeJudge({"TSMC will cut wafer prices": ContradictionVerdict("contradicts", 0.9)})
    tier = SemanticTier(judge, confidence_threshold=0.7)

    opinions = await tier.classify(incoming, [incoming, other])

    assert opinions == {"c2": "contradiction"}


@pytest.mark.asyncio
async def test_low_confidence_is_dropped():
    incoming = _claim("c1", source_text="A")
    other = _claim("c2", source_text="B")
    judge = FakeJudge({"B": ContradictionVerdict("contradicts", 0.5)})
    tier = SemanticTier(judge, confidence_threshold=0.7)

    opinions = await tier.classify(incoming, [incoming, other])

    assert opinions == {}


@pytest.mark.asyncio
async def test_agrees_and_unrelated_emit_no_opinion():
    incoming = _claim("c1", source_text="A")
    agree = _claim("c2", source_text="B")
    unrel = _claim("c3", source_text="C")
    judge = FakeJudge(
        {
            "B": ContradictionVerdict("agrees", 0.95),
            "C": ContradictionVerdict("unrelated", 0.95),
        }
    )
    tier = SemanticTier(judge, confidence_threshold=0.7)

    opinions = await tier.classify(incoming, [incoming, agree, unrel])

    assert opinions == {}


@pytest.mark.asyncio
async def test_incoming_claim_is_not_compared_to_itself():
    incoming = _claim("c1", source_text="A")
    judge = FakeJudge({})
    tier = SemanticTier(judge)

    await tier.classify(incoming, [incoming])

    assert judge.calls == []


@pytest.mark.asyncio
async def test_candidate_count_is_bounded():
    incoming = _claim("c1", source_text="A")
    others = [_claim(f"c{i}", source_text=f"t{i}") for i in range(2, 12)]  # 10 candidates
    judge = FakeJudge({})
    tier = SemanticTier(judge, max_candidates=3)

    await tier.classify(incoming, [incoming, *others])

    assert len(judge.calls) == 3


# -- Concurrent judge calls ------------------------------------------------


class SlowJudge:
    """Canned verdicts keyed by candidate text, each after its own latency."""

    def __init__(self, plan: dict[str, tuple[ContradictionVerdict | None, float]]) -> None:
        self._plan = plan
        self.in_flight = 0
        self.max_in_flight = 0

    async def judge(self, text_a: str, text_b: str) -> ContradictionVerdict | None:
        verdict, latency = self._plan[text_b]
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(latency)
        self.in_flight -= 1
        return verdict


@pytest.mark.asyncio
async def test_concurrent_opinions_match_sequential_whatever_the_completion_order():
    rng = random.Random(7)
    verdicts = [
        None,
        ContradictionVerdict("contradicts", 0.9),
        ContradictionVerdict("contradicts", 0.5),
        ContradictionVerdict("agrees", 0.95),
    ]
    for _ in range(50):
        texts = [f"t{i}" for i in range(rng.randint(0, 8))]
        plan = {t: (rng.choice(verdicts), rng.choice([0, 0.001, 0.003])) for t in texts}
        incoming = _claim("c0", source_text="A")
        claims = [incoming, *(_claim(f"c{i + 1}", source_text=t) for i, t in enumerate(texts))]
        rng.shuffle(claims)

        concurrent = await SemanticTier(SlowJudge(plan)).classify(incoming, claims)
        sequential = await SemanticTier(SlowJudge(plan), max_concurrency=1).classify(
            incoming, claims
        )

        assert list(concurrent.items()) == list(sequential.items())


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2, 5])
async def test_judge_calls_in_flight_are_bounded(limit):
    plan = {f"t{i}": (None, 0.002) for i in range(5)}
    judge = SlowJudge(plan)
    incoming = _claim("c0", source_text="A")
    others = [_claim(f"c{i + 1}", source_text=t) for i, t in enumerate(plan)]

    await SemanticTier(judge, max_concurrency=limit).classify(incoming, [incoming, *others])

    assert judge.max_in_flight == limit


class _JudgeLLMConfig:
    openai_api_key = "sk-test"
    openai_model = "gpt-4o-mini"
    llm_timeout = 30.0
    circuit_failure_threshold = 5
    circuit_recovery_timeout = 60.0


class FakeCompletions:
    """OpenAI ``chat.completions`` stand-in: a reply (or error) and latency per Claim B."""

    def __init__(self, plan: dict[str, tuple[str | Exception, float]]) -> None:
        self._plan = plan
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    async def create(self, **kwargs):
        self.calls += 1
        reply, latency = self._plan[kwargs["messages"][0]["content"].split("Claim B: ")[1].strip()]
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(latency)
        finally:
            self.in_flight -= 1
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


_CONTRADICTS = '{"relation": "contradicts", "confidence": 0.9}'


def _llm_tier(plan, *, deadline=None):
    from src.assertions.semantic_judge import SemanticContradictionJudge
    from src.scoring.json_llm import JsonLLMClient

    llm = JsonLLMClient(_JudgeLLMConfig(), name="semantic_judge", deadline=deadline)
    completions = FakeCompletions(plan)
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    judge = SemanticContradictionJudge(_JudgeLLMConfig(), llm=llm)
    return SemanticTier(judge), llm, completions


def _incoming_and_candidates(plan):
    incoming = _claim("c0", source_text="A")
    return incoming, [incoming, *(_claim(t, source_text=t) for t in plan)]


@pytest.mark.asyncio
async def test_failed_and_timed_out_calls_keep_the_other_verdicts(monkeypatch):
    from src.scoring import json_llm

    warnings: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        json_llm.logger, "warning", lambda event, **kw: warnings.append((event, kw))
    )
    plan = {
        "ok1": (_CONTRADICTS, 0.01),
        "boom": (RuntimeError("provider error"), 0.0),
        "hang": (_CONTRADICTS, 5.0),  # past the 0.2 s deadline
        "ok2": (_CONTRADICTS, 0.0),
    }
    tier, _, completions = _llm_tier(plan, deadline=0.2)
    incoming, claims = _incoming_and_candidates(plan)

    opinions = await tier.classify(incoming, claims)

    assert opinions == {"ok1": "contradiction", "ok2": "contradiction"}
    assert completions.max_in_flight == 4
    assert [event for event, _ in warnings] == ["JSON LLM call failed"] * 2


@pytest.mark.asyncio
async def test_open_breaker_sends_no_requests():
    plan = {f"t{i}": (_CONTRADICTS, 0.0) for i in range(5)}
    tier, llm, completions = _llm_tier(plan)
    for _ in range(5):  # trip the breaker
        llm._breaker._record_failure()
    incoming, claims = _incoming_and_candidates(plan)

    assert await tier.classify(incoming, claims) == {}
    assert completions.calls == 0


@pytest.mark.asyncio
async def test_unhealthy_breaker_probes_then_judges_one_at_a_time():
    plan = {f"t{i}": (_CONTRADICTS, 0.001) for i in range(5)}
    tier, llm, completions = _llm_tier(plan)
    for _ in range(5):
        llm._breaker._record_failure()
    llm._breaker._last_failure_time -= 120  # recovery window over: next call probes
    incoming, claims = _incoming_and_candidates(plan)

    opinions = await tier.classify(incoming, claims)

    # The probe succeeds and closes the breaker, and the rest are judged in turn,
    # exactly as the sequential loop did, instead of being rejected mid-probe.
    assert opinions == dict.fromkeys(plan, "contradiction")
    assert completions.max_in_flight == 1
    assert llm.healthy
