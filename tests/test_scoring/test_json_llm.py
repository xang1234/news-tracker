"""Tests for the shared breaker-guarded JSON-LLM client.

Exercises the degrade-to-None contract every grounded-LLM feature relies on:
no-key short-circuit (breaker untouched, no client built), parsed-dict on
success, and graceful None on empty content / malformed JSON / API error /
open breaker. The OpenAI client is faked by setting ``_client`` directly.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from src.scoring import json_llm
from src.scoring.json_llm import JsonLLMClient


class _Config:
    openai_api_key = "sk-test"
    openai_model = "gpt-4o-mini"
    llm_timeout = 30.0
    circuit_failure_threshold = 2
    circuit_recovery_timeout = 60.0


class _NoKeyConfig(_Config):
    openai_api_key = None


class _FakeCompletions:
    def __init__(self, content=None, *, error=None) -> None:
        self._content = content
        self._error = error
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        if self._error is not None:
            raise self._error
        message = SimpleNamespace(content=self._content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _fake_client(completions: _FakeCompletions) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def _client_with(content=None, *, error=None) -> JsonLLMClient:
    llm = JsonLLMClient(_Config(), name="test")
    llm._client = _fake_client(_FakeCompletions(content, error=error))
    return llm


def test_has_api_key_and_model() -> None:
    llm = JsonLLMClient(_Config(), name="test")
    assert llm.has_api_key is True
    assert llm.model == "gpt-4o-mini"
    assert JsonLLMClient(_NoKeyConfig(), name="test").has_api_key is False


@pytest.mark.asyncio
async def test_no_key_short_circuits_without_touching_breaker() -> None:
    llm = JsonLLMClient(_NoKeyConfig(), name="test")
    assert await llm.complete_json("prompt") is None
    assert llm._breaker.consecutive_failures == 0
    assert llm._client is None  # client never built


@pytest.mark.asyncio
async def test_returns_parsed_dict_on_success() -> None:
    llm = _client_with('{"clauses": [{"text": "x"}]}')
    assert await llm.complete_json("p") == {"clauses": [{"text": "x"}]}


@pytest.mark.asyncio
async def test_empty_content_returns_none() -> None:
    assert await _client_with(None).complete_json("p") is None


@pytest.mark.asyncio
async def test_malformed_json_degrades_and_trips_breaker() -> None:
    llm = _client_with("not json at all")
    assert await llm.complete_json("p") is None
    assert llm._breaker.consecutive_failures == 1


@pytest.mark.asyncio
async def test_api_error_degrades_to_none() -> None:
    llm = _client_with(error=RuntimeError("boom"))
    assert await llm.complete_json("p") is None
    assert llm._breaker.consecutive_failures == 1


@pytest.mark.asyncio
async def test_open_breaker_returns_none_without_calling_api() -> None:
    completions = _FakeCompletions(error=RuntimeError("boom"))
    llm = JsonLLMClient(_Config(), name="test")
    llm._client = _fake_client(completions)
    # threshold=2: two failures open the circuit.
    await llm.complete_json("p")
    await llm.complete_json("p")
    calls_before = completions.calls
    assert await llm.complete_json("p") is None
    assert completions.calls == calls_before  # open breaker rejected before the API call


@pytest.mark.asyncio
async def test_identical_prompt_is_served_from_cache() -> None:
    completions = _FakeCompletions('{"clauses": [{"text": "x"}]}')
    llm = JsonLLMClient(_Config(), name="test")
    llm._client = _fake_client(completions)
    first = await llm.complete_json("p")
    first["clauses"].clear()  # a caller mutating its result must not poison the cache
    assert await llm.complete_json("p") == {"clauses": [{"text": "x"}]}
    assert completions.calls == 1
    await llm.complete_json("other prompt")
    assert completions.calls == 2


@pytest.mark.asyncio
async def test_failures_are_not_cached() -> None:
    completions = _FakeCompletions(error=RuntimeError("boom"))
    llm = JsonLLMClient(_Config(), name="test")
    llm._client = _fake_client(completions)
    assert await llm.complete_json("p") is None
    completions._error = None
    completions._content = '{"ok": true}'
    assert await llm.complete_json("p") == {"ok": True}
    assert completions.calls == 2


@pytest.mark.asyncio
async def test_expired_entry_is_refetched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(json_llm, "_CACHE_TTL_SECONDS", 0.05, raising=False)
    completions = _FakeCompletions('{"ok": true}')
    llm = JsonLLMClient(_Config(), name="test")
    llm._client = _fake_client(completions)
    await llm.complete_json("p")
    await llm.complete_json("p")
    assert completions.calls == 1  # fresh entry is served from cache
    await asyncio.sleep(0.1)
    await llm.complete_json("p")
    assert completions.calls == 2  # expired entry is fetched again


@pytest.mark.asyncio
async def test_lru_evicts_least_recently_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(json_llm, "_CACHE_MAX_ENTRIES", 2, raising=False)
    completions = _FakeCompletions('{"ok": true}')
    llm = JsonLLMClient(_Config(), name="test")
    llm._client = _fake_client(completions)
    for prompt in ("a", "b", "a", "c"):  # "a" was used after "b", so "c" evicts "b"
        await llm.complete_json(prompt)
    assert completions.calls == 3
    await llm.complete_json("a")
    assert completions.calls == 3  # still cached
    await llm.complete_json("b")
    assert completions.calls == 4  # evicted, fetched again


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["{}", "[]", '"x"', "0"])
async def test_empty_or_non_object_reply_is_not_cached(first: str) -> None:
    completions = _FakeCompletions(first)
    llm = JsonLLMClient(_Config(), name="test")
    llm._client = _fake_client(completions)
    await llm.complete_json("p")
    completions._content = '{"ok": true}'
    assert await llm.complete_json("p") == {"ok": True}
    assert completions.calls == 2


@pytest.mark.asyncio
async def test_forget_drops_cached_reply() -> None:
    completions = _FakeCompletions('{"ok": true}')
    llm = JsonLLMClient(_Config(), name="test")
    llm._client = _fake_client(completions)
    await llm.complete_json("p")
    llm.forget("p")
    await llm.complete_json("p")
    assert completions.calls == 2


@pytest.mark.asyncio
async def test_cache_disabled_always_calls_api() -> None:
    completions = _FakeCompletions('{"ok": true}')
    llm = JsonLLMClient(_Config(), name="test", cache=False)
    llm._client = _fake_client(completions)
    await llm.complete_json("p")
    await llm.complete_json("p")
    assert completions.calls == 2


class _HangingCompletions:
    """A provider that accepts the request and never answers."""

    def __init__(self) -> None:
        self.cancelled = False

    async def create(self, **kwargs):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled = True
            raise


@pytest.mark.asyncio
async def test_deadline_cancels_hung_call_and_counts_as_failure() -> None:
    completions = _HangingCompletions()
    llm = JsonLLMClient(_Config(), name="test", deadline=0.05)
    llm._client = _fake_client(completions)
    start = time.monotonic()
    assert await llm.complete_json("p") is None
    assert time.monotonic() - start < 1.0
    assert completions.cancelled  # the request was torn down, not left running
    assert llm._breaker.consecutive_failures == 1
