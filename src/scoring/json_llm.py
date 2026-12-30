"""Shared breaker-guarded JSON-completion LLM client.

Several grounded-LLM features — semantic contradiction judging, theme
briefings, cited Q&A — make the exact same call: a single OpenAI chat
completion forced to JSON, lazily built from ``ScoringConfig`` and guarded by a
``GenericCircuitBreaker``, degrading to ``None`` on any failure (no API key,
open breaker, API error, or unparseable JSON). This is that one call, extracted
so each feature owns only its prompt and its parsing.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    # Type-only: a consumer importing this module shouldn't have to pull in the
    # scoring service package until a client is actually constructed.
    from src.scoring.circuit_breaker import GenericCircuitBreaker
    from src.scoring.config import ScoringConfig

logger = structlog.get_logger(__name__)

# Non-empty JSON objects are reused for an identical prompt. Briefing and Q&A
# prompts embed the retrieved claim ids and texts, so new evidence means a new
# key. The TTL only bounds how long the same evidence gets the same prose.
# A consumer whose parser rejects a cached object calls ``forget(prompt)``.
# ponytail: per-process LRU; move to Redis if multi-worker hit rate matters.
_CACHE_TTL_SECONDS = 900.0
_CACHE_MAX_ENTRIES = 256


class JsonLLMClient:
    """Lazily-built OpenAI client returning parsed JSON dicts behind a breaker."""

    def __init__(
        self,
        config: ScoringConfig,
        *,
        name: str,
        breaker: GenericCircuitBreaker | None = None,
        cache: bool = True,
        deadline: float | None = None,
    ) -> None:
        from src.scoring.circuit_breaker import GenericCircuitBreaker

        self._config = config
        self._name = name
        self._client: Any = None
        # Off for one-shot prompts (whole documents) that would only use memory.
        self._cache_enabled = cache
        self._cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        # Total budget per call, retries included; None leaves only the SDK timeout.
        self._deadline = deadline
        self._breaker = breaker or GenericCircuitBreaker(
            failure_threshold=config.circuit_failure_threshold,
            recovery_timeout=config.circuit_recovery_timeout,
            name=name,
        )

    @property
    def has_api_key(self) -> bool:
        """Whether an OpenAI key is configured (cheap gate before building a prompt)."""
        return bool(self._config.openai_api_key)

    @property
    def healthy(self) -> bool:
        """No breaker failure since the last success, so the breaker is closed and a
        caller may send several calls at once."""
        return self._breaker.consecutive_failures == 0

    @property
    def model(self) -> str:
        """The model these completions run against (for response attribution)."""
        return self._config.openai_model

    def _get_client(self) -> Any:
        if self._client is None:
            import openai

            api_key = self._config.openai_api_key
            self._client = openai.AsyncOpenAI(
                api_key=api_key.get_secret_value() if api_key else None,
                timeout=self._config.llm_timeout,
            )
        return self._client

    async def complete_json(self, prompt: str) -> dict[str, Any] | None:
        """Return the model's JSON object for ``prompt``, or None on any failure.

        Short-circuits to None when no API key is configured *without* touching
        the breaker or creating a client — so a feature that is enabled but
        misconfigured no-ops cleanly instead of tripping the breaker every call.
        A non-empty JSON object is served again, without an API call, for the
        same prompt within ``_CACHE_TTL_SECONDS``. Failures, empty objects and
        non-object JSON are not cached.
        """
        if not self.has_api_key:
            return None

        cached = self._cache.get(prompt)
        if cached is not None and cached[0] > time.monotonic():
            self._cache.move_to_end(prompt)
            return copy.deepcopy(cached[1])

        async def _call() -> dict[str, Any] | None:
            client = self._get_client()
            # Inside the breaker call, so a missed deadline counts as a failure
            # and cancels the request instead of leaving it running.
            async with asyncio.timeout(self._deadline):
                response = await client.chat.completions.create(
                    model=self._config.openai_model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                )
            content = response.choices[0].message.content
            return json.loads(content) if content else None

        try:
            result = await self._breaker.call(_call)
        except Exception as e:  # breaker open, API error, bad JSON — degrade
            logger.warning("JSON LLM call failed", name=self._name, error=str(e) or repr(e))
            return None
        if self._cache_enabled and isinstance(result, dict) and result:
            self._cache[prompt] = (time.monotonic() + _CACHE_TTL_SECONDS, copy.deepcopy(result))
            self._cache.move_to_end(prompt)
            while len(self._cache) > _CACHE_MAX_ENTRIES:
                self._cache.popitem(last=False)
        return result

    def forget(self, prompt: str) -> None:
        """Drop the cached reply for ``prompt`` (the consumer's parser rejected it)."""
        self._cache.pop(prompt, None)
