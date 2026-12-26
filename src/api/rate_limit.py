"""
API rate limiting using slowapi.

Provides a shared Limiter instance keyed by API key (if present)
or client IP address. Enable via RATE_LIMIT_ENABLED=true.

When rate limiting is disabled (the default), a lightweight no-op
limiter is returned so importing API routes avoids eagerly loading
``slowapi`` / ``limits`` / ``wrapt``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

from starlette.requests import Request

from src.config.settings import get_settings

if TYPE_CHECKING:
    from slowapi import Limiter

F = TypeVar("F", bound=Callable[..., Any])


class _NoOpLimiter:
    """Drop-in no-op replacement for slowapi.Limiter when rate limiting is disabled."""

    enabled: bool = False

    def limit(self, *args: Any, **kwargs: Any) -> Callable[[F], F]:
        def decorator(func: F) -> F:
            return func

        return decorator

    def shared_limit(self, *args: Any, **kwargs: Any) -> Callable[[F], F]:
        def decorator(func: F) -> F:
            return func

        return decorator

    def exempt(self, func: F) -> F:
        return func


def _get_rate_limit_key(request: Request) -> str:
    """Extract rate limit key: API key header or remote IP."""
    api_key = request.headers.get("X-API-KEY")
    if api_key:
        return api_key
    if request.client and request.client.host:
        return request.client.host
    return "127.0.0.1"


def create_limiter() -> Limiter | _NoOpLimiter:
    """Create a configured Limiter instance (or lightweight no-op when disabled)."""
    settings = get_settings()
    if not settings.rate_limit_enabled:
        return _NoOpLimiter()

    from slowapi import Limiter

    return Limiter(
        key_func=_get_rate_limit_key,
        default_limits=[settings.rate_limit_default],
        storage_uri=str(settings.redis_url),
        enabled=settings.rate_limit_enabled,
    )


limiter = create_limiter()
