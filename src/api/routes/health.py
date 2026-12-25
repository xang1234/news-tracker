"""
Health check endpoint with comprehensive infrastructure checks.
"""

import asyncio
import inspect
import time
from typing import Any

import redis.asyncio as aioredis
import structlog
from fastapi import APIRouter, Depends, Request

from src.api.dependencies import ensure_app_services, get_database, get_embedding_service
from src.api.models import ComponentHealth, HealthResponse, QueueMetrics
from src.config.settings import get_settings
from src.embedding.config import ModelType
from src.inference.runtime import gpu_available
from src.narrative.config import NarrativeConfig
from src.storage.database import Database

router = APIRouter()
logger = structlog.get_logger(__name__)


def _stream_groups() -> dict[str, str]:
    """Return mapping of Redis stream name -> consumer group name."""
    settings = get_settings()
    stream_groups = {
        settings.embedding_stream_name: settings.embedding_consumer_group,
        settings.sentiment_stream_name: settings.sentiment_consumer_group,
        settings.clustering_stream_name: settings.clustering_consumer_group,
    }
    if settings.narrative_enabled:
        narrative_config = NarrativeConfig()
        stream_groups[narrative_config.stream_name] = narrative_config.consumer_group
    return stream_groups


def _compute_queue_metric(stream_len: Any, groups: Any, group_name: str) -> QueueMetrics:
    """Build QueueMetrics from XLEN and XINFO GROUPS outputs (or exceptions)."""
    if isinstance(stream_len, BaseException):
        return QueueMetrics(pending=-1, processed=-1)
    if isinstance(groups, BaseException):
        # Stream exists (xlen succeeded) but has no groups,
        # or stream doesn't exist yet — entire stream is backlog
        return QueueMetrics(pending=stream_len, processed=0)

    group_info = None
    for g in groups:
        if g.get("name") == group_name:
            group_info = g
            break

    if group_info is None:
        # Group hasn't been created yet — entire stream is backlog
        return QueueMetrics(pending=stream_len, processed=0)

    in_flight = group_info.get("pel-count", 0) or 0
    lag = group_info.get("lag")
    entries_read = group_info.get("entries-read")

    pending = lag + in_flight if lag is not None else stream_len
    processed = max(0, entries_read - in_flight) if entries_read is not None else 0
    return QueueMetrics(pending=pending, processed=processed)


def _supports_pipeline(redis_client: Any) -> bool:
    """Return True when redis_client exposes a real synchronous .pipeline() factory."""
    if isinstance(redis_client, aioredis.Redis):
        return True
    pipeline_attr = getattr(redis_client, "pipeline", None)
    if pipeline_attr is None or not callable(pipeline_attr):
        return False
    # unittest.mock.AsyncMock exposes .pipeline as an AsyncMock coroutine function
    if inspect.iscoroutinefunction(pipeline_attr):
        return False
    return type(pipeline_attr).__name__ != "AsyncMock"


async def _check_database(db: Database) -> ComponentHealth:
    """Check database connectivity and measure latency."""
    start = time.perf_counter()
    try:
        healthy = await db.health_check()
        latency_ms = (time.perf_counter() - start) * 1000
        return ComponentHealth(
            status="healthy" if healthy else "unhealthy",
            latency_ms=round(latency_ms, 2),
        )
    except Exception as e:
        latency_ms = (time.perf_counter() - start) * 1000
        return ComponentHealth(
            status="unhealthy",
            latency_ms=round(latency_ms, 2),
            details={"error": str(e)},
        )


async def _check_redis(redis_client: Any) -> ComponentHealth:
    """Check Redis connectivity and measure latency."""
    start = time.perf_counter()
    try:
        await redis_client.ping()
        latency_ms = (time.perf_counter() - start) * 1000
        return ComponentHealth(
            status="healthy",
            latency_ms=round(latency_ms, 2),
        )
    except Exception as e:
        latency_ms = (time.perf_counter() - start) * 1000
        return ComponentHealth(
            status="unhealthy",
            latency_ms=round(latency_ms, 2),
            details={"error": str(e)},
        )


async def _get_queue_depths(redis_client: Any) -> dict[str, QueueMetrics]:
    """Get pending backlog and processed count for each processing queue."""
    stream_groups = _stream_groups()
    items = list(stream_groups.items())

    if _supports_pipeline(redis_client):
        try:
            async with redis_client.pipeline(transaction=False) as pipe:
                for stream, _ in items:
                    pipe.xlen(stream)
                    pipe.xinfo_groups(stream)
                raw_results = await pipe.execute(raise_on_error=False)
            depths: dict[str, QueueMetrics] = {}
            for idx, (stream, group_name) in enumerate(items):
                stream_len = raw_results[idx * 2]
                groups = raw_results[idx * 2 + 1]
                depths[stream] = _compute_queue_metric(stream_len, groups, group_name)
            return depths
        except Exception:
            return {stream: QueueMetrics(pending=-1, processed=-1) for stream, _ in items}

    depths = {}
    for stream, group_name in items:
        try:
            stream_len = await redis_client.xlen(stream)
            try:
                groups = await redis_client.xinfo_groups(stream)
            except Exception as exc:
                groups = exc
            depths[stream] = _compute_queue_metric(stream_len, groups, group_name)
        except Exception:
            depths[stream] = QueueMetrics(pending=-1, processed=-1)
    return depths


async def _check_redis_and_queues(
    redis_client: Any,
) -> tuple[ComponentHealth, dict[str, QueueMetrics]]:
    """Check Redis connectivity and fetch queue depths in 1 pipelined round-trip."""
    stream_groups = _stream_groups()
    items = list(stream_groups.items())

    if _supports_pipeline(redis_client):
        start = time.perf_counter()
        try:
            async with redis_client.pipeline(transaction=False) as pipe:
                pipe.ping()
                for stream, _ in items:
                    pipe.xlen(stream)
                    pipe.xinfo_groups(stream)
                raw_results = await pipe.execute(raise_on_error=False)
            latency_ms = (time.perf_counter() - start) * 1000
            ping_result = raw_results[0]
            if isinstance(ping_result, BaseException) or not ping_result:
                details = (
                    {"error": str(ping_result)}
                    if isinstance(ping_result, BaseException)
                    else None
                )
                return (
                    ComponentHealth(
                        status="unhealthy",
                        latency_ms=round(latency_ms, 2),
                        details=details,
                    ),
                    {},
                )
            depths: dict[str, QueueMetrics] = {}
            for idx, (stream, group_name) in enumerate(items):
                stream_len = raw_results[1 + idx * 2]
                groups = raw_results[2 + idx * 2]
                depths[stream] = _compute_queue_metric(stream_len, groups, group_name)
            return ComponentHealth(status="healthy", latency_ms=round(latency_ms, 2)), depths
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return (
                ComponentHealth(
                    status="unhealthy",
                    latency_ms=round(latency_ms, 2),
                    details={"error": str(e)},
                ),
                {},
            )

    redis_health = await _check_redis(redis_client)
    if redis_health.status == "healthy":
        queue_depths = await _get_queue_depths(redis_client)
    else:
        queue_depths = {}
    return redis_health, queue_depths


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    description="Check the health of the service and its dependencies.",
)
async def health_check(
    request: Request,
    service: Any = Depends(get_embedding_service),
    db: Database = Depends(get_database),
) -> HealthResponse:
    """
    Check service health including database, Redis, and queue depths.

    Status logic:
    - unhealthy: database is down
    - degraded: Redis is down (service works but without caching/queues)
    - healthy: all components operational
    """
    # Check which models are loaded
    models_loaded = {
        "finbert": service.is_model_initialized(ModelType.FINBERT),
        "minilm": service.is_model_initialized(ModelType.MINILM),
    }

    # Get service stats (sync, no I/O)
    service_stats = service.get_stats()

    async def _run_redis_checks() -> tuple[ComponentHealth, dict[str, QueueMetrics]]:
        try:
            services = ensure_app_services(request.app)
            redis_client = await services.get_health_redis_client()
            return await _check_redis_and_queues(redis_client)
        except Exception as e:
            return ComponentHealth(status="unhealthy", details={"error": str(e)}), {}

    # Run independent infrastructure checks concurrently
    cache_available, db_health, (redis_health, queue_depths) = await asyncio.gather(
        service.is_cache_available(),
        _check_database(db),
        _run_redis_checks(),
    )

    components: dict[str, ComponentHealth] = {
        "database": db_health,
        "redis": redis_health,
    }

    # Determine overall status
    if db_health.status == "unhealthy":
        status = "unhealthy"
    elif redis_health.status == "unhealthy":
        status = "degraded"
    else:
        status = "healthy"

    return HealthResponse(
        status=status,
        models_loaded=models_loaded,
        cache_available=cache_available,
        gpu_available=gpu_available(),
        service_stats=service_stats,
        components=components,
        queue_depths=queue_depths,
        version="0.1.0",
    )
