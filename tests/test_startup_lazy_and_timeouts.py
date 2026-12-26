"""Unit tests for lazy startup imports, Click LazyGroup, bounded timeouts, and /health pooling."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _run_fresh_python(
    code: str,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = REPO_ROOT
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _make_test_queue_class() -> type:
    from src.queues.base import BaseRedisQueue, StreamConfig

    class _TestQueue(BaseRedisQueue[str]):
        def _parse_job(self, message_id: str, fields: dict[str, str]) -> str:
            return fields["data"]

        def _get_stream_config(self) -> StreamConfig:
            return StreamConfig("s", "g", "s:dlq")

        def _get_consumer_prefix(self) -> str:
            return "t"

        def _set_job_retry_count(self, job: str, retry_count: int) -> None:
            return None

    return _TestQueue


class TestLazyImports:
    """Confirm heavy ML/observability/rate-limit libs stay out of sys.modules on cold import."""

    @pytest.mark.parametrize(
        "import_stmt",
        [
            "import src.cli",
            "from src.api.app import create_app; create_app()",
            "from src.api.models import HealthResponse",
            "from src.services.ingestion_service import IngestionService",
            "from src.services.processing_service import ProcessingService",
            "from src.embedding.config import EmbeddingConfig, ModelType",
            "from src.sentiment.config import SentimentConfig",
            "from src.embedding.service import EmbeddingService",
            "from src.sentiment.service import SentimentService",
            "from src.inference.runtime import gpu_available, RuntimeSelection; gpu_available()",
            (
                "from src.observability.tracing import is_tracing_enabled, add_trace_context; "
                "add_trace_context(None, 'info', {'event': 'x'})"
            ),
        ],
    )
    def test_heavy_ml_not_loaded_on_import(self, import_stmt: str) -> None:
        code = (
            f"{import_stmt}\n"
            "import sys\n"
            "heavy = ('torch', 'transformers', 'onnxruntime', 'opentelemetry.sdk')\n"
            "forbidden = [m for m in heavy if m in sys.modules]\n"
            "assert not forbidden, f'Unexpected heavy imports: {forbidden}'\n"
        )
        proc = _run_fresh_python(code)
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    @pytest.mark.parametrize(
        ("devices", "expected"),
        [((), False), (("/dev/nvidiactl",), True), (("/dev/dxg",), True)],
    )
    def test_gpu_available_device_precheck_on_linux(
        self, devices: tuple[str, ...], expected: bool
    ) -> None:
        """Linux skips the torch import only when no GPU device node exists (WSL2: /dev/dxg)."""
        from src.inference import runtime

        modules = {k: v for k, v in sys.modules.items() if k != "torch"}
        with (
            patch.dict(sys.modules, modules, clear=True),
            patch.object(runtime.sys, "platform", "linux"),
            patch.object(runtime.os.path, "exists", side_effect=lambda p: p in devices),
            patch.object(runtime, "torch_cuda_available", return_value=True),
        ):
            assert runtime.gpu_available() is expected

    def test_api_models_does_not_boot_fastapi_app(self) -> None:
        code = (
            "from src.api.models import HealthResponse\n"
            "import sys\n"
            "assert 'src.api.app' not in sys.modules\n"
            "assert 'fastapi' not in sys.modules\n"
        )
        proc = _run_fresh_python(code)
        assert proc.returncode == 0, proc.stderr

    def test_rate_limit_disabled_skips_slowapi_import(self) -> None:
        code = (
            "from src.api.rate_limit import limiter, create_limiter\n"
            "import sys\n"
            "assert limiter.enabled is False\n"
            "assert 'slowapi' not in sys.modules\n"
            "@limiter.limit('30/minute')\n"
            "def handler(x): return x + 1\n"
            "assert handler(41) == 42\n"
        )
        proc = _run_fresh_python(code, env_extra={"RATE_LIMIT_ENABLED": "false"})
        assert proc.returncode == 0, proc.stderr

    def test_pep562_barrel_exports_and_unknown_attr(self) -> None:
        import src.api as api_pkg
        import src.embedding as emb_pkg
        import src.ner as ner_pkg
        import src.observability as obs_pkg
        import src.retrieval as ret_pkg
        import src.sentiment as sent_pkg
        import src.services as svc_pkg
        import src.vectorstore as vs_pkg

        for pkg in (api_pkg, emb_pkg, ner_pkg, obs_pkg, ret_pkg, sent_pkg, svc_pkg, vs_pkg):
            for name in pkg.__all__:
                assert getattr(pkg, name) is not None, f"{pkg.__name__}.{name} returned None"
            missing = "__definitely_missing_symbol__"
            with pytest.raises(AttributeError):
                getattr(pkg, missing)


class TestClickLazyGroup:
    """Tests for Click LazyGroup in src.cli."""

    def test_help_lists_all_lazy_subcommands_without_importing_them(self) -> None:
        code = (
            "import sys\n"
            "from click.testing import CliRunner\n"
            "from src.cli import main\n"
            "res = CliRunner().invoke(main, ['--help'])\n"
            "assert res.exit_code == 0, res.output\n"
            "expected = (\n"
            "    'factors', 'ingest-nasdaq-trader', 'ingest-market-structure',\n"
            "    'claim-retrieval', 'eval', 'health', 'serve',\n"
            ")\n"
            "for cmd in expected:\n"
            "    assert cmd in res.output, f'{cmd} missing from --help'\n"
            "lazy_mods = (\n"
            "    'src.factors.cli', 'src.security_master.cli',\n"
            "    'src.market_structure.cli', 'src.retrieval.cli',\n"
            "    'src.eval.cli', 'torch', 'transformers',\n"
            ")\n"
            "for mod in lazy_mods:\n"
            "    assert mod not in sys.modules, f'{mod} was eagerly imported by --help'\n"
        )
        proc = _run_fresh_python(code)
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    @pytest.mark.parametrize(
        "subcmd",
        [
            "factors",
            "ingest-nasdaq-trader",
            "ingest-market-structure",
            "claim-retrieval",
            "eval",
        ],
    )
    def test_lazy_subcommand_resolves_on_invocation(self, subcmd: str) -> None:
        from src.cli import main

        runner = CliRunner()
        result = runner.invoke(main, [subcmd, "--help"])
        assert result.exit_code == 0, result.output
        assert "Usage:" in result.output


class TestBoundedTimeoutsAndLifespan:
    """Verify bounded timeouts on DB, Redis, queues, and concurrent fail-open lifespan."""

    @pytest.mark.asyncio
    async def test_database_passes_connect_timeout_and_min_size(self) -> None:
        from src.storage.database import Database

        fake_pool = AsyncMock()
        with patch(
            "src.storage.database.asyncpg.create_pool",
            new=AsyncMock(return_value=fake_pool),
        ) as mock_pool:
            db = Database(
                database_url="postgresql://user:pass@127.0.0.1:5432/test",
                min_size=1,
                max_size=2,
                connect_timeout=2.5,
            )
            await db.connect()

        mock_pool.assert_awaited_once_with(
            "postgresql://user:pass@127.0.0.1:5432/test",
            min_size=1,
            max_size=2,
            command_timeout=60,
            timeout=2.5,
        )

    @pytest.mark.asyncio
    async def test_base_redis_queue_passes_bounded_timeouts(self) -> None:
        mock_redis = AsyncMock()
        mock_redis.xgroup_create = AsyncMock()
        with patch("src.queues.base.redis.from_url", return_value=mock_redis) as mock_from_url:
            q = _make_test_queue_class()(
                "redis://127.0.0.1:6379/0",
                socket_connect_timeout=3.0,
                socket_timeout=12.0,
            )
            await q.connect()

        mock_from_url.assert_called_once_with(
            "redis://127.0.0.1:6379/0",
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=3.0,
            socket_timeout=12.0,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("socket_timeout", "block_ms", "expected_block"),
        [(1.0, 5000, 500), (15.0, 5000, 5000)],
    )
    async def test_idle_xreadgroup_block_never_outlasts_socket_timeout(
        self, socket_timeout: float, block_ms: int, expected_block: int
    ) -> None:
        """An idle XREADGROUP BLOCK must return before the client read timeout fires.

        redis-py 7.x reads command replies under ``socket_timeout``; a BLOCK at
        least that long raises ``redis.TimeoutError`` (not ``ConnectionError``)
        on every idle poll (measured live).
        """
        import redis.asyncio as aioredis

        q = _make_test_queue_class()("redis://unused", socket_timeout=socket_timeout)
        q._redis = AsyncMock()
        q._redis.xautoclaim.return_value = ["0-0", [], []]
        q._consumer_name = "t-1"
        q._stream_config = q._get_stream_config()
        blocks: list[int] = []

        async def _xreadgroup(**kwargs: object) -> list[object]:
            blocks.append(int(kwargs["block"]))  # type: ignore[call-overload]
            if len(blocks) > 1:
                raise asyncio.CancelledError  # consume() treats this as a clean stop
            if blocks[-1] >= socket_timeout * 1000:
                raise aioredis.TimeoutError("Timeout reading from redis")
            return []

        q._redis.xreadgroup = _xreadgroup
        with patch("src.queues.base.asyncio.sleep", new=AsyncMock()) as backoff_sleep:
            async for _ in q.consume(count=1, block_ms=block_ms):
                pass

        backoff_sleep.assert_not_awaited()
        assert blocks[0] == expected_block

    @pytest.mark.asyncio
    async def test_app_services_redis_clients_pass_bounded_timeouts(self) -> None:
        from src.api.dependencies import AppServices

        mock_redis = AsyncMock()
        with patch("src.api.dependencies.redis.from_url", return_value=mock_redis) as mock_from_url:
            services = AppServices()
            c1 = await services.get_redis_client()
            c2 = await services.get_health_redis_client()
            assert c1 is mock_redis
            assert c2 is mock_redis

        assert mock_from_url.call_count == 2
        app_kwargs = mock_from_url.call_args_list[0].kwargs
        health_kwargs = mock_from_url.call_args_list[1].kwargs
        assert app_kwargs["socket_connect_timeout"] == 5.0
        assert app_kwargs["socket_timeout"] == 5.0
        assert health_kwargs["socket_connect_timeout"] == 2.0
        assert health_kwargs["socket_timeout"] == 2.0

    @pytest.mark.asyncio
    async def test_blackholed_db_and_redis_fail_fast_with_short_timeout(self) -> None:
        """RFC 5737 TEST-NET-1 blackhole IP must fail within bounded timeout, never hang."""
        import redis.asyncio as aioredis

        from src.storage.database import Database

        t0 = time.perf_counter()
        db = Database(
            database_url="postgresql://postgres:postgres@192.0.2.1:5432/news_tracker",
            min_size=1,
            max_size=1,
            connect_timeout=0.5,
        )
        redis_client = aioredis.from_url(
            "redis://192.0.2.1:6379/0",
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )

        async def _try_db() -> Exception | None:
            try:
                await db.connect()
                return None
            except Exception as exc:
                return exc

        async def _try_redis() -> Exception | None:
            try:
                await redis_client.ping()
                return None
            except Exception as exc:
                return exc
            finally:
                await redis_client.aclose()

        db_exc, redis_exc = await asyncio.gather(_try_db(), _try_redis())
        elapsed = time.perf_counter() - t0

        assert db_exc is not None
        assert redis_exc is not None
        assert elapsed < 3.0, f"Blackhole probes took too long: {elapsed:.2f}s"

    @pytest.mark.asyncio
    async def test_lifespan_runs_broadcaster_and_sources_concurrently_and_fails_open(self) -> None:
        from src.api.app import create_app
        from src.api.dependencies import ensure_app_services

        app = create_app()
        services = ensure_app_services(app)

        async def slow_broadcaster():
            await asyncio.sleep(0.15)
            raise TimeoutError("redis blackhole")

        async def slow_database():
            await asyncio.sleep(0.15)
            raise TimeoutError("postgres blackhole")

        services.get_alert_broadcaster = slow_broadcaster  # type: ignore[method-assign]
        services.get_database = slow_database  # type: ignore[method-assign]

        fake_settings = SimpleNamespace(
            tracing_enabled=False,
            ws_alerts_enabled=True,
            sources_enabled=True,
        )

        t0 = time.perf_counter()
        with patch("src.api.app.get_settings", return_value=fake_settings):
            async with app.router.lifespan_context(app):
                elapsed = time.perf_counter() - t0
                assert app.state.alert_broadcaster is None

        # Concurrent execution takes ~0.15s, well under 0.28s (serialized would be >=0.30s)
        assert elapsed < 0.28, f"Lifespan startup appears serialized: {elapsed:.3f}s"


class TestHealthPoolingAndPipelining:
    """Verify /health reuses pooled Redis client, pipelines commands, and runs concurrently."""

    def test_health_reuses_pooled_redis_client_and_pipelines(self) -> None:
        from src.api.app import create_app
        from src.api.dependencies import get_database, get_embedding_service

        pipeline_exec_calls = 0

        class _FakePipeline:
            def __init__(self) -> None:
                self._ops: list[tuple[str, tuple]] = []

            async def __aenter__(self) -> _FakePipeline:
                return self

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

            def ping(self) -> None:
                self._ops.append(("ping", ()))

            def xlen(self, stream: str) -> None:
                self._ops.append(("xlen", (stream,)))

            def xinfo_groups(self, stream: str) -> None:
                self._ops.append(("xinfo_groups", (stream,)))

            async def execute(self, raise_on_error: bool = True):
                nonlocal pipeline_exec_calls
                assert raise_on_error is False
                pipeline_exec_calls += 1
                out = []
                for op, args in self._ops:
                    if op == "ping":
                        out.append(True)
                    elif op == "xlen":
                        out.append(42)
                    elif op == "xinfo_groups":
                        stream = args[0]
                        if stream == "embedding_queue":
                            out.append(
                                [
                                    {
                                        "name": "embedding_workers",
                                        "pel-count": 1,
                                        "entries-read": 40,
                                        "lag": 2,
                                    }
                                ]
                            )
                        else:
                            out.append(RuntimeError("NOGROUP"))
                return out

        class _FakePooledRedis:
            def __init__(self) -> None:
                self.closed = False

            def pipeline(self, transaction: bool = False) -> _FakePipeline:
                assert transaction is False
                return _FakePipeline()

            async def aclose(self) -> None:
                self.closed = True

        fake_redis = _FakePooledRedis()
        mock_service = MagicMock()
        mock_service.is_model_initialized = MagicMock(return_value=False)
        mock_service.is_cache_available = AsyncMock(return_value=True)
        mock_service.get_stats = MagicMock(return_value={"backend": "auto"})

        mock_db = AsyncMock()
        mock_db.health_check = AsyncMock(return_value=True)

        app = create_app()
        app.dependency_overrides[get_embedding_service] = lambda: mock_service
        app.dependency_overrides[get_database] = lambda: mock_db

        with (
            patch("src.api.dependencies.redis.from_url", return_value=fake_redis) as mock_from_url,
            TestClient(app) as client,
        ):
            r1 = client.get("/health")
            r2 = client.get("/health")

        # Client created once and pooled across both /health calls; closed once at shutdown
        assert mock_from_url.call_count == 1
        assert fake_redis.closed is True
        # Exactly 1 pipelined execute() per /health request
        assert pipeline_exec_calls == 2

        for r in (r1, r2):
            assert r.status_code == 200
            data = r.json()
            assert data["status"] == "healthy"
            assert data["components"]["redis"]["status"] == "healthy"
            assert data["queue_depths"]["embedding_queue"] == {"pending": 3, "processed": 39}
            assert data["queue_depths"]["sentiment_queue"] == {"pending": 42, "processed": 0}

    def test_health_degraded_when_pipelined_redis_drops(self) -> None:
        from src.api.app import create_app
        from src.api.dependencies import get_database, get_embedding_service

        class _FailingPipeline:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return None

            def ping(self):
                pass

            def xlen(self, stream: str):
                pass

            def xinfo_groups(self, stream: str):
                pass

            async def execute(self, raise_on_error: bool = True):
                raise TimeoutError("Connection timed out")

        class _FailingRedis:
            def pipeline(self, transaction: bool = False):
                return _FailingPipeline()

            async def aclose(self):
                pass

        mock_service = MagicMock()
        mock_service.is_model_initialized = MagicMock(return_value=False)
        mock_service.is_cache_available = AsyncMock(return_value=False)
        mock_service.get_stats = MagicMock(return_value={})

        mock_db = AsyncMock()
        mock_db.health_check = AsyncMock(return_value=True)

        app = create_app()
        app.dependency_overrides[get_embedding_service] = lambda: mock_service
        app.dependency_overrides[get_database] = lambda: mock_db

        with (
            patch("src.api.dependencies.redis.from_url", return_value=_FailingRedis()),
            TestClient(app) as client,
        ):
            resp = client.get("/health")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "degraded"
        assert data["components"]["database"]["status"] == "healthy"
        assert data["components"]["redis"]["status"] == "unhealthy"
        assert "timed out" in data["components"]["redis"]["details"]["error"].lower()
        assert data["queue_depths"] == {}
