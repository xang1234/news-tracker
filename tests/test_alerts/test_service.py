"""Tests for AlertService with mocked Redis and repository."""

from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.alerts.config import AlertConfig
from src.alerts.repository import AlertRepository
from src.alerts.service import AlertService
from src.themes.attribution import DocumentContribution
from src.themes.schemas import Theme, ThemeMetrics
from src.themes.transitions import LifecycleTransition


@pytest.fixture
def config():
    return AlertConfig()


@pytest.fixture
def mock_repo():
    repo = AsyncMock(spec=AlertRepository)
    repo.create_batch.return_value = []
    repo.count_today_by_severity.return_value = 0
    return repo


class _Pipeline:
    """redis.asyncio pipeline stand-in: queues calls, replays them on the mock in order."""

    def __init__(self, client) -> None:
        self._client = client
        self._calls: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name):
        def queue(*args, **kwargs):
            self._calls.append((name, args, kwargs))
            return self

        return queue

    async def execute(self) -> list:
        calls, self._calls = self._calls, []
        return [await getattr(self._client, n)(*a, **kw) for n, a, kw in calls]


@pytest.fixture
def mock_redis():
    r = AsyncMock()
    r.set.return_value = True  # SET NX succeeds (no duplicate)
    r.pipeline = MagicMock(side_effect=lambda transaction=False: _Pipeline(r))
    return r


@pytest.fixture
def service(config, mock_repo, mock_redis):
    return AlertService(
        config=config,
        alert_repo=mock_repo,
        redis_client=mock_redis,
    )


@pytest.fixture
def theme():
    return Theme(
        theme_id="theme_svc_test",
        name="service_test_theme",
        centroid=np.zeros(768, dtype=np.float32),
        lifecycle_stage="accelerating",
        document_count=100,
    )


def _make_metrics(
    theme_id: str = "theme_svc_test",
    target_date: date = date(2026, 2, 7),
    **kwargs,
) -> ThemeMetrics:
    defaults = {
        "document_count": 10,
        "sentiment_score": 0.5,
        "bullish_ratio": 0.6,
        "volume_zscore": 1.0,
    }
    defaults.update(kwargs)
    return ThemeMetrics(theme_id=theme_id, date=target_date, **defaults)


# ── Deduplication ────────────────────────────────────────


class TestDeduplication:
    """Test Redis SET NX dedup behavior."""

    @pytest.mark.asyncio
    async def test_not_duplicate_when_key_set(self, service, mock_redis):
        mock_redis.set.return_value = True  # SET NX succeeded
        assert await service._is_duplicate("theme", "t1", "volume_surge") is False

    @pytest.mark.asyncio
    async def test_duplicate_when_key_exists(self, service, mock_redis):
        mock_redis.set.return_value = None  # SET NX failed (key exists)
        assert await service._is_duplicate("theme", "t1", "volume_surge") is True

    @pytest.mark.asyncio
    async def test_graceful_on_redis_error(self, service, mock_redis):
        mock_redis.set.side_effect = ConnectionError("Redis down")
        assert await service._is_duplicate("theme", "t1", "volume_surge") is False

    @pytest.mark.asyncio
    async def test_no_redis_client(self, config, mock_repo):
        svc = AlertService(config=config, alert_repo=mock_repo, redis_client=None)
        assert await svc._is_duplicate("theme", "t1", "volume_surge") is False


# ── Rate Limiting ────────────────────────────────────────


class TestRateLimiting:
    """Test DB count rate limiting."""

    @pytest.mark.asyncio
    async def test_not_limited_below_threshold(self, service, mock_repo):
        mock_repo.count_today_by_severity.return_value = 3
        assert await service._is_rate_limited("critical") is False  # limit=5

    @pytest.mark.asyncio
    async def test_limited_at_threshold(self, service, mock_repo):
        mock_repo.count_today_by_severity.return_value = 5
        assert await service._is_rate_limited("critical") is True  # limit=5

    @pytest.mark.asyncio
    async def test_unlimited_info(self, service, mock_repo):
        mock_repo.count_today_by_severity.return_value = 1000
        assert await service._is_rate_limited("info") is False  # limit=0

    @pytest.mark.asyncio
    async def test_graceful_on_db_error(self, service, mock_repo):
        mock_repo.count_today_by_severity.side_effect = Exception("DB error")
        assert await service._is_rate_limited("critical") is False


# ── generate_alerts ──────────────────────────────────────


class TestGenerateAlerts:
    """Test end-to-end alert generation."""

    @pytest.mark.asyncio
    async def test_no_alerts_when_no_metrics(self, service, mock_repo, theme):
        mock_repo.create_batch.return_value = []
        result = await service.generate_alerts(
            themes=[theme],
            today_metrics_map={},
            yesterday_metrics_map={},
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_volume_surge_alert_generated(self, service, mock_repo, theme):
        today = _make_metrics(volume_zscore=4.5)
        mock_repo.create_batch.side_effect = lambda alerts: alerts

        result = await service.generate_alerts(
            themes=[theme],
            today_metrics_map={theme.theme_id: today},
            yesterday_metrics_map={},
        )
        assert len(result) == 1
        assert result[0].trigger_type == "volume_surge"
        assert result[0].severity == "critical"

    @pytest.mark.asyncio
    async def test_lifecycle_alert_generated(self, service, mock_repo, theme):
        today = _make_metrics()
        transition = LifecycleTransition(
            theme_id=theme.theme_id,
            from_stage="emerging",
            to_stage="accelerating",
            confidence=0.8,
        )
        mock_repo.create_batch.side_effect = lambda alerts: alerts

        result = await service.generate_alerts(
            themes=[theme],
            today_metrics_map={theme.theme_id: today},
            yesterday_metrics_map={},
            lifecycle_transitions=[transition],
        )
        types = {a.trigger_type for a in result}
        assert "lifecycle_change" in types

    @pytest.mark.asyncio
    async def test_new_theme_alert_generated(self, service, mock_repo, theme):
        mock_repo.create_batch.side_effect = lambda alerts: alerts

        result = await service.generate_alerts(
            themes=[theme],
            today_metrics_map={},
            yesterday_metrics_map={},
            new_theme_ids=[theme.theme_id],
        )
        assert len(result) == 1
        assert result[0].trigger_type == "new_theme"
        assert result[0].severity == "info"

    @pytest.mark.asyncio
    async def test_dedup_filters_duplicates(self, service, mock_repo, mock_redis, theme):
        today = _make_metrics(volume_zscore=4.5)
        mock_redis.set.return_value = None  # duplicate
        mock_repo.create_batch.side_effect = lambda alerts: alerts

        result = await service.generate_alerts(
            themes=[theme],
            today_metrics_map={theme.theme_id: today},
            yesterday_metrics_map={},
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_rate_limit_filters_alerts(self, service, mock_repo, theme):
        today = _make_metrics(volume_zscore=4.5)
        mock_repo.count_today_by_severity.return_value = 100
        mock_repo.create_batch.side_effect = lambda alerts: alerts

        result = await service.generate_alerts(
            themes=[theme],
            today_metrics_map={theme.theme_id: today},
            yesterday_metrics_map={},
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_multiple_themes(self, service, mock_repo):
        themes = [
            Theme(
                theme_id=f"theme_{i}",
                name=f"theme_{i}",
                centroid=np.zeros(768, dtype=np.float32),
            )
            for i in range(3)
        ]
        today_map = {
            t.theme_id: _make_metrics(
                theme_id=t.theme_id,
                volume_zscore=3.5,
            )
            for t in themes
        }
        mock_repo.create_batch.side_effect = lambda alerts: alerts

        result = await service.generate_alerts(
            themes=themes,
            today_metrics_map=today_map,
            yesterday_metrics_map={},
        )
        assert len(result) == 3
        assert all(a.trigger_type == "volume_surge" for a in result)


class _FakeAttribution:
    """Stand-in AttributionService returning canned contributions (or raising)."""

    def __init__(self, contributions=None, *, raises=False):
        self._contributions = contributions or []
        self._raises = raises
        self.calls: list = []

    async def attribute_theme(self, theme_id, *, window_days=7, limit=10, reference_time=None):
        self.calls.append((theme_id, window_days, limit))
        if self._raises:
            raise RuntimeError("attribution down")
        return self._contributions


def _contrib(doc_id="d1", sent=0.5, vol=0.5):
    return DocumentContribution(
        document_id=doc_id,
        timestamp=datetime(2026, 2, 7, tzinfo=UTC),
        platform="news",
        weight=1.0,
        polarity=1.0,
        sentiment_contribution=sent,
        volume_contribution=vol,
    )


class TestEvidenceEnrichment:
    @pytest.mark.asyncio
    async def test_volume_surge_alert_enriched_with_documents(
        self, config, mock_repo, mock_redis, theme
    ):
        attribution = _FakeAttribution([_contrib("d1"), _contrib("d2")])
        svc = AlertService(
            config=config,
            alert_repo=mock_repo,
            redis_client=mock_redis,
            attribution_service=attribution,
        )
        mock_repo.create_batch.side_effect = lambda alerts: alerts
        today = {theme.theme_id: _make_metrics(theme_id=theme.theme_id, volume_zscore=3.5)}

        result = await svc.generate_alerts(
            themes=[theme], today_metrics_map=today, yesterday_metrics_map={}
        )

        assert len(result) == 1
        ev = result[0].supporting_evidence
        assert ev["source"] == "doc_metric_attribution"
        assert [d["document_id"] for d in ev["documents"]] == ["d1", "d2"]
        assert attribution.calls[0][0] == theme.theme_id

    @pytest.mark.asyncio
    async def test_no_attribution_service_means_no_evidence(self, service, mock_repo, theme):
        mock_repo.create_batch.side_effect = lambda alerts: alerts
        today = {theme.theme_id: _make_metrics(theme_id=theme.theme_id, volume_zscore=3.5)}

        result = await service.generate_alerts(
            themes=[theme], today_metrics_map=today, yesterday_metrics_map={}
        )
        assert result[0].supporting_evidence == {}

    @pytest.mark.asyncio
    async def test_attribution_failure_is_graceful(self, config, mock_repo, mock_redis, theme):
        attribution = _FakeAttribution(raises=True)
        svc = AlertService(
            config=config,
            alert_repo=mock_repo,
            redis_client=mock_redis,
            attribution_service=attribution,
        )
        mock_repo.create_batch.side_effect = lambda alerts: alerts
        today = {theme.theme_id: _make_metrics(theme_id=theme.theme_id, volume_zscore=3.5)}

        result = await svc.generate_alerts(
            themes=[theme], today_metrics_map=today, yesterday_metrics_map={}
        )
        # Alert still persisted; evidence simply absent.
        assert len(result) == 1
        assert result[0].supporting_evidence == {}

    @pytest.mark.asyncio
    async def test_new_theme_alert_not_enriched(self, config, mock_repo, mock_redis, theme):
        attribution = _FakeAttribution([_contrib("d1")])
        svc = AlertService(
            config=config,
            alert_repo=mock_repo,
            redis_client=mock_redis,
            attribution_service=attribution,
        )
        mock_repo.create_batch.side_effect = lambda alerts: alerts

        result = await svc.generate_alerts(
            themes=[theme],
            today_metrics_map={},
            yesterday_metrics_map={},
            new_theme_ids=[theme.theme_id],
        )
        assert len(result) == 1
        assert result[0].trigger_type == "new_theme"
        assert result[0].supporting_evidence == {}  # not a metric decomposition
        assert attribution.calls == []  # never queried

    @pytest.mark.asyncio
    async def test_one_attribution_per_theme_and_pipelined_redis(
        self, config, mock_repo, mock_redis, theme
    ):
        """Three evidence alerts on one theme: one attribution, two Redis round trips."""
        mock_repo.create_batch.side_effect = lambda alerts: alerts
        attribution = _FakeAttribution([_contrib("d1")])
        svc = AlertService(
            config=config,
            alert_repo=mock_repo,
            redis_client=mock_redis,
            attribution_service=attribution,
        )
        today = _make_metrics(volume_zscore=4.2, sentiment_score=0.8, bullish_ratio=0.9)
        yesterday = _make_metrics(sentiment_score=-0.3, bullish_ratio=0.3)

        result = await svc.generate_alerts(
            themes=[theme],
            today_metrics_map={theme.theme_id: today},
            yesterday_metrics_map={theme.theme_id: yesterday},
        )

        assert {a.trigger_type for a in result} == {
            "sentiment_velocity",
            "extreme_sentiment",
            "volume_surge",
        }
        assert attribution.calls == [(theme.theme_id, 7, 5)]
        assert all(a.supporting_evidence["documents"][0]["document_id"] == "d1" for a in result)
        # One pipeline for the dedup SET NXs, one for the broadcast PUBLISHes.
        assert mock_redis.pipeline.call_count == 2
        assert mock_redis.set.await_count == 3
        assert mock_redis.publish.await_count == 3
        # Rate limit read once per distinct severity, not once per alert.
        severities = {a.severity for a in result}
        assert mock_repo.count_today_by_severity.await_count == len(severities)


class TestBatchedFilterParity:
    """_filter_alerts must decide exactly as main's one-alert-at-a-time loop."""

    @pytest.mark.asyncio
    async def test_same_key_twice_in_one_batch_keeps_only_the_first(self, service, mock_redis):
        claimed: set[str] = set()

        async def set_nx(key, value, *, nx=False, ex=None):
            if key in claimed:
                return None
            claimed.add(key)
            return True

        mock_redis.set.side_effect = set_nx
        first = _alert("t1", "volume_surge", "warning")
        second = _alert("t1", "volume_surge", "warning")

        assert await service._filter_alerts([first, second]) == [first]

    @pytest.mark.asyncio
    async def test_rate_limited_alert_still_claims_its_dedup_key(
        self, service, mock_repo, mock_redis
    ):
        mock_repo.count_today_by_severity.side_effect = lambda sev: 100 if sev == "critical" else 0
        critical = _alert("t1", "volume_surge", "critical")
        warning = _alert("t2", "volume_surge", "warning")

        assert await service._filter_alerts([critical, warning]) == [warning]
        keys = [call.args[0] for call in mock_redis.set.await_args_list]
        assert keys == [
            "alert:dedup:theme:t1:volume_surge",
            "alert:dedup:theme:t2:volume_surge",
        ]

    @pytest.mark.asyncio
    async def test_redis_failure_lets_every_alert_through(self, service, mock_redis):
        mock_redis.set.side_effect = ConnectionError("Redis down")
        alerts = [_alert(f"t{i}", "volume_surge", "warning") for i in range(3)]
        assert await service._filter_alerts(alerts) == alerts


def _alert(theme_id, trigger_type, severity):
    from src.alerts.schemas import Alert

    return Alert(
        theme_id=theme_id,
        trigger_type=trigger_type,
        severity=severity,
        title="t",
        message="m",
    )
