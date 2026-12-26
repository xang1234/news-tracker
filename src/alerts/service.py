"""Alert service orchestrating trigger evaluation, dedup, rate limiting, and persistence.

The sole async component with side effects — Redis for deduplication, DB for
rate limiting and persistence. Trigger logic is delegated to stateless
functions in ``triggers.py``.
"""

import asyncio
import logging
from typing import Any

from src.alerts.config import AlertConfig
from src.alerts.repository import AlertRepository
from src.alerts.schemas import Alert
from src.alerts.triggers import (
    check_all_triggers,
    check_lifecycle_change,
    check_new_theme,
)
from src.themes.schemas import Theme, ThemeMetrics
from src.themes.transitions import LifecycleTransition

logger = logging.getLogger(__name__)

# ponytail: fixed bound below the DB pool's min_size (5) so enrichment never grows a
# cold pool (each new asyncpg connection costs more than the attribution query).
_EVIDENCE_CONCURRENCY = 4


class AlertService:
    """Orchestrator for alert generation, filtering, and persistence.

    Combines stateless trigger functions with Redis dedup and DB rate
    limiting, following the orchestrator pattern used by VectorStoreManager.
    """

    def __init__(
        self,
        config: AlertConfig,
        alert_repo: AlertRepository,
        redis_client: Any | None = None,
        dispatcher: Any | None = None,
        attribution_service: Any | None = None,
    ) -> None:
        self._config = config
        self._alert_repo = alert_repo
        self._redis = redis_client
        self._dispatcher = dispatcher
        # Optional doc→metric attribution (epic o59.1); when present, theme-metric
        # alerts are enriched with the contributing documents that caused them.
        self._attribution = attribution_service

    async def _is_duplicate(
        self,
        subject_type: str,
        subject_id: str,
        trigger_type: str,
    ) -> bool:
        """Check Redis SET NX for recent duplicate alerts.

        Key format: ``alert:dedup:{theme_id}:{trigger_type}``
        TTL: ``config.dedup_ttl_hours`` hours.

        Returns False (not a duplicate) if Redis is unavailable — graceful
        degradation means we'd rather have duplicates than silence.

        Args:
            theme_id: Theme identifier.
            trigger_type: Alert trigger type.

        Returns:
            True if a recent alert exists for this combination.
        """
        return (await self._find_duplicates([(subject_type, subject_id, trigger_type)]))[0]

    async def _find_duplicates(self, keys: list[tuple[str, str, str]]) -> list[bool]:
        """SET NX each ``(subject_type, subject_id, trigger_type)`` key in one pipeline.

        Returns, per key, True if a recent alert exists. All False if Redis is
        unavailable or fails — duplicates beat silence.
        """
        if self._redis is None or not keys:
            return [False] * len(keys)

        ttl_seconds = self._config.dedup_ttl_hours * 3600
        try:
            pipe = self._redis.pipeline(transaction=False)
            for subject_type, subject_id, trigger_type in keys:
                key = f"alert:dedup:{subject_type}:{subject_id}:{trigger_type}"
                pipe.set(key, "1", nx=True, ex=ttl_seconds)
            # SET NX returns True if the key was set (no duplicate),
            # None/False if it already existed (duplicate).
            return [not was_set for was_set in await pipe.execute()]
        except Exception as e:
            logger.warning("Redis dedup check failed, allowing alerts: %s", e)
            return [False] * len(keys)

    async def _is_rate_limited(self, severity: str) -> bool:
        """Check if the daily rate limit for this severity is exhausted.

        Uses ``AlertRepository.count_today_by_severity()`` for the count.
        Limit of 0 means unlimited.

        Args:
            severity: Alert severity level.

        Returns:
            True if rate limited (should suppress).
        """
        limit_map = {
            "critical": self._config.daily_limit_critical,
            "warning": self._config.daily_limit_warning,
            "info": self._config.daily_limit_info,
        }
        daily_limit = limit_map.get(severity, 0)

        if daily_limit == 0:
            return False

        try:
            count = await self._alert_repo.count_today_by_severity(severity)
            return count >= daily_limit
        except Exception as e:
            logger.warning("Rate limit check failed, allowing alert: %s", e)
            return False

    async def _filter_alerts(self, alerts: list[Alert]) -> list[Alert]:
        """Apply dedup and rate limiting to candidate alerts.

        Same outcome as checking each alert in turn: dedup keys are claimed in
        order (an alert dropped by the rate limit still claims its key), and
        each severity's daily count is read once, since nothing is persisted
        until the whole list is filtered.

        Args:
            alerts: Candidate alerts.

        Returns:
            The alerts that should be persisted (passed all filters).
        """
        duplicates = await self._find_duplicates(
            [(a.subject_type, a.subject_id or a.theme_id, a.trigger_type) for a in alerts]
        )
        fresh: list[Alert] = []
        for alert, duplicate in zip(alerts, duplicates, strict=True):
            if duplicate:
                logger.debug(
                    "Alert deduplicated: %s/%s/%s",
                    alert.subject_type,
                    alert.subject_id or alert.theme_id,
                    alert.trigger_type,
                )
            else:
                fresh.append(alert)

        limited = {
            severity: await self._is_rate_limited(severity)
            for severity in {a.severity for a in fresh}
        }
        passed: list[Alert] = []
        for alert in fresh:
            if limited[alert.severity]:
                logger.debug("Alert rate limited: %s severity", alert.severity)
            else:
                passed.append(alert)
        return passed

    async def _enrich_evidence(self, alerts: list[Alert]) -> None:
        """Attach contributing-document evidence to theme-metric alerts.

        No-op unless an attribution service is wired; only triggers whose cause
        decomposes into documents are enriched. Each theme is attributed once
        (a few themes at a time) and shared by its alerts. Best-effort: a
        failure leaves that theme's alerts un-enriched rather than blocking them.
        """
        if self._attribution is None:
            return
        from src.alerts.evidence import EVIDENCE_TRIGGER_TYPES, document_evidence_payload

        eligible = [a for a in alerts if a.trigger_type in EVIDENCE_TRIGGER_TYPES]
        theme_ids = list(dict.fromkeys(a.theme_id for a in eligible))

        bound = asyncio.Semaphore(_EVIDENCE_CONCURRENCY)

        async def evidence_for(theme_id: str) -> dict[str, Any] | None:
            try:
                async with bound:
                    contributions = await self._attribution.attribute_theme(
                        theme_id,
                        window_days=self._config.evidence_window_days,
                        limit=self._config.evidence_top_k,
                    )
            except Exception as e:
                logger.warning("Evidence enrichment failed for theme %s: %s", theme_id, e)
                return None
            return document_evidence_payload(
                contributions, window_days=self._config.evidence_window_days
            )

        payloads = dict(
            zip(
                theme_ids,
                await asyncio.gather(*(evidence_for(tid) for tid in theme_ids)),
                strict=True,
            )
        )
        for alert in eligible:
            if payloads[alert.theme_id] is not None:
                alert.supporting_evidence = payloads[alert.theme_id]

    async def generate_alerts(
        self,
        themes: list[Theme],
        today_metrics_map: dict[str, ThemeMetrics],
        yesterday_metrics_map: dict[str, ThemeMetrics],
        lifecycle_transitions: list[LifecycleTransition] | None = None,
        new_theme_ids: list[str] | None = None,
    ) -> list[Alert]:
        """Main entry point: evaluate all triggers, filter, and persist.

        Called by Phase 12 of the daily clustering job.

        Args:
            themes: All current themes.
            today_metrics_map: Today's metrics keyed by theme_id.
            yesterday_metrics_map: Yesterday's metrics keyed by theme_id.
            lifecycle_transitions: Detected transitions from Phase 11.
            new_theme_ids: Theme IDs created in Phase 9.

        Returns:
            List of persisted alerts.
        """
        lifecycle_transitions = lifecycle_transitions or []
        new_theme_ids = new_theme_ids or []

        candidates: list[Alert] = []

        # Metric-based triggers per theme
        theme_map = {t.theme_id: t for t in themes}
        for theme in themes:
            today = today_metrics_map.get(theme.theme_id)
            if today is None:
                continue

            yesterday = yesterday_metrics_map.get(theme.theme_id)
            alerts = check_all_triggers(theme, today, yesterday, self._config)
            candidates.extend(alerts)

        # Lifecycle transition triggers
        for transition in lifecycle_transitions:
            theme = theme_map.get(transition.theme_id)
            theme_name = theme.name if theme else transition.theme_id
            alert = check_lifecycle_change(transition, theme_name, self._config)
            if alert is not None:
                candidates.append(alert)

        # New theme triggers
        for tid in new_theme_ids:
            theme = theme_map.get(tid)
            theme_name = theme.name if theme else tid
            candidates.append(check_new_theme(tid, theme_name))

        # Filter: dedup + rate limit
        filtered = await self._filter_alerts(candidates)

        # Enrich survivors with supporting evidence (only ones we'll persist).
        await self._enrich_evidence(filtered)

        # Persist
        if filtered:
            persisted = await self._alert_repo.create_batch(filtered)
            logger.info(
                "Alerts generated: %d candidates, %d filtered, %d persisted",
                len(candidates),
                len(filtered),
                len(persisted),
            )

            # Dispatch notifications (never blocks alert persistence)
            if self._dispatcher is not None and persisted:
                try:
                    await self._dispatcher.dispatch_batch(persisted)
                except Exception as e:
                    logger.error("Notification dispatch failed: %s", e)

            # Broadcast to WebSocket clients via Redis pub/sub
            if self._redis is not None and persisted:
                from src.alerts.broadcaster import AlertBroadcaster

                await AlertBroadcaster.publish_batch(self._redis, persisted)

            return persisted

        logger.info(
            "Alert generation: %d candidates, all filtered out",
            len(candidates),
        )
        return []

    async def publish_alerts(self, alerts: list[Alert]) -> list[Alert]:
        """Persist and dispatch arbitrary alerts through the shared pipeline."""
        filtered = await self._filter_alerts(alerts)

        if not filtered:
            return []

        persisted = await self._alert_repo.create_batch(filtered)

        if self._dispatcher is not None and persisted:
            try:
                await self._dispatcher.dispatch_batch(persisted)
            except Exception as e:
                logger.error("Notification dispatch failed: %s", e)

        if self._redis is not None and persisted:
            from src.alerts.broadcaster import AlertBroadcaster

            await AlertBroadcaster.publish_batch(self._redis, persisted)

        return persisted
