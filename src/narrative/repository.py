"""Repository helpers for narrative momentum."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from src.narrative.schemas import NarrativeRun, NarrativeRunBucket, NarrativeSignalState
from src.storage.database import Database

_NARRATIVE_RUN_COLUMNS_WITHOUT_CENTROID = (
    "run_id, theme_id, status, label, started_at, last_document_at, "
    "closed_at, doc_count, platform_first_seen, ticker_counts, "
    "avg_sentiment, avg_authority, platform_count, "
    "current_rate_per_hour, current_acceleration, conviction_score, "
    "last_signal_at, metadata, created_at, updated_at"
)
_NARRATIVE_RUN_COLUMNS_WITHOUT_CENTROID_ALIASED = ", ".join(
    f"nr.{col.strip()}" for col in _NARRATIVE_RUN_COLUMNS_WITHOUT_CENTROID.split(",")
)


class NarrativeRepository:
    """Repository for narrative runs, buckets, and signal state."""

    def __init__(self, database: Database) -> None:
        self._db = database

    async def get_by_id(
        self,
        run_id: str,
        *,
        include_centroid: bool = True,
    ) -> NarrativeRun | None:
        columns = "*" if include_centroid else _NARRATIVE_RUN_COLUMNS_WITHOUT_CENTROID
        row = await self._db.fetchrow(
            f"SELECT {columns} FROM narrative_runs WHERE run_id = $1",
            run_id,
        )
        return _row_to_run(row) if row else None

    async def get_candidate_runs(
        self,
        theme_id: str,
        statuses: list[str] | None = None,
        limit: int = 5,
    ) -> list[NarrativeRun]:
        statuses = statuses or ["active", "cooling"]
        rows = await self._db.fetch(
            """
            SELECT * FROM narrative_runs
            WHERE theme_id = $1
              AND status = ANY($2::text[])
            ORDER BY last_document_at DESC
            LIMIT $3
            """,
            theme_id,
            statuses,
            limit,
        )
        return [_row_to_run(row) for row in rows]

    async def list_theme_runs(
        self,
        theme_id: str,
        status: str | None = None,
        limit: int = 20,
        *,
        include_centroid: bool = True,
    ) -> list[NarrativeRun]:
        columns = "*" if include_centroid else _NARRATIVE_RUN_COLUMNS_WITHOUT_CENTROID
        if status is None:
            rows = await self._db.fetch(
                f"""
                SELECT {columns} FROM narrative_runs
                WHERE theme_id = $1
                ORDER BY updated_at DESC
                LIMIT $2
                """,
                theme_id,
                limit,
            )
        else:
            rows = await self._db.fetch(
                f"""
                SELECT {columns} FROM narrative_runs
                WHERE theme_id = $1 AND status = $2
                ORDER BY updated_at DESC
                LIMIT $3
                """,
                theme_id,
                status,
                limit,
            )
        return [_row_to_run(row) for row in rows]

    async def list_global_momentum(
        self,
        limit: int = 20,
        *,
        include_centroid: bool = True,
    ) -> list[dict[str, Any]]:
        columns = "nr.*" if include_centroid else _NARRATIVE_RUN_COLUMNS_WITHOUT_CENTROID_ALIASED
        rows = await self._db.fetch(
            f"""
            SELECT {columns}, t.name AS theme_name
            FROM narrative_runs nr
            JOIN themes t ON t.theme_id = nr.theme_id
            WHERE nr.status IN ('active', 'cooling')
            ORDER BY nr.conviction_score DESC, nr.current_rate_per_hour DESC, nr.updated_at DESC
            LIMIT $1
            """,
            limit,
        )
        return [
            {
                "run": _row_to_run(row),
                "theme_name": row["theme_name"],
            }
            for row in rows
        ]

    async def get_run_documents(
        self,
        run_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        rows = await self._db.fetch(
            """
            SELECT d.id, d.platform, d.title, LEFT(d.content, 300) AS content_preview,
                   d.url, d.author_name, d.tickers, d.authority_score, d.sentiment,
                   d.timestamp, nrd.similarity, nrd.assigned_at
            FROM narrative_run_documents nrd
            JOIN documents d ON d.id = nrd.document_id
            WHERE nrd.run_id = $1
            ORDER BY nrd.assigned_at DESC
            LIMIT $2
            """,
            run_id,
            limit,
        )
        return [_row_to_run_document(row) for row in rows]

    async def get_run_documents_batch(
        self,
        run_ids: list[str],
        limit_per_run: int = 8,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch top recent documents per run in a single batched query.

        Ranks ``narrative_run_documents`` before joining ``documents`` and
        truncates ``content`` to 300 chars in SQL.
        """
        result: dict[str, list[dict[str, Any]]] = {rid: [] for rid in run_ids}
        if not run_ids or limit_per_run <= 0:
            return result

        rows = await self._db.fetch(
            """
            WITH ranked_nrd AS (
                SELECT run_id, document_id, similarity, assigned_at,
                       ROW_NUMBER() OVER (
                           PARTITION BY run_id
                           ORDER BY assigned_at DESC
                       ) AS rn
                FROM narrative_run_documents
                WHERE run_id = ANY($1::text[])
            )
            SELECT r.run_id, d.id, d.platform, d.title,
                   LEFT(d.content, 300) AS content_preview,
                   d.url, d.author_name, d.tickers, d.authority_score,
                   d.sentiment, d.timestamp, r.similarity, r.assigned_at
            FROM ranked_nrd r
            JOIN documents d ON d.id = r.document_id
            WHERE r.rn <= $2
            ORDER BY r.run_id, r.rn ASC
            """,
            run_ids,
            limit_per_run,
        )
        for row in rows:
            result.setdefault(row["run_id"], []).append(_row_to_run_document(row))
        return result

    async def get_recent_buckets(
        self,
        run_id: str,
        limit: int = 72,
    ) -> list[NarrativeRunBucket]:
        rows = await self._db.fetch(
            """
            SELECT * FROM narrative_run_buckets
            WHERE run_id = $1
            ORDER BY bucket_start DESC
            LIMIT $2
            """,
            run_id,
            limit,
        )
        buckets = [_row_to_bucket(row) for row in rows]
        return list(reversed(buckets))

    async def get_recent_buckets_batch(
        self,
        run_ids: list[str],
        limit_per_run: int = 12,
    ) -> dict[str, list[NarrativeRunBucket]]:
        """Fetch the latest ``limit_per_run`` buckets per run in ascending order."""
        result: dict[str, list[NarrativeRunBucket]] = {rid: [] for rid in run_ids}
        if not run_ids or limit_per_run <= 0:
            return result

        rows = await self._db.fetch(
            """
            SELECT run_id, bucket_start, doc_count, platform_counts, ticker_counts,
                   sentiment_sum, sentiment_weight, sentiment_confidence_sum,
                   sentiment_doc_count, authority_sum,
                   high_authority_sentiment_sum, high_authority_weight,
                   high_authority_doc_count, low_authority_sentiment_sum,
                   low_authority_weight, low_authority_doc_count
            FROM (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY run_id
                           ORDER BY bucket_start DESC
                       ) AS rn
                FROM narrative_run_buckets
                WHERE run_id = ANY($1::text[])
            ) sub
            WHERE rn <= $2
            ORDER BY run_id, bucket_start ASC
            """,
            run_ids,
            limit_per_run,
        )
        for row in rows:
            result.setdefault(row["run_id"], []).append(_row_to_bucket(row))
        return result

    async def get_signal_states(self, run_id: str) -> dict[str, NarrativeSignalState]:
        rows = await self._db.fetch(
            """
            SELECT * FROM narrative_signal_state
            WHERE run_id = $1
            """,
            run_id,
        )
        return {row["trigger_type"]: _row_to_signal_state(row) for row in rows}

    async def get_recent_alerts(
        self,
        run_id: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        rows = await self._db.fetch(
            """
            SELECT alert_id, trigger_type, severity, title, message,
                   conviction_score, created_at, trigger_data
            FROM alerts
            WHERE subject_type = 'narrative_run'
              AND subject_id = $1
            ORDER BY created_at DESC
            LIMIT $2
            """,
            run_id,
            limit,
        )
        return [_row_to_alert(row) for row in rows]

    async def get_recent_alerts_batch(
        self,
        run_ids: list[str],
        limit_per_run: int = 3,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch top recent narrative_run alerts per run in a single query."""
        result: dict[str, list[dict[str, Any]]] = {rid: [] for rid in run_ids}
        if not run_ids or limit_per_run <= 0:
            return result

        rows = await self._db.fetch(
            """
            SELECT alert_id, subject_id, trigger_type, severity, title, message,
                   conviction_score, created_at, trigger_data
            FROM (
                SELECT alert_id, subject_id, trigger_type, severity, title, message,
                       conviction_score, created_at, trigger_data,
                       ROW_NUMBER() OVER (
                           PARTITION BY subject_id
                           ORDER BY created_at DESC, alert_id DESC
                       ) AS rn
                FROM alerts
                WHERE subject_type = 'narrative_run'
                  AND subject_id = ANY($1::text[])
            ) sub
            WHERE rn <= $2
            ORDER BY subject_id, rn ASC
            """,
            run_ids,
            limit_per_run,
        )
        for row in rows:
            result.setdefault(row["subject_id"], []).append(_row_to_alert(row))
        return result


def _parse_vector(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(np.float32)
    if isinstance(value, list):
        return np.array(value, dtype=np.float32)
    if isinstance(value, str):
        stripped = value.strip("[]")
        if not stripped:
            return np.zeros(768, dtype=np.float32)
        return np.array([float(x) for x in stripped.split(",")], dtype=np.float32)
    return np.zeros(768, dtype=np.float32)


def _parse_json(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    return dict(value)


def _row_to_run_document(row: Any) -> dict[str, Any]:
    sentiment = row["sentiment"]
    if isinstance(sentiment, str):
        sentiment = json.loads(sentiment)
    preview = row.get("content_preview")
    if preview is None and row.get("content"):
        preview = row["content"][:300]
    return {
        "document_id": row["id"],
        "platform": row["platform"],
        "title": row["title"],
        "content_preview": preview or None,
        "url": row["url"],
        "author_name": row["author_name"],
        "tickers": row["tickers"] or [],
        "authority_score": row["authority_score"],
        "sentiment": sentiment,
        "timestamp": row["timestamp"],
        "similarity": row["similarity"],
        "assigned_at": row["assigned_at"],
    }


def _row_to_alert(row: Any) -> dict[str, Any]:
    data = row["trigger_data"]
    if isinstance(data, str):
        data = json.loads(data)
    return {
        "alert_id": row["alert_id"],
        "trigger_type": row["trigger_type"],
        "severity": row["severity"],
        "title": row["title"],
        "message": row["message"],
        "conviction_score": row["conviction_score"],
        "created_at": row["created_at"],
        "trigger_data": data,
    }


def _row_to_run(row: Any) -> NarrativeRun:
    raw_centroid = row.get("centroid")
    centroid = (
        _parse_vector(raw_centroid)
        if raw_centroid is not None
        else np.empty(0, dtype=np.float32)
    )
    return NarrativeRun(
        run_id=row["run_id"],
        theme_id=row["theme_id"],
        status=row["status"],
        centroid=centroid,
        label=row["label"],
        started_at=row["started_at"],
        last_document_at=row["last_document_at"],
        closed_at=row.get("closed_at"),
        doc_count=row["doc_count"],
        platform_first_seen=_parse_json(row.get("platform_first_seen")),
        ticker_counts={k: int(v) for k, v in _parse_json(row.get("ticker_counts")).items()},
        avg_sentiment=float(row.get("avg_sentiment") or 0.0),
        avg_authority=float(row.get("avg_authority") or 0.0),
        platform_count=int(row.get("platform_count") or 0),
        current_rate_per_hour=float(row.get("current_rate_per_hour") or 0.0),
        current_acceleration=float(row.get("current_acceleration") or 0.0),
        conviction_score=float(row.get("conviction_score") or 0.0),
        last_signal_at=row.get("last_signal_at"),
        metadata=_parse_json(row.get("metadata")),
        created_at=row.get("created_at") or row["started_at"],
        updated_at=row.get("updated_at") or row["last_document_at"],
    )


def _row_to_bucket(row: Any) -> NarrativeRunBucket:
    return NarrativeRunBucket(
        run_id=row["run_id"],
        bucket_start=row["bucket_start"],
        doc_count=int(row.get("doc_count") or 0),
        platform_counts={k: int(v) for k, v in _parse_json(row.get("platform_counts")).items()},
        ticker_counts={k: int(v) for k, v in _parse_json(row.get("ticker_counts")).items()},
        sentiment_sum=float(row.get("sentiment_sum") or 0.0),
        sentiment_weight=float(row.get("sentiment_weight") or 0.0),
        sentiment_confidence_sum=float(row.get("sentiment_confidence_sum") or 0.0),
        sentiment_doc_count=int(row.get("sentiment_doc_count") or 0),
        authority_sum=float(row.get("authority_sum") or 0.0),
        high_authority_sentiment_sum=float(row.get("high_authority_sentiment_sum") or 0.0),
        high_authority_weight=float(row.get("high_authority_weight") or 0.0),
        high_authority_doc_count=int(row.get("high_authority_doc_count") or 0),
        low_authority_sentiment_sum=float(row.get("low_authority_sentiment_sum") or 0.0),
        low_authority_weight=float(row.get("low_authority_weight") or 0.0),
        low_authority_doc_count=int(row.get("low_authority_doc_count") or 0),
    )


def _row_to_signal_state(row: Any) -> NarrativeSignalState:
    return NarrativeSignalState(
        run_id=row["run_id"],
        trigger_type=row["trigger_type"],
        state=row["state"],
        last_score=float(row.get("last_score") or 0.0),
        last_alert_at=row.get("last_alert_at"),
        last_transition_at=row["last_transition_at"],
        cooldown_until=row.get("cooldown_until"),
        metadata=_parse_json(row.get("metadata")),
    )
