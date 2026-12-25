"""Structural checks for the performance index migration."""

import re
from pathlib import Path

from src.storage.migrations import _CONCURRENT_INDEX_RE, list_migrations

MIGRATION_PATH = Path(__file__).resolve().parents[2] / "migrations" / "048_performance_indexes.sql"


def _statements() -> list[str]:
    sql = re.sub(r"--[^\n]*", "", MIGRATION_PATH.read_text(encoding="utf-8"))
    return [s.strip() for s in sql.split(";") if s.strip()]


def test_runs_after_047() -> None:
    names = [m.name for m in list_migrations()]
    assert names.index("048_performance_indexes.sql") == (
        names.index("047_deactivate_pruned_sources.sql") + 1
    )


def test_every_statement_is_an_idempotent_concurrent_index_build() -> None:
    # Concurrent builds cannot run in a transaction block; the marker makes the
    # runner execute this file statement by statement instead.
    assert MIGRATION_PATH.read_text(encoding="utf-8").startswith("-- migrate: no-transaction\n")
    statements = _statements()
    assert len(statements) == 11
    for statement in statements:
        assert statement.startswith("CREATE INDEX CONCURRENTLY IF NOT EXISTS "), statement
        assert _CONCURRENT_INDEX_RE.match(statement), statement


def test_indexes_match_the_queries_that_need_them() -> None:
    sql = " ".join(" ".join(_statements()).split())
    assert "ON documents USING GIN (theme_ids)" in sql
    assert "WHERE embedding IS NULL AND status = 'active'" in sql
    # The list pre-filter looks versions up by the same dedupe expression it selects.
    assert "((COALESCE(NULLIF(payload->>'assertion_id', ''), object_id)))" in sql
    assert "((COALESCE(NULLIF(payload->>'claim_id', ''), object_id)))" in sql
    assert "USING GIN ((payload->'links') jsonb_path_ops)" in sql
