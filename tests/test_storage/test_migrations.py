"""Tests for the schema migration runner."""

from __future__ import annotations

import itertools
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from src.storage.migrations import (
    _DDL_TIMEOUT_SECONDS,
    Migration,
    _drop_invalid_index,
    apply_migrations,
    list_migrations,
)

_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


class RecordingDatabase:
    """Small async DB stub for migration-runner tests."""

    def __init__(
        self,
        *,
        tables: set[str] | None = None,
        columns: dict[str, set[str]] | None = None,
    ) -> None:
        self.tables = set(tables or set())
        self.columns = {
            table: set(table_columns) for table, table_columns in (columns or {}).items()
        }
        self.applied_migrations: set[str] = set()
        self.executed_sql: list[str] = []
        # (in_transaction, sql) for every statement, and indexes pg_index marks invalid
        self.statements: list[tuple[bool, str]] = []
        self.invalid_indexes: set[str] = set()
        self.on_acquire = lambda: None
        self.try_lock_results: Iterator[bool] = iter(())
        self.lock_attempts = 0
        # timeout passed with each statement, and errors raised by statements
        # containing a key
        self.timeouts: dict[str, float | None] = {}
        self.fail_on: dict[str, Exception] = {}

    async def execute(self, query: str, *args: object) -> str:
        self.executed_sql.append(query)
        if "CREATE TABLE IF NOT EXISTS schema_migrations" in query:
            self.tables.add("schema_migrations")
        return "OK"

    async def fetch(self, query: str, *args: object) -> list[dict[str, str]]:
        if "SELECT migration_name FROM schema_migrations" in query:
            return [{"migration_name": name} for name in sorted(self.applied_migrations)]
        return []

    async def fetchval(self, query: str, *args: object) -> bool:
        normalized = " ".join(query.split())
        if "FROM information_schema.tables" in normalized:
            if "table_name <> 'schema_migrations'" in normalized:
                return bool(self.tables - {"schema_migrations"})
            table_name = str(args[0])
            return table_name in self.tables
        if "FROM information_schema.columns" in normalized:
            table_name = str(args[0])
            column_name = str(args[1])
            return column_name in self.columns.get(table_name, set())
        if "indisvalid" in normalized:
            return str(args[0]) in self.invalid_indexes
        if "pg_try_advisory_lock" in normalized:
            self.lock_attempts += 1
            return next(self.try_lock_results, True)
        return False

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[RecordingConnection]:
        yield RecordingConnection(self, in_transaction=True)

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[RecordingConnection]:
        self.on_acquire()
        yield RecordingConnection(self, in_transaction=False)


class RecordingConnection:
    def __init__(self, database: RecordingDatabase, *, in_transaction: bool) -> None:
        self.database = database
        self.in_transaction = in_transaction

    async def execute(self, query: str, *args: object, timeout: float | None = None) -> str:
        self.database.executed_sql.append(query)
        self.database.statements.append((self.in_transaction, query))
        self.database.timeouts[query] = timeout
        for fragment, error in self.database.fail_on.items():
            if fragment in query:
                raise error
        if "CREATE TABLE IF NOT EXISTS schema_migrations" in query:
            self.database.tables.add("schema_migrations")
        if "INSERT INTO schema_migrations" in query:
            self.database.applied_migrations.add(str(args[0]))
        return "OK"

    async def fetch(self, query: str, *args: object) -> list[dict[str, str]]:
        return await self.database.fetch(query, *args)

    async def fetchval(self, query: str, *args: object) -> bool:
        return await self.database.fetchval(query, *args)


def _migration(name: str) -> Migration:
    return Migration(
        version=int(name.split("_", 1)[0]),
        name=name,
        path=_MIGRATIONS_DIR / name,
    )


def test_list_migrations_orders_initial_schema_before_embedding_upgrade() -> None:
    names = [migration.name for migration in list_migrations()]

    assert names.index("001_initial_schema.sql") < names.index("001_embedding_vector_768.sql")
    assert names.index("001_embedding_vector_768.sql") < names.index(
        "002_add_minilm_embedding.sql",
    )


def test_list_migrations_rejects_invalid_filenames(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "001_valid_migration.sql").write_text("-- ok", encoding="utf-8")
    (tmp_path / "bad.sql").write_text("-- bad", encoding="utf-8")

    monkeypatch.setattr("src.storage.migrations._MIGRATIONS_DIR", tmp_path)

    with pytest.raises(ValueError, match="Invalid migration filename 'bad.sql'"):
        list_migrations()


@pytest.mark.asyncio
async def test_apply_migrations_skips_only_satisfied_legacy_steps(
    monkeypatch,
) -> None:
    migration_001 = _migration("001_initial_schema.sql")
    migration_001_embedding = _migration("001_embedding_vector_768.sql")
    migration_004 = _migration("004_add_themes_and_metrics.sql")
    migration_030 = _migration("030_reconcile_embedding_schema.sql")
    db = RecordingDatabase(
        tables={"documents", "processing_metrics"},
        columns={"documents": set()},
    )

    monkeypatch.setattr(
        "src.storage.migrations.list_migrations",
        lambda: [migration_001, migration_001_embedding, migration_004, migration_030],
    )

    executed = await apply_migrations(db)  # type: ignore[arg-type]

    assert executed == [
        "004_add_themes_and_metrics.sql",
        "030_reconcile_embedding_schema.sql",
    ]
    assert db.applied_migrations == {
        "001_initial_schema.sql",
        "001_embedding_vector_768.sql",
        "004_add_themes_and_metrics.sql",
        "030_reconcile_embedding_schema.sql",
    }


@pytest.mark.asyncio
async def test_apply_migrations_repairs_partial_legacy_schema_without_blanket_baseline(
    monkeypatch,
) -> None:
    migration_001 = _migration("001_initial_schema.sql")
    migration_001_embedding = _migration("001_embedding_vector_768.sql")
    migration_004 = _migration("004_add_themes_and_metrics.sql")
    migration_006 = _migration("006_add_alerts_table.sql")
    db = RecordingDatabase(tables={"documents"})

    monkeypatch.setattr(
        "src.storage.migrations.list_migrations",
        lambda: [migration_001, migration_001_embedding, migration_004, migration_006],
    )

    executed = await apply_migrations(db)  # type: ignore[arg-type]

    assert executed == [
        "001_initial_schema.sql",
        "004_add_themes_and_metrics.sql",
        "006_add_alerts_table.sql",
    ]
    assert "001_embedding_vector_768.sql" in db.applied_migrations
    assert "006_add_alerts_table.sql" in db.applied_migrations


@pytest.mark.asyncio
async def test_apply_migrations_still_skips_destructive_legacy_step_on_rerun(
    monkeypatch,
) -> None:
    migration_001_embedding = _migration("001_embedding_vector_768.sql")
    migration_004 = _migration("004_add_themes_and_metrics.sql")
    migration_030 = _migration("030_reconcile_embedding_schema.sql")
    db = RecordingDatabase(tables={"documents", "processing_metrics"})
    db.applied_migrations.add("001_initial_schema.sql")

    monkeypatch.setattr(
        "src.storage.migrations.list_migrations",
        lambda: [migration_001_embedding, migration_004, migration_030],
    )

    executed = await apply_migrations(db)  # type: ignore[arg-type]

    assert executed == [
        "004_add_themes_and_metrics.sql",
        "030_reconcile_embedding_schema.sql",
    ]
    assert "001_embedding_vector_768.sql" in db.applied_migrations


def test_runtime_reconcile_migration_guards_platform_authority_index() -> None:
    sql = (_MIGRATIONS_DIR / "029_reconcile_runtime_schema.sql").read_text(encoding="utf-8")

    assert "idx_documents_platform_authority" in sql
    assert "information_schema.columns" in sql
    assert "column_name = 'embedding'" in sql


def test_embedding_reconcile_migration_preserves_legacy_conflict_column() -> None:
    sql = (_MIGRATIONS_DIR / "030_reconcile_embedding_schema.sql").read_text(encoding="utf-8")

    assert "RENAME COLUMN embedding TO embedding_conflict_384" in sql
    assert "DROP COLUMN embedding" not in sql


def test_embedding_reconcile_migration_recreates_platform_authority_index() -> None:
    sql = (_MIGRATIONS_DIR / "030_reconcile_embedding_schema.sql").read_text(encoding="utf-8")

    assert "CREATE INDEX IF NOT EXISTS idx_documents_platform_authority" in sql


@pytest.mark.asyncio
async def test_apply_migrations_uses_advisory_lock(monkeypatch) -> None:
    migration_001 = _migration("001_initial_schema.sql")
    db = RecordingDatabase()

    monkeypatch.setattr(
        "src.storage.migrations.list_migrations",
        lambda: [migration_001],
    )

    await apply_migrations(db)  # type: ignore[arg-type]

    assert any("pg_advisory_xact_lock" in query for query in db.executed_sql)


def _write_migrations(tmp_path: Path, files: dict[str, str]) -> list[Migration]:
    migrations = []
    for name, sql in files.items():
        (tmp_path / name).write_text(sql, encoding="utf-8")
        migrations.append(
            Migration(version=int(name.split("_", 1)[0]), name=name, path=tmp_path / name)
        )
    return migrations


_CONCURRENT_FILES = {
    "001_table.sql": "CREATE TABLE t (id int);",
    "002_indexes.sql": (
        "-- migrate: no-transaction\n"
        "-- built without blocking writes\n"
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_a ON t (id);\n"
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_b ON intel_pub.rm ((payload->>'k'));\n"
    ),
    "003_after.sql": "ALTER TABLE t ADD COLUMN v int;",
}


@pytest.mark.asyncio
async def test_no_transaction_migration_runs_each_statement_outside_a_transaction(
    tmp_path: Path, monkeypatch
) -> None:
    migrations = _write_migrations(tmp_path, _CONCURRENT_FILES)
    monkeypatch.setattr("src.storage.migrations.list_migrations", lambda: migrations)
    db = RecordingDatabase()

    executed = await apply_migrations(db)  # type: ignore[arg-type]

    assert executed == ["001_table.sql", "002_indexes.sql", "003_after.sql"]
    ddl = [
        (tx, sql)
        for tx, sql in db.statements
        if "advisory" not in sql and "schema_migrations" not in sql
    ]
    assert ddl == [
        (True, "CREATE TABLE t (id int);"),
        (False, "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_a ON t (id)"),
        (False, "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_b ON intel_pub.rm ((payload->>'k'))"),
        (True, "ALTER TABLE t ADD COLUMN v int;"),
    ]
    assert db.lock_attempts == 1
    assert [sql for tx, sql in db.statements if not tx][-1] == "SELECT pg_advisory_unlock($1)"


@pytest.mark.asyncio
async def test_no_transaction_lock_is_polled_never_awaited(tmp_path: Path, monkeypatch) -> None:
    # A runner blocked on a lock holds a snapshot, and CREATE INDEX CONCURRENTLY
    # in the lock's holder waits for every older snapshot: a blocking wait would
    # deadlock the two runners.
    migrations = _write_migrations(tmp_path, _CONCURRENT_FILES)
    monkeypatch.setattr("src.storage.migrations.list_migrations", lambda: migrations)
    monkeypatch.setattr("src.storage.migrations._LOCK_POLL_SECONDS", 0)
    db = RecordingDatabase()
    db.try_lock_results = iter([False, False, True])

    executed = await apply_migrations(db)  # type: ignore[arg-type]

    assert executed == ["001_table.sql", "002_indexes.sql", "003_after.sql"]
    assert db.lock_attempts == 3
    assert not any("pg_advisory_lock(" in sql for sql in db.executed_sql)


@pytest.mark.asyncio
async def test_no_transaction_migration_rebuilds_an_invalid_index(
    tmp_path: Path, monkeypatch
) -> None:
    # A failed CONCURRENTLY build leaves an INVALID index that IF NOT EXISTS
    # would keep; only that one is dropped before its rebuild.
    migrations = _write_migrations(tmp_path, _CONCURRENT_FILES)
    monkeypatch.setattr("src.storage.migrations.list_migrations", lambda: migrations)
    db = RecordingDatabase()
    db.invalid_indexes = {"intel_pub.idx_b"}

    await apply_migrations(db)  # type: ignore[arg-type]

    session = [sql for tx, sql in db.statements if not tx and "advisory" not in sql]
    assert session[:3] == [
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_a ON t (id)",
        "DROP INDEX CONCURRENTLY IF EXISTS intel_pub.idx_b",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_b ON intel_pub.rm ((payload->>'k'))",
    ]


@pytest.mark.asyncio
async def test_no_transaction_migration_applied_by_another_runner_is_skipped(
    tmp_path: Path, monkeypatch
) -> None:
    migrations = _write_migrations(tmp_path, _CONCURRENT_FILES)
    monkeypatch.setattr("src.storage.migrations.list_migrations", lambda: migrations)
    db = RecordingDatabase()
    db.on_acquire = lambda: db.applied_migrations.add("002_indexes.sql")

    executed = await apply_migrations(db)  # type: ignore[arg-type]

    assert executed == ["001_table.sql", "003_after.sql"]
    assert not any("CREATE INDEX" in sql for _tx, sql in db.statements)


@pytest.mark.asyncio
async def test_no_transaction_ddl_outlasts_the_pool_command_timeout(
    tmp_path: Path, monkeypatch
) -> None:
    # The pool's command_timeout is 60 s and asyncpg reads timeout=None as that,
    # so each concurrent build and repair drop passes its own long timeout.
    migrations = _write_migrations(tmp_path, _CONCURRENT_FILES)
    monkeypatch.setattr("src.storage.migrations.list_migrations", lambda: migrations)
    db = RecordingDatabase()
    db.invalid_indexes = {"public.idx_a"}

    await apply_migrations(db)  # type: ignore[arg-type]

    ddl = {sql: t for sql, t in db.timeouts.items() if "INDEX CONCURRENTLY" in sql}
    assert len(ddl) == 3
    assert set(ddl.values()) == {_DDL_TIMEOUT_SECONDS}
    assert _DDL_TIMEOUT_SECONDS > 60


@pytest.mark.asyncio
async def test_unlock_failure_does_not_mask_the_migration_error(
    tmp_path: Path, monkeypatch
) -> None:
    # A connection lost mid-build fails the unlock too; the build's error must win.
    migrations = _write_migrations(tmp_path, _CONCURRENT_FILES)
    monkeypatch.setattr("src.storage.migrations.list_migrations", lambda: migrations)
    db = RecordingDatabase()
    db.fail_on = {
        "idx_b": RuntimeError("connection was closed in the middle of operation"),
        "pg_advisory_unlock": ConnectionError("connection is closed"),
    }

    with pytest.raises(RuntimeError, match="closed in the middle"):
        await apply_migrations(db)  # type: ignore[arg-type]
    assert "002_indexes.sql" not in db.applied_migrations


@pytest.mark.asyncio
async def test_no_transaction_lock_wait_is_bounded_and_logged(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    migrations = _write_migrations(tmp_path, _CONCURRENT_FILES)
    monkeypatch.setattr("src.storage.migrations.list_migrations", lambda: migrations)
    monkeypatch.setattr("src.storage.migrations._LOCK_POLL_SECONDS", 0)
    monkeypatch.setattr("src.storage.migrations._DDL_TIMEOUT_SECONDS", 0)
    db = RecordingDatabase()
    db.try_lock_results = itertools.repeat(False)

    with pytest.raises(TimeoutError, match="002_indexes.sql"):
        await apply_migrations(db)  # type: ignore[arg-type]

    assert "Waiting for another runner to finish 002_indexes.sql" in caplog.text
    session = [sql for tx, sql in db.statements if not tx]
    assert session == []  # no build, and no unlock of a lock it never took


@pytest.mark.parametrize(
    ("statement", "index"),
    [
        ("CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_a ON t (id)", "public.idx_a"),
        ("CREATE INDEX CONCURRENTLY idx_a ON t (id)", "public.idx_a"),
        (
            "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS idx_u ON intel_pub.rm (k)",
            "intel_pub.idx_u",
        ),
        ("create  index\n  concurrently idx_l on intel_pub.rm using gin (k)", "intel_pub.idx_l"),
    ],
)
@pytest.mark.asyncio
async def test_invalid_index_is_dropped_for_every_concurrent_build_form(
    statement: str, index: str
) -> None:
    db = RecordingDatabase()
    db.invalid_indexes = {index}

    await _drop_invalid_index(RecordingConnection(db, in_transaction=False), statement)

    assert db.executed_sql == [f"DROP INDEX CONCURRENTLY IF EXISTS {index}"]
