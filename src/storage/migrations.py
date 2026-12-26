"""Schema migration runner for News Tracker."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from src.storage.database import Database

logger = logging.getLogger(__name__)

_MIGRATION_NAME_RE = re.compile(r"^(?P<version>\d{3})_.+\.sql$")
_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"
_MIGRATION_LOCK_ID = 873541
# Serializes no-transaction migrations. A separate key, taken by polling, so no
# runner waits for it while holding a snapshot: CREATE INDEX CONCURRENTLY waits
# for every older snapshot, so a runner blocked on its lock would deadlock it.
_NO_TRANSACTION_LOCK_ID = 873542
_LOCK_POLL_SECONDS = 0.5
# Bounds each no-transaction statement and the wait for its lock. A concurrent
# index build on a big table outlasts the pool's 60 s command_timeout, and
# asyncpg reads timeout=None as that 60 s.
_DDL_TIMEOUT_SECONDS = 3600.0
# First line of a migration that must run outside a transaction block
# (``CREATE INDEX CONCURRENTLY``). Its statements run one at a time, split on
# ``;``, so such a file must not put ``;`` or ``--`` inside a literal, and each
# statement must be safe to rerun: a failure leaves the earlier ones applied.
_NO_TRANSACTION_MARKER = "-- migrate: no-transaction"
_CONCURRENT_INDEX_RE = re.compile(
    r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+CONCURRENTLY\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(\w+)\s+ON\s+(?:(\w+)\.)?\w+",
    re.IGNORECASE,
)
_SAME_VERSION_PRIORITIES = {
    "001_initial_schema.sql": 0,
    "001_embedding_vector_768.sql": 1,
}


class MigrationSession(Protocol):
    async def execute(self, query: str, *args: object, timeout: float | None = None) -> str: ...

    async def fetch(self, query: str, *args: object) -> list[object]: ...

    async def fetchval(self, query: str, *args: object) -> object: ...


@dataclass(frozen=True)
class Migration:
    """Versioned SQL migration."""

    version: int
    name: str
    path: Path


def list_migrations() -> list[Migration]:
    """List all versioned SQL migrations in deterministic order."""
    migrations: list[Migration] = []
    for path in _MIGRATIONS_DIR.glob("*.sql"):
        match = _MIGRATION_NAME_RE.match(path.name)
        if match is None:
            raise ValueError(
                f"Invalid migration filename '{path.name}'; expected NNN_description.sql",
            )
        migrations.append(
            Migration(
                version=int(match.group("version")),
                name=path.name,
                path=path,
            )
        )
    return sorted(migrations, key=_migration_sort_key)


def _migration_sort_key(migration: Migration) -> tuple[int, int, str]:
    return (
        migration.version,
        _SAME_VERSION_PRIORITIES.get(migration.name, 100),
        migration.name,
    )


async def apply_migrations(db: Database) -> list[str]:
    """Apply pending migrations and return the filenames that were executed.

    Pending migrations run in order inside one transaction. A migration marked
    no-transaction ends that batch: the batch commits, the marked file runs on
    its own, and the rest continue in a new transaction.
    """
    await _ensure_schema_migrations_table(db)

    executed: list[str] = []
    while True:
        outside = await _apply_transactional_batch(db, executed)
        if outside is None:
            return executed
        if await _apply_outside_transaction(db, outside):
            executed.append(outside.name)


async def _apply_transactional_batch(db: Database, executed: list[str]) -> Migration | None:
    """Apply pending migrations up to the first no-transaction one, which is returned."""
    migrations = list_migrations()
    async with db.transaction() as conn:
        await conn.execute("SELECT pg_advisory_xact_lock($1)", _MIGRATION_LOCK_ID)
        applied = await _get_applied_migrations(conn)
        pending = [migration for migration in migrations if migration.name not in applied]
        if await _has_existing_schema(conn):
            skipped = await _skip_satisfied_legacy_migrations(conn, pending)
            if skipped:
                applied.update(skipped)
                logger.info(
                    "Marked satisfied legacy migrations as applied",
                    extra={"count": len(skipped)},
                )

        for migration in migrations:
            if migration.name in applied:
                continue

            sql = migration.path.read_text(encoding="utf-8")
            if sql.startswith(_NO_TRANSACTION_MARKER):
                return migration
            await conn.execute(sql)
            await _mark_migrations_applied(conn, [migration.name])
            applied.add(migration.name)
            executed.append(migration.name)
            logger.info("Applied migration %s", migration.name)

    return None


async def _apply_outside_transaction(db: Database, migration: Migration) -> bool:
    """Run a no-transaction migration one statement at a time.

    Runners take turns on a polled session lock. Returns False when another
    runner applied the migration first.
    """
    async with db.acquire() as conn:
        await _take_no_transaction_lock(conn, migration)
        try:
            if migration.name in await _get_applied_migrations(conn):
                return False
            sql = re.sub(r"--[^\n]*", "", migration.path.read_text(encoding="utf-8"))
            for statement in (s.strip() for s in sql.split(";")):
                if statement:
                    await _drop_invalid_index(conn, statement)
                    await conn.execute(statement, timeout=_DDL_TIMEOUT_SECONDS)
            await _mark_migrations_applied(conn, [migration.name])
        finally:
            try:
                await conn.execute("SELECT pg_advisory_unlock($1)", _NO_TRANSACTION_LOCK_ID)
            except Exception:
                # Never mask the migration's own error. A lost connection took the
                # lock with it, and the pool's reset query unlocks a live one.
                logger.warning("Could not release the migration lock", exc_info=True)
    logger.info("Applied migration %s outside a transaction", migration.name)
    return True


async def _take_no_transaction_lock(session: MigrationSession, migration: Migration) -> None:
    deadline = time.monotonic() + _DDL_TIMEOUT_SECONDS
    waiting = False
    while not await session.fetchval("SELECT pg_try_advisory_lock($1)", _NO_TRANSACTION_LOCK_ID):
        if not waiting:
            logger.warning("Waiting for another runner to finish %s", migration.name)
            waiting = True
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Gave up after {_DDL_TIMEOUT_SECONDS:.0f} s waiting to apply {migration.name}"
            )
        await asyncio.sleep(_LOCK_POLL_SECONDS)


async def _drop_invalid_index(session: MigrationSession, statement: str) -> None:
    """Drop the INVALID index a failed ``CREATE INDEX CONCURRENTLY`` left behind.

    ``IF NOT EXISTS`` would otherwise keep the broken index forever.
    """
    match = _CONCURRENT_INDEX_RE.match(statement)
    if match is None:
        return
    index = f"{match.group(2) or 'public'}.{match.group(1)}"
    invalid = await session.fetchval(
        "SELECT NOT indisvalid FROM pg_index WHERE indexrelid = to_regclass($1)",
        index,
    )
    if invalid:
        logger.warning("Rebuilding invalid index %s", index)
        await session.execute(
            f"DROP INDEX CONCURRENTLY IF EXISTS {index}", timeout=_DDL_TIMEOUT_SECONDS
        )


async def _ensure_schema_migrations_table(db: Database) -> None:
    async with db.transaction() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                migration_name TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )


async def _get_applied_migrations(session: MigrationSession) -> set[str]:
    rows = await session.fetch("SELECT migration_name FROM schema_migrations")
    return {str(row["migration_name"]) for row in rows}


async def _has_existing_schema(session: MigrationSession) -> bool:
    return bool(
        await session.fetchval(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name <> 'schema_migrations'
            )
            """
        )
    )


async def _skip_satisfied_legacy_migrations(
    session: MigrationSession,
    migrations: list[Migration],
) -> set[str]:
    skipped: set[str] = set()

    for migration in migrations:
        if await _legacy_migration_is_satisfied(session, migration.name):
            await _mark_migrations_applied(session, [migration.name])
            skipped.add(migration.name)

    return skipped


async def _legacy_migration_is_satisfied(session: MigrationSession, migration_name: str) -> bool:
    if migration_name == "001_initial_schema.sql":
        return await _table_exists(session, "documents") and await _table_exists(
            session,
            "processing_metrics",
        )
    if migration_name == "001_embedding_vector_768.sql":
        return await _table_exists(session, "documents")
    if migration_name == "002_add_minilm_embedding.sql":
        return await _column_exists(session, "documents", "embedding_minilm")
    if migration_name == "003_add_authority_score.sql":
        return await _column_exists(session, "documents", "authority_score")
    if migration_name == "004_add_themes_and_metrics.sql":
        return await _table_exists(session, "themes") and await _table_exists(
            session,
            "theme_metrics",
        )
    return False


async def _table_exists(session: MigrationSession, table_name: str) -> bool:
    return bool(
        await session.fetchval(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name = $1
            )
            """,
            table_name,
        )
    )


async def _column_exists(
    session: MigrationSession,
    table_name: str,
    column_name: str,
) -> bool:
    return bool(
        await session.fetchval(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = $1
                  AND column_name = $2
            )
            """,
            table_name,
            column_name,
        )
    )


async def _mark_migrations_applied(
    session: MigrationSession,
    migration_names: Iterable[str],
) -> None:
    for migration_name in migration_names:
        await session.execute(
            """
            INSERT INTO schema_migrations (migration_name)
            VALUES ($1)
            ON CONFLICT (migration_name) DO NOTHING
            """,
            migration_name,
        )
