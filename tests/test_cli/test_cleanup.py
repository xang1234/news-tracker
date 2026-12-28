"""`news-tracker cleanup` on Postgres: bounded DELETE statements, same rows, same cascades."""

import asyncio
import functools
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from src.cli import main
from src.storage.database import Database
from src.storage.migrations import apply_migrations

# Records how many documents each DELETE statement removed.
_LOG_STATEMENTS = """
    CREATE TABLE cleanup_stmt_log (n int);
    CREATE FUNCTION cleanup_log_stmt() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN INSERT INTO cleanup_stmt_log SELECT count(*) FROM old_rows; RETURN NULL; END $$;
    CREATE TRIGGER cleanup_log_stmt AFTER DELETE ON documents
        REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION cleanup_log_stmt();
"""
_TEARDOWN = """
    DROP TRIGGER IF EXISTS cleanup_log_stmt ON documents;
    DROP FUNCTION IF EXISTS cleanup_log_stmt();
    DROP TABLE IF EXISTS cleanup_stmt_log;
    DELETE FROM documents WHERE id LIKE 'clean\\_%';
"""
_OLD = 10_001  # one more than a batch
_SEED = f"""
    INSERT INTO documents (id, platform, timestamp, author_id, author_name, content)
    SELECT 'clean_old_' || i, 'news', TIMESTAMPTZ '2000-01-01' + i * INTERVAL '1 second',
           'a', 'a', 'c'
    FROM generate_series(1, {_OLD}) AS i;
    INSERT INTO documents (id, platform, timestamp, author_id, author_name, content)
    VALUES ('clean_new', 'news', NOW() - INTERVAL '1 day', 'a', 'a', 'c');
    INSERT INTO document_dedup_signatures (document_id, canonical_document_id, exact_fingerprint)
    VALUES ('clean_old_1', 'clean_old_1', 'clean_fp_old'),
           ('clean_new', 'clean_new', 'clean_fp_new');
"""


def _sql(pg_url: str, sql: str, fetch: str | None = None):
    async def run():
        db = Database(database_url=pg_url)
        await db.connect()
        try:
            await apply_migrations(db)
            await db.execute(sql)
            return await db.fetchrow(fetch) if fetch else None
        finally:
            await db.close()

    loop = asyncio.new_event_loop()  # not asyncio.run: it clears the main thread's loop
    try:
        return loop.run_until_complete(run())
    finally:
        loop.close()


@pytest.mark.integration
def test_cleanup_deletes_in_bounded_batches(pg_url):
    _sql(pg_url, _TEARDOWN + _LOG_STATEMENTS + _SEED)
    try:
        with patch(
            "src.storage.database.Database", functools.partial(Database, database_url=pg_url)
        ):
            result = CliRunner().invoke(main, ["cleanup", "--days", "3650"])
        row = _sql(
            pg_url,
            "SELECT 1",
            """SELECT
                (SELECT max(n) FROM cleanup_stmt_log) AS largest,
                (SELECT count(*) FROM cleanup_stmt_log WHERE n > 0) AS statements,
                (SELECT count(*) FROM documents WHERE id LIKE 'clean\\_old\\_%') AS old_left,
                (SELECT count(*) FROM documents WHERE id = 'clean_new') AS new_left,
                (SELECT array_agg(document_id ORDER BY document_id)
                 FROM document_dedup_signatures WHERE document_id LIKE 'clean\\_%') AS sigs""",
        )
    finally:
        _sql(pg_url, _TEARDOWN)

    assert result.exit_code == 0, result.output
    assert f"Deleted {_OLD} documents" in result.output
    assert row["largest"] <= 10_000 and row["statements"] == 2
    assert (row["old_left"], row["new_left"]) == (0, 1)
    assert row["sigs"] == ["clean_new"]  # the old doc's signature cascaded with it
