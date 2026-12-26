"""Tests for ClusteringWorker real-time theme assignment."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.clustering.config import ClusteringConfig
from src.clustering.worker import ClusteringWorker

# ── Fixtures ──────────────────────────────────────────────


@pytest.fixture
def config():
    return ClusteringConfig(
        similarity_threshold_assign=0.75,
        centroid_learning_rate=0.01,
    )


@pytest.fixture
def mock_queue():
    q = AsyncMock()
    q.ack = AsyncMock()
    q.nack = AsyncMock()
    q.connect = AsyncMock()
    q.close = AsyncMock()
    q.health_check = AsyncMock(return_value=True)
    q.get_pending_count = AsyncMock(return_value=0)
    return q


@pytest.fixture
def mock_database():
    db = AsyncMock()
    db.connect = AsyncMock()
    db.close = AsyncMock()
    db.execute = AsyncMock()
    db.health_check = AsyncMock(return_value=True)

    @asynccontextmanager
    async def transaction():
        yield "conn"

    db.transaction = transaction
    return db


@pytest.fixture
def mock_doc_repo():
    return AsyncMock()


@pytest.fixture
def mock_theme_repo():
    return AsyncMock()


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
    r.set = AsyncMock(return_value=True)
    r.delete = AsyncMock()
    r.close = AsyncMock()
    r.pipeline = MagicMock(side_effect=lambda transaction=False: _Pipeline(r))
    return r


@pytest.fixture
def worker(config, mock_queue, mock_database, mock_doc_repo, mock_theme_repo, mock_redis):
    w = ClusteringWorker(
        queue=mock_queue,
        database=mock_database,
        config=config,
        batch_size=10,
    )
    w._doc_repo = mock_doc_repo
    w._theme_repo = mock_theme_repo
    w._redis = mock_redis
    return w


def _make_job(doc_id="doc_001", model="finbert", msg_id="msg-1"):
    """Create a ClusteringJob-like object."""
    from src.clustering.queue import ClusteringJob

    return ClusteringJob(
        document_id=doc_id,
        embedding_model=model,
        message_id=msg_id,
    )


def _make_doc(doc_id="doc_001", platform="twitter", embedding=None, embedding_minilm=None):
    """Create a mock NormalizedDocument."""
    doc = MagicMock()
    doc.id = doc_id
    doc.platform = platform
    doc.embedding = embedding
    doc.embedding_minilm = embedding_minilm
    return doc


def _make_theme(theme_id="theme_abc", centroid=None, doc_count=10):
    """Create a mock Theme."""
    theme = MagicMock()
    theme.theme_id = theme_id
    theme.centroid = centroid if centroid is not None else np.random.randn(768).astype(np.float32)
    theme.document_count = doc_count
    return theme


# ── TestEMACentroidUpdate ──────────────────────────────────


class TestEMACentroidUpdate:
    """Tests for the static EMA centroid update method."""

    def test_basic_update(self):
        centroid = np.ones(768, dtype=np.float32)
        embedding = np.zeros(768, dtype=np.float32)
        result = ClusteringWorker._ema_centroid_update(centroid, embedding, 0.1)
        expected = 0.9 * centroid + 0.1 * embedding
        np.testing.assert_allclose(result, expected, rtol=1e-5)
        assert result.dtype == np.float32

    def test_zero_learning_rate(self):
        """lr→0: centroid unchanged (clamped by config, but test edge)."""
        centroid = np.ones(768, dtype=np.float32)
        embedding = np.full(768, 99.0, dtype=np.float32)
        # lr=0 means no update — use a tiny value
        result = ClusteringWorker._ema_centroid_update(centroid, embedding, 1e-10)
        np.testing.assert_allclose(result, centroid, atol=1e-6)

    def test_full_learning_rate(self):
        """lr=1: centroid replaced by embedding."""
        centroid = np.ones(768, dtype=np.float32)
        embedding = np.full(768, 5.0, dtype=np.float32)
        result = ClusteringWorker._ema_centroid_update(centroid, embedding, 1.0)
        np.testing.assert_allclose(result, embedding, rtol=1e-5)

    def test_output_dtype_float32(self):
        centroid = np.ones(768, dtype=np.float64)
        embedding = np.ones(768, dtype=np.float64)
        result = ClusteringWorker._ema_centroid_update(centroid, embedding, 0.5)
        assert result.dtype == np.float32


# ── TestGetEmbedding ───────────────────────────────────────


class TestGetEmbedding:
    """Tests for _get_embedding model dispatch."""

    def test_finbert_returns_embedding(self):
        doc = _make_doc(embedding=[1.0, 2.0, 3.0])
        result = ClusteringWorker._get_embedding(doc, "finbert")
        assert result == [1.0, 2.0, 3.0]

    def test_minilm_returns_embedding_minilm(self):
        doc = _make_doc(embedding_minilm=[4.0, 5.0, 6.0])
        result = ClusteringWorker._get_embedding(doc, "minilm")
        assert result == [4.0, 5.0, 6.0]

    def test_missing_finbert_returns_none(self):
        doc = _make_doc(embedding=None)
        result = ClusteringWorker._get_embedding(doc, "finbert")
        assert result is None

    def test_unknown_model_defaults_to_finbert(self):
        doc = _make_doc(embedding=[7.0, 8.0])
        result = ClusteringWorker._get_embedding(doc, "unknown_model")
        assert result == [7.0, 8.0]


# ── TestProcessBatch ──────────────────────────────────────


class TestProcessBatch:
    """Tests for _process_batch with various scenarios."""

    @staticmethod
    def _themes(mock_theme_repo, *centroids, ids=None):
        ids = ids or [f"theme_{i}" for i in range(len(centroids))]
        mock_theme_repo.nearest_centroids.return_value = (
            list(ids),
            np.array(centroids, dtype=np.float32).reshape(len(centroids), -1),
        )

    @staticmethod
    def _acked(mock_queue) -> list[str]:
        return [mid for call in mock_queue.ack_batch.await_args_list for mid in call.args[0]]

    @pytest.mark.asyncio
    async def test_successful_assignment(
        self, worker, mock_doc_repo, mock_theme_repo, mock_queue, config
    ):
        """Happy path: doc has embedding, matches a theme."""
        rng = np.random.default_rng(1)
        centroid = rng.standard_normal(768).astype(np.float32)
        embedding = (centroid + 0.4 * rng.standard_normal(768)).astype(np.float32)
        doc = _make_doc(embedding=embedding.tolist())
        mock_doc_repo.get_by_ids.return_value = [doc]
        self._themes(mock_theme_repo, centroid, ids=["theme_abc"])

        await worker._process_batch([_make_job()])

        # Document theme_ids updated
        mock_doc_repo.add_theme_batch.assert_awaited_once_with(
            [("doc_001", "theme_abc")], conn="conn"
        )
        # Centroid EMA updated and document_count incremented, in one statement
        mock_theme_repo.apply_assignments.assert_awaited_once()
        ((theme_id, decay, delta, added),) = mock_theme_repo.apply_assignments.await_args.args[0]
        assert (theme_id, added) == ("theme_abc", 1)
        new_centroid = decay * centroid + delta
        expected = ClusteringWorker._ema_centroid_update(
            centroid, embedding, config.centroid_learning_rate
        )
        np.testing.assert_allclose(new_centroid, expected, rtol=1e-6)
        # Job acknowledged
        assert self._acked(mock_queue) == ["msg-1"]
        mock_queue.nack.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_matching_theme(self, worker, mock_doc_repo, mock_theme_repo, mock_queue):
        """No theme above threshold — skip without error."""
        rng = np.random.default_rng(2)
        doc = _make_doc(embedding=rng.standard_normal(768).astype(np.float32).tolist())
        mock_doc_repo.get_by_ids.return_value = [doc]
        self._themes(mock_theme_repo, rng.standard_normal(768))  # unrelated: cos ~ 0

        await worker._process_batch([_make_job()])

        mock_doc_repo.add_theme_batch.assert_not_awaited()
        mock_theme_repo.apply_assignments.assert_not_awaited()
        assert self._acked(mock_queue) == ["msg-1"]

    @pytest.mark.asyncio
    async def test_no_themes_at_all(self, worker, mock_doc_repo, mock_theme_repo, mock_queue):
        doc = _make_doc(embedding=[1.0] * 768)
        mock_doc_repo.get_by_ids.return_value = [doc]
        mock_theme_repo.nearest_centroids.return_value = ([], np.empty((0, 0), dtype=np.float32))

        await worker._process_batch([_make_job()])

        mock_doc_repo.add_theme_batch.assert_not_awaited()
        assert self._acked(mock_queue) == ["msg-1"]

    @pytest.mark.asyncio
    async def test_idempotency_skip(self, worker, mock_redis, mock_doc_repo, mock_queue):
        """Redis SET NX returns False — already processed."""
        mock_redis.set.return_value = False  # Already set

        await worker._process_batch([_make_job()])

        # No document is fetched for an already-processed job.
        assert all(not call.args[0] for call in mock_doc_repo.get_by_ids.await_args_list)
        assert self._acked(mock_queue) == ["msg-1"]

    @pytest.mark.asyncio
    async def test_missing_document(self, worker, mock_doc_repo, mock_queue):
        """Document not in DB — skip."""
        mock_doc_repo.get_by_ids.return_value = []

        await worker._process_batch([_make_job()])

        assert self._acked(mock_queue) == ["msg-1"]

    @pytest.mark.asyncio
    async def test_missing_embedding_clears_idem_key(
        self, worker, mock_doc_repo, mock_redis, mock_queue
    ):
        """Doc exists but no embedding — clear idem key for retry."""
        mock_doc_repo.get_by_ids.return_value = [_make_doc(embedding=None)]

        await worker._process_batch([_make_job()])

        # Idempotency key should be deleted so re-queue succeeds
        mock_redis.delete.assert_awaited_once_with("idempotent:cluster:doc_001:finbert")
        assert self._acked(mock_queue) == ["msg-1"]

    @pytest.mark.asyncio
    async def test_minilm_skip(self, worker, mock_doc_repo, mock_theme_repo, mock_queue):
        """MiniLM-embedded docs are skipped (centroids are 768-dim)."""
        mock_doc_repo.get_by_ids.return_value = [_make_doc(embedding_minilm=[1.0] * 384)]

        await worker._process_batch([_make_job(model="minilm")])

        mock_theme_repo.nearest_centroids.assert_not_called()
        assert self._acked(mock_queue) == ["msg-1"]

    @pytest.mark.asyncio
    async def test_error_nacks_job(self, worker, mock_doc_repo, mock_theme_repo, mock_queue):
        """Exception during processing — nack the job."""
        doc = _make_doc(embedding=np.random.randn(768).astype(np.float32).tolist())
        mock_doc_repo.get_by_ids.return_value = [doc]
        mock_theme_repo.nearest_centroids.side_effect = RuntimeError("DB down")

        await worker._process_batch([_make_job()])

        mock_queue.nack.assert_awaited_once_with("msg-1", "DB down")
        assert self._acked(mock_queue) == []

    @pytest.mark.asyncio
    async def test_error_nacks_only_unhandled_jobs(
        self, worker, mock_redis, mock_doc_repo, mock_theme_repo, mock_queue
    ):
        """Settled jobs (duplicate, missing doc) are acked; the rest retried alone, then nacked."""
        mock_redis.set.side_effect = [False, True, True, True]  # a already processed; c retried
        doc = _make_doc(doc_id="doc_c", embedding=[1.0] * 768)
        mock_doc_repo.get_by_ids.return_value = [doc]  # doc_b is missing
        mock_theme_repo.nearest_centroids.side_effect = RuntimeError("DB down")
        jobs = [
            _make_job("doc_a", msg_id="m-a"),
            _make_job("doc_b", msg_id="m-b"),
            _make_job("doc_c", msg_id="m-c"),
        ]

        await worker._process_batch(jobs)

        assert self._acked(mock_queue) == ["m-a", "m-b"]
        mock_queue.nack.assert_awaited_once_with("m-c", "DB down")
        # doc_c's key is freed each time, so a DLQ replay is not skipped as processed.
        assert [c.args for c in mock_redis.delete.await_args_list] == [
            ("idempotent:cluster:doc_c:finbert",)
        ] * 2

    @pytest.mark.asyncio
    async def test_rolled_back_assignments_are_not_counted_twice(
        self, worker, mock_doc_repo, mock_theme_repo, mock_queue, monkeypatch
    ):
        """The batch write fails once, the per-job retries commit: each job counts once."""
        import src.clustering.worker as worker_module

        metrics = MagicMock()
        monkeypatch.setattr(worker_module, "get_metrics", lambda: metrics)
        docs = {d: _make_doc(doc_id=d, embedding=[1.0] * 768) for d in ("a", "b")}
        mock_doc_repo.get_by_ids.side_effect = lambda ids: [docs[i] for i in ids]
        self._themes(mock_theme_repo, np.ones(768, dtype=np.float32), ids=["theme_a"])
        mock_theme_repo.apply_assignments.side_effect = [RuntimeError("deadlock"), None, None]

        await worker._process_batch([_make_job(d, msg_id=f"m-{d}") for d in ("a", "b")])

        assert sorted(self._acked(mock_queue)) == ["m-a", "m-b"]
        assert metrics.record_clustering_assigned.call_count == 2
        assert metrics.clustering_similarity.observe.call_count == 2

    @pytest.mark.asyncio
    async def test_a_poison_job_fails_alone_not_its_whole_batch(
        self, worker, mock_doc_repo, mock_theme_repo, mock_queue
    ):
        """One job that breaks the batch query is retried alone and nacked; the rest land."""
        centroid = np.ones(768, dtype=np.float32)
        docs = {
            d: _make_doc(doc_id=d, embedding=[1.0] * (7 if d == "poison" else 768))
            for d in ("a", "poison", "b")
        }
        mock_doc_repo.get_by_ids.side_effect = lambda ids: [docs[i] for i in ids]

        async def nearest(embeddings, k):
            if any(len(e) != 768 for e in embeddings):
                raise ValueError("expected 768 dimensions, not 7")
            return ["theme_a"], centroid[None, :].copy()

        mock_theme_repo.nearest_centroids.side_effect = nearest

        await worker._process_batch([_make_job(d, msg_id=f"m-{d}") for d in ("a", "poison", "b")])

        assert sorted(self._acked(mock_queue)) == ["m-a", "m-b"]
        mock_queue.nack.assert_awaited_once_with("m-poison", "expected 768 dimensions, not 7")

    @pytest.mark.asyncio
    async def test_batch_matches_one_job_at_a_time(
        self, worker, mock_doc_repo, mock_theme_repo, mock_queue, config
    ):
        """Parity with main's per-job loop: same assignments, centroids and counts.

        A high learning rate makes each assignment move its centroid a lot, so
        a batch that matched against stale centroids would pick different themes.
        """
        rng = np.random.default_rng(7)
        worker._config = config.model_copy(update={"centroid_learning_rate": 0.5})
        lr, threshold = 0.5, config.similarity_threshold_assign
        centroids = rng.standard_normal((20, 768)).astype(np.float32)
        theme_ids = [f"theme_{i:02d}" for i in range(20)]
        docs, jobs = [], []
        for i in range(60):
            base = centroids[i % 8] if i % 6 else rng.standard_normal(768)
            emb = (base + 0.5 * rng.standard_normal(768)).astype(np.float32)
            docs.append(_make_doc(doc_id=f"d{i}", embedding=emb.tolist()))
            jobs.append(_make_job(f"d{i}", msg_id=f"m{i}"))
        mock_doc_repo.get_by_ids.return_value = docs
        mock_theme_repo.nearest_centroids.return_value = (theme_ids, centroids.copy())

        # Reference: main's loop — best cosine match against the *current* centroids.
        ref = centroids.astype(np.float32).copy()
        ref_assign, ref_counts = [], {}
        for doc in docs:
            emb = np.asarray(doc.embedding, dtype=np.float32)
            sims = ref @ emb / (np.linalg.norm(ref, axis=1) * np.linalg.norm(emb))
            best = int(np.argmax(sims))
            if sims[best] < threshold:
                continue
            ref[best] = ClusteringWorker._ema_centroid_update(ref[best], emb, lr)
            ref_assign.append((doc.id, theme_ids[best]))
            ref_counts[theme_ids[best]] = ref_counts.get(theme_ids[best], 0) + 1

        await worker._process_batch(jobs)

        assert 20 < len(ref_assign) < 60  # the fixture exercises both outcomes
        assert mock_doc_repo.add_theme_batch.await_args.args[0] == ref_assign
        updates = mock_theme_repo.apply_assignments.await_args.args[0]
        assert {tid: added for tid, _, _, added in updates} == ref_counts
        for tid, decay, delta, _ in updates:
            # What apply_assignments writes: decay * (row's centroid) + delta.
            written = decay * centroids[theme_ids.index(tid)] + delta
            np.testing.assert_allclose(written, ref[theme_ids.index(tid)], rtol=1e-5, atol=1e-6)
        assert sorted(self._acked(mock_queue)) == sorted(job.message_id for job in jobs)

    @pytest.mark.asyncio
    async def test_next_job_is_matched_against_the_updated_centroid(
        self, worker, mock_doc_repo, mock_theme_repo, mock_queue, config
    ):
        """doc2 (cos 0.6 to the original centroid) matches only after doc1's EMA update."""
        worker._config = config.model_copy(update={"centroid_learning_rate": 0.5})
        e1, e3 = np.eye(768, dtype=np.float32)[[0, 2]]
        doc1 = _make_doc(doc_id="d1", embedding=(0.8 * e1 + 0.6 * e3).tolist())
        doc2 = _make_doc(doc_id="d2", embedding=(0.6 * e1 + 0.8 * e3).tolist())
        mock_doc_repo.get_by_ids.return_value = [doc1, doc2]
        self._themes(mock_theme_repo, e1, ids=["theme_a"])

        await worker._process_batch([_make_job("d1", msg_id="m1"), _make_job("d2", msg_id="m2")])

        assert mock_doc_repo.add_theme_batch.await_args.args[0] == [
            ("d1", "theme_a"),
            ("d2", "theme_a"),
        ]
        ((_, _, _, added),) = mock_theme_repo.apply_assignments.await_args.args[0]
        assert added == 2

    @pytest.mark.asyncio
    async def test_narrative_jobs_published_in_one_batch(
        self, worker, mock_doc_repo, mock_theme_repo, mock_queue
    ):
        centroid = np.ones(768, dtype=np.float32)
        mock_doc_repo.get_by_ids.return_value = [
            _make_doc(doc_id=f"d{i}", embedding=centroid.tolist()) for i in range(3)
        ]
        self._themes(mock_theme_repo, centroid, ids=["theme_abc"])
        worker._narrative_queue = AsyncMock()

        await worker._process_batch([_make_job(f"d{i}", msg_id=f"m{i}") for i in range(3)])

        worker._narrative_queue.publish_batch.assert_awaited_once()
        published = worker._narrative_queue.publish_batch.await_args.args[0]
        assert [(d, t) for d, t, _ in published] == [(f"d{i}", "theme_abc") for i in range(3)]
        assert self._acked(mock_queue) == ["m0", "m1", "m2"]


# ── TestHealthCheck ────────────────────────────────────────


class TestHealthCheck:
    @pytest.mark.asyncio
    async def test_health_check(self, worker, mock_queue, mock_database):
        worker._running = True
        result = await worker.health_check()
        assert result["running"] is True
        assert result["queue_healthy"] is True
        assert result["database_healthy"] is True


# ── TestStopSignal ─────────────────────────────────────────


class TestStopSignal:
    @pytest.mark.asyncio
    async def test_stop_sets_running_false(self, worker):
        worker._running = True
        await worker.stop()
        assert worker.is_running is False

    def test_is_running_property(self, worker):
        assert worker.is_running is False
        worker._running = True
        assert worker.is_running is True


# ── Concurrency (live Postgres) ───────────────────────────


@pytest.mark.integration
@pytest.mark.asyncio
async def test_two_workers_compose_centroid_updates(mock_queue, mock_redis):
    """Two workers updating one theme at once: neither update is lost.

    Both load the centroid before either writes (the race a "SET centroid =
    <value computed in Python>" loses). The final centroid must equal the two
    batches applied one after the other, and document_count must count both.
    """
    import asyncio
    import uuid

    from src.config.settings import get_settings
    from src.storage.database import Database
    from src.storage.migrations import apply_migrations
    from src.themes.repository import ThemeRepository, _centroid_to_pgvector

    db = Database(database_url=str(get_settings().database_url))
    try:
        await db.connect()
    except Exception as e:
        pytest.skip(f"Database not available: {e}")
    await apply_migrations(db)

    lr = 0.5
    rng = np.random.default_rng(3)
    c0 = rng.standard_normal(768).astype(np.float32)
    theme_id = f"theme_concurrency_{uuid.uuid4().hex[:8]}"
    batches = {
        name: [(c0 + 0.1 * rng.standard_normal(768)).astype(np.float32) for _ in range(3)]
        for name in ("a", "b")
    }
    await db.execute(
        "INSERT INTO themes (theme_id, name, centroid) VALUES ($1, $1, $2::vector)",
        theme_id,
        _centroid_to_pgvector(c0),
    )
    try:
        both_loaded = asyncio.Barrier(2)

        def make_worker(name: str) -> ClusteringWorker:
            config = ClusteringConfig(similarity_threshold_assign=0.75, centroid_learning_rate=lr)
            w = ClusteringWorker(queue=mock_queue, database=db, config=config)
            repo = ThemeRepository(db)
            load = repo.nearest_centroids

            async def nearest_then_wait(*args, **kwargs):
                result = await load(*args, **kwargs)
                await both_loaded.wait()
                return result

            repo.nearest_centroids = nearest_then_wait
            w._theme_repo = repo
            w._doc_repo = AsyncMock()
            w._doc_repo.get_by_ids.return_value = [
                _make_doc(doc_id=f"{name}{i}", embedding=e.tolist())
                for i, e in enumerate(batches[name])
            ]
            w._redis = mock_redis
            return w

        await asyncio.gather(
            *(
                make_worker(name)._process_batch(
                    [_make_job(f"{name}{i}", msg_id=f"{name}{i}") for i in range(3)]
                )
                for name in batches
            )
        )

        row = await db.fetchrow(
            "SELECT centroid::real[] AS c, document_count FROM themes WHERE theme_id = $1",
            theme_id,
        )
        assert row["document_count"] == 6

        def serial(*names: str) -> np.ndarray:
            c = c0.copy()
            for name in names:
                for e in batches[name]:
                    c = ClusteringWorker._ema_centroid_update(c, e, lr)
            return c

        final = np.array(row["c"], dtype=np.float32)
        assert any(
            np.allclose(final, serial(*order), atol=1e-4) for order in (("a", "b"), ("b", "a"))
        )
    finally:
        await db.execute("DELETE FROM themes WHERE theme_id = $1", theme_id)
        await db.close()


async def _live_db():
    from src.config.settings import get_settings
    from src.storage.database import Database
    from src.storage.migrations import apply_migrations

    db = Database(database_url=str(get_settings().database_url))
    try:
        await db.connect()
    except Exception as e:
        pytest.skip(f"Database not available: {e}")
    await apply_migrations(db)
    return db


@pytest.mark.integration
@pytest.mark.asyncio
async def test_add_theme_batch_keeps_every_theme_of_a_repeated_document():
    """UPDATE ... FROM applies one join row per target row: pairs must be grouped."""
    import uuid

    from src.storage.repository import DocumentRepository

    db = await _live_db()
    doc_id = f"doc_dup_{uuid.uuid4().hex[:8]}"
    await db.execute(
        "INSERT INTO documents (id, platform, url, timestamp, author_id, author_name, content)"
        " VALUES ($1, 'news', 'u', NOW(), 'a', 'a', 'c')",
        doc_id,
    )
    try:
        await DocumentRepository(db).add_theme_batch([(doc_id, "theme_x"), (doc_id, "theme_y")])
        ids = await db.fetchval("SELECT theme_ids FROM documents WHERE id = $1", doc_id)
        assert sorted(ids) == ["theme_x", "theme_y"]
    finally:
        await db.execute("DELETE FROM documents WHERE id = $1", doc_id)
        await db.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_nearest_centroids_skips_past_many_soft_deleted_neighbours():
    """More deleted themes near the query than hnsw.ef_search (40): the live one still returns.

    pgvector >= 0.8 continues the HNSW scan past filtered rows (hnsw.iterative_scan;
    the 1.0 default is strict_order), so `deleted_at IS NULL` cannot starve it.
    """
    import uuid

    from src.themes.repository import ThemeRepository, _centroid_to_pgvector

    db = await _live_db()
    rng = np.random.default_rng(5)
    query = rng.standard_normal(768).astype(np.float32)
    tag = uuid.uuid4().hex[:8]
    rows = [
        (f"theme_del_{tag}_{i}", query + 0.01 * rng.standard_normal(768), True) for i in range(60)
    ] + [(f"theme_live_{tag}", rng.standard_normal(768), False)]
    for theme_id, centroid, deleted in rows:
        await db.execute(
            "INSERT INTO themes (theme_id, name, centroid, deleted_at)"
            " VALUES ($1, $1, $2::vector, CASE WHEN $3 THEN NOW() END)",
            theme_id,
            _centroid_to_pgvector(centroid),
            deleted,
        )
    try:
        theme_ids, _ = await ThemeRepository(db).nearest_centroids([query], 1)
        live = await db.fetchval("SELECT count(*) FROM themes WHERE deleted_at IS NULL")
        assert len(theme_ids) == 1 if live else not theme_ids
        assert not any(t.startswith(f"theme_del_{tag}") for t in theme_ids)
    finally:
        await db.execute("DELETE FROM themes WHERE theme_id LIKE $1", f"theme_%_{tag}%")
        await db.close()
