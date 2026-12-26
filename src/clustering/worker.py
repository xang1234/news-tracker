"""
Clustering worker - assigns documents to themes via pgvector similarity.

Runs as a standalone service that:
1. Consumes document IDs from the clustering queue (Redis Stream)
2. Fetches document embeddings from PostgreSQL
3. Finds the most similar theme centroid (pgvector HNSW candidates, cosine re-rank)
4. Assigns documents to matching themes
5. Updates theme centroids via EMA (exponential moving average)
6. Increments theme document_count atomically

Unlike BERTopicService (batch discovery), this worker handles real-time
per-document assignment using pre-computed centroids in the themes table.
"""

import asyncio
import contextlib
import math
import time
from typing import Any

import numpy as np
import redis.asyncio as redis
import structlog

from src.clustering.config import ClusteringConfig
from src.clustering.queue import ClusteringJob, ClusteringQueue
from src.config.settings import get_settings
from src.narrative.queue import NarrativeQueue
from src.observability.metrics import get_metrics
from src.queues.backoff import ExponentialBackoff
from src.storage.database import Database
from src.storage.repository import DocumentRepository
from src.themes.repository import ThemeRepository

logger = structlog.get_logger(__name__)

# Idempotency key prefix and TTL (7 days)
_IDEMPOTENCY_PREFIX = "idempotent:cluster"
_IDEMPOTENCY_TTL = 7 * 24 * 3600
# ponytail: fixed top-k per doc. A theme outside a doc's pre-batch top 8 can't be
# picked even if earlier EMA steps in the same batch made it the best match (each
# step moves a centroid by learning_rate); raise k if that ever shows up.
_CANDIDATES_PER_DOC = 8


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to unit L2 norm (float64); zero rows stay zero, so score 0."""
    rows = np.atleast_2d(vectors).astype(np.float64)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0)


class ClusteringWorker:
    """
    Worker that assigns documents to themes in real time.

    Consumes document IDs from the clustering Redis Stream, looks up
    their FinBERT embeddings, performs pgvector HNSW similarity search
    against theme centroids, and updates both the document (theme_ids)
    and the theme (centroid EMA, document_count).

    Features:
    - Batch processing with configurable timeout
    - Idempotency via Redis SET NX keys
    - Atomic document_count increment (no read-modify-write race)
    - EMA centroid updates for theme drift tracking
    - Skips MiniLM-only documents (theme centroids are 768-dim FinBERT)
    - Graceful shutdown with drain

    Usage:
        worker = ClusteringWorker()
        await worker.start()  # Runs until stopped
    """

    def __init__(
        self,
        queue: ClusteringQueue | None = None,
        database: Database | None = None,
        config: ClusteringConfig | None = None,
        batch_size: int | None = None,
    ):
        """
        Initialize the clustering worker.

        Args:
            queue: Clustering job queue (or create from config)
            database: Database connection (or create from config)
            config: Clustering configuration
            batch_size: Jobs to process per batch (default: 32)
        """
        self._config = config or ClusteringConfig()
        self._queue = queue or ClusteringQueue(config=self._config)
        self._database = database or Database()
        self._batch_size = batch_size or 32

        self._doc_repo: DocumentRepository | None = None
        self._theme_repo: ThemeRepository | None = None
        self._redis: redis.Redis | None = None
        self._narrative_queue: NarrativeQueue | None = None
        self._running = False

        logger.info(
            "ClusteringWorker initialized",
            batch_size=self._batch_size,
        )

    async def _connect_dependencies(self) -> None:
        """Connect to all external dependencies (Redis, DB, queues)."""
        settings = get_settings()

        await self._queue.connect()
        await self._database.connect()

        self._redis = redis.from_url(
            str(settings.redis_url),
            encoding="utf-8",
            decode_responses=True,
        )

        # Create repositories
        self._doc_repo = DocumentRepository(self._database)
        self._theme_repo = ThemeRepository(self._database)
        if settings.narrative_enabled:
            self._narrative_queue = NarrativeQueue()
            await self._narrative_queue.connect()

    async def start(self) -> None:
        """
        Start the clustering worker with supervised retry loop.

        Automatically reconnects on transient failures using exponential
        backoff. Exits after max_consecutive_failures or on CancelledError.
        """
        self._running = True
        settings = get_settings()
        backoff = ExponentialBackoff(
            base_delay=settings.worker_backoff_base_delay,
            max_delay=settings.worker_backoff_max_delay,
        )

        logger.info("Starting clustering worker")

        while self._running:
            started = math.inf  # a failed connect is never a healthy run
            try:
                await self._connect_dependencies()
                started = time.monotonic()
                await self._process_loop()
                if not self._running:
                    break
            except asyncio.CancelledError:
                logger.info("Clustering worker cancelled")
                break
            except Exception as e:
                backoff.reset_after_healthy_run(started)
                if backoff.attempt >= settings.worker_max_consecutive_failures:
                    logger.error(
                        "Clustering worker exceeded max consecutive failures",
                        failures=backoff.attempt,
                        error=str(e),
                    )
                    raise
                delay = backoff.next_delay()
                logger.warning(
                    "Clustering worker error, retrying",
                    error=str(e),
                    attempt=backoff.attempt,
                    retry_delay=round(delay, 1),
                )
                await self._cleanup()
                await asyncio.sleep(delay)
            else:
                backoff.reset()

        await self._cleanup()

    async def stop(self) -> None:
        """Stop the clustering worker gracefully."""
        logger.info("Stopping clustering worker")
        self._running = False

    async def _cleanup(self) -> None:
        """Clean up resources."""
        await self._queue.close()
        await self._database.close()
        if self._redis:
            await self._redis.close()
        if self._narrative_queue:
            await self._narrative_queue.close()
            self._narrative_queue = None
        logger.info("Clustering worker cleaned up")

    async def _process_loop(self) -> None:
        """Main processing loop — full batches, or partial ones after the timeout."""
        metrics = get_metrics()

        async for batch in self._queue.consume_batches(
            batch_size=self._batch_size,
            batch_timeout=self._config.worker_batch_timeout,
            block_ms=5000,
        ):
            await self._process_batch(batch)

            # Update queue depth metric
            try:
                pending = await self._queue.get_pending_count()
                metrics.set_clustering_queue_depth(pending)
            except Exception:
                pass  # Don't fail on metrics

            if not self._running:
                break

    async def _process_batch(self, batch: list[ClusteringJob]) -> None:
        """
        Process a batch of clustering jobs.

        For each job: check idempotency → fetch doc → get embedding →
        find the most similar theme → assign → EMA centroid update →
        document_count increment → narrative job → ack.

        Each step runs once per batch (one Redis pipeline, one query, one
        statement), not once per job. Matching uses the live themes' centroids
        loaded at the start of the batch, and every assignment updates its
        theme's centroid in memory before the next job is matched, so the
        outcome is the one-job-at-a-time outcome.
        """
        if not batch:
            return

        start_time = time.monotonic()
        skipped = 0
        metrics = get_metrics()
        lr = self._config.centroid_learning_rate
        threshold = self._config.similarity_threshold_assign

        handled: list[str] = []  # message ids to ack
        assigned: list[tuple[ClusteringJob, str, float]] = []
        jobs: list[tuple[ClusteringJob, str]] = []  # (job, idempotency key we set)
        retry_singly: list[ClusteringJob] = []
        try:
            # --- Idempotency check ---
            idem_keys = [
                f"{_IDEMPOTENCY_PREFIX}:{job.document_id}:{job.embedding_model}" for job in batch
            ]
            pipe = self._redis.pipeline(transaction=False)
            for key in idem_keys:
                pipe.set(key, "1", nx=True, ex=_IDEMPOTENCY_TTL)
            claimed = await pipe.execute()

            for job, key, was_set in zip(batch, idem_keys, claimed, strict=True):
                if was_set:
                    jobs.append((job, key))
                else:
                    logger.debug(
                        "Clustering job already processed",
                        document_id=job.document_id,
                    )
                    skipped += 1
                    handled.append(job.message_id)

            # --- Fetch documents ---
            docs = {
                doc.id: doc
                for doc in await self._doc_repo.get_by_ids(
                    list(dict.fromkeys(job.document_id for job, _ in jobs))
                )
            }

            to_match: list[tuple[ClusteringJob, Any, np.ndarray]] = []
            retry_keys: list[str] = []
            for job, key in jobs:
                doc = docs.get(job.document_id)
                if doc is None:
                    logger.warning(
                        "Document not found for clustering",
                        document_id=job.document_id,
                    )
                    skipped += 1
                    handled.append(job.message_id)
                    continue

                embedding = self._get_embedding(doc, job.embedding_model)
                if embedding is None:
                    logger.warning(
                        "No suitable embedding for clustering",
                        document_id=job.document_id,
                        embedding_model=job.embedding_model,
                    )
                    # Clear idempotency key so it can be retried when
                    # the embedding becomes available
                    retry_keys.append(key)
                    skipped += 1
                    handled.append(job.message_id)
                    continue

                # --- Skip MiniLM-only docs (centroids are 768-dim) ---
                if job.embedding_model == "minilm":
                    logger.debug(
                        "Skipping MiniLM-embedded document",
                        document_id=job.document_id,
                    )
                    skipped += 1
                    handled.append(job.message_id)
                    continue

                to_match.append((job, doc, np.array(embedding, dtype=np.float32)))

            if retry_keys:
                await self._redis.delete(*retry_keys)

            # --- Match against candidate centroids (cosine, like pgvector <=>) ---
            # Candidates: each doc's nearest themes via the HNSW index, so the
            # work per batch is bounded by its size, not by the theme count.
            theme_ids, centroids = (
                await self._theme_repo.nearest_centroids(
                    [embedding for _, _, embedding in to_match], _CANDIDATES_PER_DOC
                )
                if to_match
                else ([], None)
            )
            if theme_ids:
                unit = _unit_rows(centroids)
            # Per touched theme: [documents, decay, delta] with this batch's EMA
            # steps equal to decay * centroid + delta (see apply_assignments).
            touched: dict[int, list[Any]] = {}
            for job, _, embedding in to_match:
                similarity = -np.inf
                if theme_ids:
                    similarities = unit @ _unit_rows(embedding)[0]
                    best = int(np.argmax(similarities))
                    similarity = float(similarities[best])
                if similarity < threshold:
                    logger.debug(
                        "No matching theme for document",
                        document_id=job.document_id,
                    )
                    skipped += 1
                    handled.append(job.message_id)
                    continue

                # --- EMA centroid update, visible to the next job ---
                centroids[best] = self._ema_centroid_update(centroids[best], embedding, lr)
                unit[best] = _unit_rows(centroids[best])[0]
                step = touched.setdefault(best, [0, 1.0, np.zeros(len(embedding))])
                step[0] += 1
                step[1] *= 1.0 - lr
                step[2] = (1.0 - lr) * step[2] + lr * embedding.astype(np.float64)

                assigned.append((job, theme_ids[best], similarity))
                logger.debug(
                    "Document assigned to theme",
                    document_id=job.document_id,
                    theme_id=theme_ids[best],
                    similarity=round(similarity, 4),
                )

            # --- Persist in one transaction: theme_ids per doc, then centroid +
            # document_count per theme, so a failed batch leaves nothing behind ---
            if assigned:
                async with self._database.transaction() as conn:
                    await self._doc_repo.add_theme_batch(
                        [(job.document_id, theme_id) for job, theme_id, _ in assigned],
                        conn=conn,
                    )
                    await self._theme_repo.apply_assignments(
                        [
                            (theme_ids[i], decay, delta, count)
                            for i, (count, decay, delta) in touched.items()
                        ],
                        conn=conn,
                    )
            handled.extend(job.message_id for job, _, _ in assigned)

        except Exception as e:
            done = set(handled)
            failed = [job for job in batch if job.message_id not in done]
            assigned = []
            errors = 0
            # Free the failed jobs' idempotency keys: a retry (below, or a DLQ
            # replay) must not be skipped as "already processed" for 7 days.
            keys = [key for job, key in jobs if job.message_id not in done]
            if keys:
                with contextlib.suppress(Exception):
                    await self._redis.delete(*keys)
            if len(batch) > 1:
                # One bad job must not fail, and dead-letter, the whole batch:
                # retry its jobs one at a time, as before batching.
                logger.warning(
                    "Clustering batch failed, retrying its jobs one at a time",
                    jobs=len(failed),
                    error=str(e),
                )
                retry_singly = failed
            else:
                logger.error(
                    "Error processing clustering batch",
                    document_ids=[job.document_id for job in failed],
                    error=str(e),
                )
                for job in failed:
                    metrics.record_clustering_error(type(e).__name__)
                    await self._queue.nack(job.message_id, str(e))
                errors = len(failed)
        else:
            errors = 0
            # Only committed assignments count (a rolled-back batch is retried per job).
            for job, _, similarity in assigned:
                metrics.clustering_similarity.observe(similarity)
                metrics.record_clustering_assigned(platform=docs[job.document_id].platform)
            if self._narrative_queue is not None and assigned:
                try:
                    await self._narrative_queue.publish_batch(
                        [(job.document_id, theme_id, sim) for job, theme_id, sim in assigned]
                    )
                except Exception:
                    logger.exception(
                        "Failed to enqueue narrative jobs",
                        document_ids=[job.document_id for job, _, _ in assigned],
                    )

        await self._queue.ack_batch(handled)

        # Batch metrics
        elapsed = time.monotonic() - start_time
        metrics.record_clustering_batch(
            processed=len(assigned),
            skipped=skipped,
            errors=errors,
            latency=elapsed,
        )

        logger.info(
            "Clustering batch processed",
            total=len(batch),
            processed=len(assigned),
            skipped=skipped,
            errors=errors,
            elapsed_seconds=round(elapsed, 2),
        )
        for job in retry_singly:
            await self._process_batch([job])

    @staticmethod
    def _get_embedding(doc: Any, embedding_model: str) -> list[float] | None:
        """
        Extract the appropriate embedding from a document.

        Args:
            doc: NormalizedDocument instance
            embedding_model: Model name ("finbert" or "minilm")

        Returns:
            Embedding vector or None if not available.
        """
        if embedding_model == "finbert":
            return doc.embedding
        if embedding_model == "minilm":
            return doc.embedding_minilm
        # Default to FinBERT
        return doc.embedding

    @staticmethod
    def _ema_centroid_update(
        centroid: np.ndarray,
        embedding: np.ndarray,
        learning_rate: float,
    ) -> np.ndarray:
        """
        Exponential moving average update for a theme centroid.

        Args:
            centroid: Current centroid vector.
            embedding: New document embedding.
            learning_rate: EMA learning rate (0 < lr <= 1).

        Returns:
            Updated centroid as float32 ndarray.
        """
        return ((1.0 - learning_rate) * centroid + learning_rate * embedding).astype(np.float32)

    @property
    def is_running(self) -> bool:
        """Check if worker is running."""
        return self._running

    async def health_check(self) -> dict[str, Any]:
        """
        Check health of the clustering worker.

        Returns:
            Dictionary with health status.
        """
        queue_healthy = await self._queue.health_check()
        db_healthy = await self._database.health_check()

        return {
            "running": self._running,
            "queue_healthy": queue_healthy,
            "database_healthy": db_healthy,
        }
