"""
Processing service - consumes documents from queue and processes them.

Runs the preprocessing pipeline (spam detection, deduplication, ticker
extraction) and stores processed documents in PostgreSQL.

Features:
- Consumer group scaling
- Graceful shutdown with drain
- Dead letter queue for failures
- Metrics collection
"""

import asyncio
import time
from typing import Any

import asyncpg
import structlog
from redis.exceptions import RedisError

from src.config.settings import get_settings
from src.embedding.queue import EmbeddingQueue
from src.ingestion.deduplication import SharedDeduplicator
from src.ingestion.preprocessor import Preprocessor
from src.ingestion.queue import DocumentQueue
from src.ingestion.schemas import NormalizedDocument
from src.observability.metrics import get_metrics
from src.sentiment.queue import SentimentQueue
from src.storage.database import Database
from src.storage.repository import DocumentRepository

logger = structlog.get_logger(__name__)

# A lost Redis or Postgres connection, or an I/O timeout: the doc itself is fine.
# InterfaceError is what asyncpg raises on a connection that closed under it.
_TRANSIENT_STORE_ERRORS = (
    RedisError,
    asyncpg.PostgresConnectionError,
    asyncpg.InterfaceError,
    OSError,
)


class ProcessingService:
    """
    Service that processes documents from the queue.

    Consumes documents from Redis Streams, runs them through the
    preprocessing pipeline, and stores valid documents in PostgreSQL.

    Pipeline stages:
    1. Preprocessing (spam detection, ticker extraction)
    2. Deduplication (MinHash LSH)
    3. Storage (PostgreSQL with upsert)

    Usage:
        service = ProcessingService()
        await service.start()  # Runs until stopped
    """

    def __init__(
        self,
        queue: DocumentQueue | None = None,
        database: Database | None = None,
        preprocessor: Preprocessor | None = None,
        deduplicator: SharedDeduplicator | None = None,
        embedding_queue: EmbeddingQueue | None = None,
        sentiment_queue: SentimentQueue | None = None,
        batch_size: int = 32,
        store_concurrency: int | None = None,
        enable_embedding_queue: bool = True,
        enable_sentiment_queue: bool = True,
    ):
        """
        Initialize processing service.

        Args:
            queue: Document queue (or create from config)
            database: Database connection (or create from config)
            preprocessor: Document preprocessor (or create default)
            deduplicator: Deduplication index (or create default)
            embedding_queue: Embedding job queue (or create from config)
            sentiment_queue: Sentiment job queue (or create from config)
            batch_size: Documents to process per batch
            store_concurrency: Docs of a batch in stages 2-6 at once
                (default: settings.processing_store_concurrency); 1 is serial
            enable_embedding_queue: Whether to publish to embedding queue
            enable_sentiment_queue: Whether to publish to sentiment queue
        """
        self._queue = queue or DocumentQueue()
        self._database = database or Database()
        self._preprocessor = preprocessor or self._create_default_preprocessor()
        self._deduplicator = deduplicator or SharedDeduplicator(self._database)
        self._embedding_queue = embedding_queue
        self._sentiment_queue = sentiment_queue
        self._enable_embedding_queue = enable_embedding_queue
        self._enable_sentiment_queue = enable_sentiment_queue
        self._batch_size = batch_size
        self._store_concurrency = store_concurrency or get_settings().processing_store_concurrency

        self._repository: DocumentRepository | None = None
        self._running = False
        self._metrics = get_metrics()

        # Narrative claim extraction (events/entities → evidence claims)
        self._claim_extraction_enabled = get_settings().narrative_claim_extraction_enabled
        self._claim_repo: Any = None  # Lazy-initialized ClaimRepository

        # LLM second-pass extraction (high-value docs → claims merged by claim_key)
        self._llm_claim_extraction_enabled = (
            get_settings().llm_claim_extraction_enabled and self._claim_extraction_enabled
        )
        self._llm_extractor: Any = None  # Lazy-initialized LLMClaimExtractor
        self._review_repo: Any = None  # Lazy-initialized ReviewRepository (LLM claim holds)

        # Claim reconciliation (resolve subjects + run contradiction tiers)
        self._claim_reconciliation_enabled = (
            get_settings().claim_reconciliation_enabled and self._claim_extraction_enabled
        )
        self._entity_resolver: Any = None  # Lazy-initialized EntityResolver
        self._reconciliation_engine: Any = None  # Lazy-initialized ClaimReconciliationEngine

        logger.info(
            "Processing service initialized",
            batch_size=batch_size,
            embedding_queue_enabled=enable_embedding_queue,
            sentiment_queue_enabled=enable_sentiment_queue,
        )

    def _create_default_preprocessor(self) -> Preprocessor:
        """
        Create a Preprocessor with auto-injected services based on settings.

        Auto-injects NERService when ner_enabled=True and
        KeywordsService when keywords_enabled=True.
        """
        settings = get_settings()

        ner_service = None
        enable_ner = settings.ner_enabled
        if enable_ner:
            try:
                from src.ner.service import NERService

                ner_service = NERService()
                logger.info("NER service auto-injected into preprocessor")
            except ImportError:
                logger.warning("NER enabled but spacy not available")
                enable_ner = False

        keywords_service = None
        enable_keywords = settings.keywords_enabled
        if enable_keywords:
            try:
                from src.keywords.service import KeywordsService

                keywords_service = KeywordsService()
                logger.info("Keywords service auto-injected into preprocessor")
            except ImportError:
                logger.warning("Keywords enabled but rapid-textrank not available")
                enable_keywords = False

        event_extractor = None
        enable_events = settings.events_enabled
        if enable_events:
            try:
                from src.event_extraction.patterns import PatternExtractor

                event_extractor = PatternExtractor()
                logger.info("Event extractor auto-injected into preprocessor")
            except ImportError:
                logger.warning("Events enabled but event_extraction module not available")
                enable_events = False

        return Preprocessor(
            ner_service=ner_service,
            enable_ner=enable_ner,
            keywords_service=keywords_service,
            enable_keywords=enable_keywords,
            event_extractor=event_extractor,
            enable_events=enable_events,
        )

    def _init_claim_reconciliation(self, claim_repo: Any) -> None:
        """Build the entity resolver + contradiction tiers for a claim repo.

        Kept lazy (called from start()/run_once) so the dependency graph
        (concept repository, assertion repository, resolver cascade) is only
        constructed when reconciliation is actually enabled. New tiers (e.g.
        semantic) join the list without touching the persist path.
        """
        from src.assertions.reconciliation_engine import (
            ClaimReconciliationEngine,
            ContradictionTier,
            CorroborationTier,
            NumericTier,
            PredicateContradictionTier,
            SemanticTier,
        )
        from src.assertions.repository import AssertionRepository
        from src.claims.resolver import EntityResolver
        from src.security_master.concept_repository import ConceptRepository

        self._entity_resolver = EntityResolver(ConceptRepository(self._database))
        tiers: list[ContradictionTier] = [
            NumericTier(),
            PredicateContradictionTier(),
            CorroborationTier(),
        ]
        if get_settings().semantic_contradiction_enabled:
            from src.assertions.semantic_judge import SemanticContradictionJudge
            from src.scoring.config import ScoringConfig

            tiers.append(SemanticTier(SemanticContradictionJudge(ScoringConfig())))
        self._reconciliation_engine = ClaimReconciliationEngine(
            claim_repo,
            AssertionRepository(self._database),
            tiers=tiers,
        )

    async def _persist_claim(self, claim: Any, claim_repo: Any) -> None:
        """Persist one extracted claim, with optional reconciliation.

        When reconciliation is enabled: resolve the subject to a concept ID
        *before* upsert (so the concept is persisted for future lookups), then
        run each contradiction tier *after* upsert. Every tier is a no-op for
        claims it doesn't apply to, so this is safe to call for every claim.
        """
        if self._claim_reconciliation_enabled and self._entity_resolver is not None:
            from src.assertions.claim_reconciliation import resolve_claim_subject

            await resolve_claim_subject(claim, self._entity_resolver)

        await claim_repo.upsert_claim(claim)

        # Low-confidence LLM claims are held in the review queue and must not
        # feed assertions until approved — so skip reconciliation for them.
        if await self._hold_for_review(claim):
            return

        if self._reconciliation_engine is not None:
            await self._reconciliation_engine.reconcile_claim(claim)

    def _init_llm_claim_pipeline(self) -> None:
        """Build the LLM claim subsystem: the second-pass extractor + review queue.

        Lazy (called from start()/run_once) so the scoring/LLM stack is only
        imported when the LLM pass is actually enabled. The review repo holds
        low-confidence LLM claims out of reconciliation until approved.
        """
        from src.claims.llm_extractor import LLMClaimExtractor
        from src.claims.review_repository import ReviewRepository
        from src.scoring.config import ScoringConfig

        self._llm_extractor = LLMClaimExtractor(scoring_config=ScoringConfig())
        self._review_repo = ReviewRepository(self._database)

    def _setup_claim_pipeline(self) -> Any:
        """Build the claim repo and wire its subsystems (reconciliation, LLM pass).

        Shared by start() and run_once() so the enable→build→wire flow lives in
        one place. Returns the claim repo, or None when claim extraction is off.
        """
        if not self._claim_extraction_enabled:
            return None
        from src.claims.repository import ClaimRepository

        self._claim_repo = ClaimRepository(self._database)
        if self._claim_reconciliation_enabled:
            self._init_claim_reconciliation(self._claim_repo)
        if self._llm_claim_extraction_enabled:
            self._init_llm_claim_pipeline()
        return self._claim_repo

    async def _hold_for_review(self, claim: Any) -> bool:
        """Hold a low-confidence LLM claim in the review queue.

        Returns True if the claim was held — the caller then skips reconciliation
        so the speculative claim cannot feed assertions until a reviewer approves
        it. Rule and (rule-corroborated) hybrid claims are never held.
        """
        if self._review_repo is None:
            return False
        from src.claims.triggers import check_low_confidence_llm

        task = check_low_confidence_llm(
            claim, confidence_threshold=self._llm_extractor.config.review_confidence
        )
        if task is None:
            return False
        await self._review_repo.upsert_task(task)
        return True

    async def _augment_with_llm_claims(self, doc: Any, rule_claims: list[Any]) -> list[Any]:
        """Merge LLM claims into the rule claims for high-value docs.

        Gated by the high-value document filter so the paid pass only runs on
        documents worth the cost; the merge dedups by claim_key, so a triple
        found by both passes is counted once (and marked hybrid).
        """
        from src.claims.llm_extractor import is_high_value
        from src.claims.merge import merge_claims

        if not is_high_value(doc, self._llm_extractor.config):
            return rule_claims
        llm_claims = await self._llm_extractor.extract(
            doc.id, doc.content, published_at=doc.timestamp
        )
        return merge_claims(rule_claims, llm_claims)

    async def _extract_and_persist_claims(self, doc: Any, claim_repo: Any) -> None:
        """Stage 6: extract narrative claims from a document and persist them.

        Phase-resilient (own try/except) and shared by the queue loop and
        run_once so the extraction flow lives in exactly one place.
        """
        try:
            from src.claims.narrative_extractor import extract_claims_from_document

            claims = extract_claims_from_document(
                doc_id=doc.id,
                events=doc.events_extracted,
                entities=doc.entities_mentioned,
                content=doc.content,
                published_at=doc.timestamp,
            )
        except Exception as e:
            logger.warning(
                "Failed to extract narrative claims",
                doc_id=doc.id,
                error=str(e),
            )
            return

        # Optional LLM second pass, merged by claim_key. Phase-resilient: an LLM
        # failure must not drop the rule claims we already have.
        if self._llm_extractor is not None:
            try:
                claims = await self._augment_with_llm_claims(doc, claims)
            except Exception as e:
                logger.warning("Failed LLM claim augmentation", doc_id=doc.id, error=str(e))

        # Persist each claim independently — one failing claim must not drop
        # the rest of the document's claims.
        persisted = 0
        for claim in claims:
            try:
                await self._persist_claim(claim, claim_repo)
                persisted += 1
            except Exception as e:
                logger.warning(
                    "Failed to persist narrative claim",
                    doc_id=doc.id,
                    claim_id=getattr(claim, "claim_id", None),
                    error=str(e),
                )
        if persisted:
            logger.debug(
                "Extracted narrative claims",
                doc_id=doc.id,
                claim_count=persisted,
            )

    async def start(self) -> None:
        """
        Start the processing service.

        Runs until stop() is called or a fatal error occurs.
        """
        self._running = True

        logger.info("Starting processing service")

        # Connect to dependencies
        await self._queue.connect()
        await self._database.connect()

        # Connect embedding queue if enabled
        if self._enable_embedding_queue:
            if self._embedding_queue is None:
                self._embedding_queue = EmbeddingQueue()
            await self._embedding_queue.connect()

        # Connect sentiment queue if enabled
        if self._enable_sentiment_queue:
            if self._sentiment_queue is None:
                self._sentiment_queue = SentimentQueue()
            await self._sentiment_queue.connect()

        # Create repository
        self._repository = DocumentRepository(self._database)
        await self._deduplicator.connect()

        # Build the claim repo + wire its subsystems (reconciliation, LLM pass)
        self._setup_claim_pipeline()

        try:
            # Process messages from queue
            await self._process_loop()

        except asyncio.CancelledError:
            logger.info("Processing service cancelled")
        except Exception as e:
            logger.error("Processing service error", error=str(e))
            raise
        finally:
            await self._cleanup()

    async def stop(self) -> None:
        """Stop the processing service gracefully."""
        logger.info("Stopping processing service")
        self._running = False

    async def _cleanup(self) -> None:
        """Clean up resources."""
        await self._queue.close()
        await self._database.close()
        await self._deduplicator.close()
        if self._embedding_queue:
            await self._embedding_queue.close()
        if self._sentiment_queue:
            await self._sentiment_queue.close()
        logger.info("Processing service cleaned up")

    async def _process_loop(self) -> None:
        """Main processing loop: full batches, or partial ones after 5s."""
        async for msgs in self._queue.consume_batches(
            batch_size=self._batch_size,
            batch_timeout=5.0,
            block_ms=5000,
        ):
            await self._process_batch([(msg.message_id, msg.document) for msg in msgs])
            if not self._running:
                break

    async def _process_batch(
        self,
        batch: list[tuple[str, NormalizedDocument]],
    ) -> None:
        """
        Process a batch of documents.

        Stage 1 runs doc by doc: it is CPU-bound and holds one thread. Each kept
        doc's stages 2-6 then run as a task, so their DB and Redis round trips
        overlap the next doc's preprocessing and each other, up to
        ``store_concurrency`` tasks at once. A task first waits for the earlier
        docs it could be a duplicate of, and stage 6 runs in batch order, so every
        dedup decision and write matches a one-doc-at-a-time pass over the batch.
        With ``store_concurrency=1`` it is that pass.

        Args:
            batch: List of (message_id, document) tuples
        """
        if not batch:
            return

        assert self._repository is not None
        start_time = time.monotonic()
        filtered = 0
        errors = 0
        ack_ids: list[str] = []
        last_writer: dict[str, asyncio.Task[str]] = {}
        tasks: list[tuple[str, asyncio.Task[str]]] = []
        in_flight: set[asyncio.Task[str]] = set()

        try:
            for msg_id, doc in batch:
                # Bound the stores in flight: each holds a pool connection, and
                # its dedup locks while it waits for one. The oldest task in
                # flight waits only on finished ones, so this cannot deadlock.
                while len(in_flight) >= self._store_concurrency:
                    _, in_flight = await asyncio.wait(
                        in_flight, return_when=asyncio.FIRST_COMPLETED
                    )
                try:
                    # Stage 1: Preprocessing. NER + coref hold the CPU for up to seconds
                    # per doc, so it runs in a thread and the event loop (shared with
                    # ingestion in the `worker` command) keeps serving I/O meanwhile.
                    try:
                        stage_start = time.monotonic()
                        doc = await asyncio.to_thread(self._preprocessor.process, doc)
                        self._metrics.record_stage_latency(
                            "preprocessing",
                            time.monotonic() - stage_start,
                        )
                    except Exception as e:
                        errors += 1
                        logger.error(
                            "Error in preprocessing",
                            doc_id=doc.id,
                            error=str(e),
                        )
                        self._metrics.record_error(
                            "preprocessing",
                            type(e).__name__,
                            is_adapter=False,
                        )
                        await self._queue.nack(msg_id, str(e))
                        continue

                    # Check if filtered
                    if doc.should_filter:
                        filtered += 1
                        self._metrics.spam_filtered.labels(
                            platform=doc.platform,
                        ).inc()
                        ack_ids.append(msg_id)
                        continue

                    keys = self._deduplicator.collision_keys(doc)
                except Exception as e:
                    self._log_unexpected_error(doc, e)
                    errors += 1
                    continue

                after = {last_writer[key] for key in keys if key in last_writer}
                previous = tasks[-1][1] if tasks else None
                task = asyncio.create_task(self._store_and_finish(msg_id, doc, after, previous))
                for key in keys:
                    last_writer[key] = task
                tasks.append((msg_id, task))
                in_flight.add(task)

            outcomes = await asyncio.gather(*(task for _, task in tasks))
        except BaseException:
            # Cancelled mid-batch: stop the stores too, or they would race the
            # shutdown that closes their DB pool. Nothing was acked, so every
            # message is redelivered.
            for _, task in tasks:
                task.cancel()
            raise

        processed = outcomes.count("stored")
        duplicates = outcomes.count("duplicate")
        errors += outcomes.count("error")
        ack_ids += [
            msg_id
            for (msg_id, _), outcome in zip(tasks, outcomes, strict=True)
            if outcome != "error"
        ]

        # Acknowledge every finished message with one XACK. Unacked messages
        # stay pending and are redelivered (then caught as duplicates).
        try:
            await self._queue.ack_batch(ack_ids)
        except Exception as e:
            errors += 1
            logger.error("Failed to acknowledge batch", count=len(ack_ids), error=str(e))
            self._metrics.record_error("unknown", type(e).__name__, is_adapter=False)

        # Update metrics
        elapsed = time.monotonic() - start_time
        self._metrics.dedup_index_size.set(self._deduplicator.stats["index_size"])

        logger.info(
            "Batch processed",
            total=len(batch),
            processed=processed,
            filtered=filtered,
            duplicates=duplicates,
            errors=errors,
            elapsed_seconds=round(elapsed, 2),
        )

    async def _store_and_finish(
        self,
        msg_id: str,
        doc: NormalizedDocument,
        after: set[asyncio.Task[str]],
        previous: asyncio.Task[str] | None,
    ) -> str:
        """Stages 2-6 of one preprocessed doc: returns "stored", "duplicate" or "error".

        Waits for ``after`` (earlier docs sharing a dedup key) before its store,
        and for ``previous`` (the batch's prior doc) before stage 6.
        """
        assert self._repository is not None
        if after:
            await asyncio.wait(after)
        try:
            # Stage 2/3: Shared deduplication + transactional storage
            try:
                stage_start = time.monotonic()
                dedup_result = await self._deduplicator.store_if_unique(
                    doc,
                    repository=self._repository,
                )
                self._metrics.record_stage_latency(
                    "deduplication",
                    time.monotonic() - stage_start,
                )
            except Exception as e:
                logger.error(
                    "Error in deduplication/storage",
                    doc_id=doc.id,
                    error=str(e),
                )
                self._metrics.record_error(
                    "deduplication",
                    type(e).__name__,
                    is_adapter=False,
                )
                # Connection trouble is transient: leave the message pending so
                # XAUTOCLAIM redelivers it (and DLQs it after max attempts).
                # A nack would dead-letter it, and nothing replays the DLQ. Stores
                # overlap, so one dropped DB connection hits every doc in flight.
                if not isinstance(e, _TRANSIENT_STORE_ERRORS):
                    await self._queue.nack(msg_id, str(e))
                return "error"

            if dedup_result.is_duplicate:
                self._metrics.duplicates_detected.labels(
                    platform=doc.platform,
                ).inc()
                return "duplicate"

            # Stage 4: Queue for embedding generation
            if self._embedding_queue:
                try:
                    await self._embedding_queue.publish(doc.id)
                except Exception as e:
                    # Log but don't fail the document processing
                    logger.warning(
                        "Failed to queue embedding job",
                        doc_id=doc.id,
                        error=str(e),
                    )

            # Stage 5: Queue for sentiment analysis
            if self._sentiment_queue:
                try:
                    await self._sentiment_queue.publish(doc.id)
                except Exception as e:
                    # Log but don't fail the document processing
                    logger.warning(
                        "Failed to queue sentiment job",
                        doc_id=doc.id,
                        error=str(e),
                    )

            # Stage 6: Extract narrative claims (events/entities → claims), in
            # batch order: reconciliation reads the claims persisted before it.
            if self._claim_extraction_enabled and self._claim_repo is not None:
                if previous is not None:
                    await asyncio.wait({previous})
                await self._extract_and_persist_claims(doc, self._claim_repo)

            self._metrics.documents_stored.labels(
                platform=doc.platform,
            ).inc()
            return "stored"
        except Exception as e:
            # Catch any unexpected errors (e.g., from queue.nack itself)
            self._log_unexpected_error(doc, e)
            return "error"

    def _log_unexpected_error(self, doc: NormalizedDocument, e: Exception) -> None:
        logger.error(
            "Unexpected error processing document",
            doc_id=doc.id,
            error=str(e),
        )
        self._metrics.record_error(
            "unknown",
            type(e).__name__,
            is_adapter=False,
        )

    async def run_once(
        self,
        docs: list[NormalizedDocument],
        return_doc_ids: bool = False,
    ) -> dict[str, int] | tuple[dict[str, int], list[str]]:
        """
        Process a list of documents without queue.

        Useful for testing or manual processing.

        Args:
            docs: Documents to process
            return_doc_ids: If True, also return list of stored document IDs

        Returns:
            Processing statistics, or tuple of (stats, doc_ids) if return_doc_ids=True
        """
        await self._database.connect()
        self._repository = DocumentRepository(self._database)
        await self._deduplicator.connect()

        stats = {
            "total": len(docs),
            "processed": 0,
            "filtered": 0,
            "duplicates": 0,
            "errors": 0,
        }
        stored_doc_ids: list[str] = []

        # Build the claim repo + wire its subsystems (reconciliation, LLM pass)
        claim_repo = self._setup_claim_pipeline()

        try:
            for doc in docs:
                try:
                    doc = await asyncio.to_thread(self._preprocessor.process, doc)

                    if doc.should_filter:
                        stats["filtered"] += 1
                        continue

                    dedup_result = await self._deduplicator.store_if_unique(
                        doc,
                        repository=self._repository,
                    )
                    if dedup_result.is_duplicate:
                        stats["duplicates"] += 1
                        continue
                    stats["processed"] += 1
                    stored_doc_ids.append(doc.id)

                    # Stage 6: Extract narrative claims
                    if self._claim_extraction_enabled and claim_repo is not None:
                        await self._extract_and_persist_claims(doc, claim_repo)

                except Exception as e:
                    stats["errors"] += 1
                    logger.error("Error in run_once", error=str(e))

        finally:
            await self._deduplicator.close()
            await self._database.close()

        if return_doc_ids:
            return stats, stored_doc_ids
        return stats

    @property
    def is_running(self) -> bool:
        """Check if service is running."""
        return self._running

    async def health_check(self) -> dict[str, Any]:
        """
        Check health of the processing service.

        Returns:
            Dictionary with health status
        """
        queue_healthy = await self._queue.health_check()
        db_healthy = await self._database.health_check()
        embedding_queue_healthy = (
            await self._embedding_queue.health_check() if self._embedding_queue else None
        )
        sentiment_queue_healthy = (
            await self._sentiment_queue.health_check() if self._sentiment_queue else None
        )

        return {
            "running": self._running,
            "queue_healthy": queue_healthy,
            "database_healthy": db_healthy,
            "embedding_queue_healthy": embedding_queue_healthy,
            "sentiment_queue_healthy": sentiment_queue_healthy,
            "dedup_stats": self._deduplicator.stats,
        }
