"""Tests for SentimentWorker."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from src.ingestion.schemas import EngagementMetrics, NormalizedDocument, Platform
from src.sentiment.config import SentimentConfig
from src.sentiment.queue import SentimentJob, SentimentQueue
from src.sentiment.service import SentimentService
from src.sentiment.worker import SentimentWorker
from src.storage.database import Database
from src.storage.repository import DocumentRepository


def _make_document(
    doc_id: str,
    *,
    title: str | None = None,
    content: str = "Body text",
    sentiment: dict | None = None,
    entities_mentioned: list[dict] | None = None,
) -> NormalizedDocument:
    """Create a document for worker tests."""
    return NormalizedDocument(
        id=doc_id,
        platform=Platform.NEWS,
        url=f"https://example.com/{doc_id}",
        timestamp=datetime.now(UTC),
        author_id=f"author_{doc_id}",
        author_name=f"Author {doc_id}",
        content=content,
        content_type="article",
        title=title,
        engagement=EngagementMetrics(),
        sentiment=sentiment,
        entities_mentioned=entities_mentioned or [],
    )


@pytest.fixture
def mock_queue() -> AsyncMock:
    """Create a mock sentiment queue."""
    queue = AsyncMock(spec=SentimentQueue)
    queue.ack = AsyncMock()
    queue.nack = AsyncMock()
    queue.redis = MagicMock(xack=AsyncMock())
    return queue


@pytest.fixture
def mock_database() -> AsyncMock:
    """Create a mock database."""
    return AsyncMock(spec=Database)


@pytest.fixture
def mock_sentiment_service() -> AsyncMock:
    """Create a mock sentiment service."""
    service = AsyncMock(spec=SentimentService)
    service.analyze = AsyncMock()
    service.analyze_batch = AsyncMock()
    service.analyze_with_entities = AsyncMock()
    service.analyze_with_entities_batch = AsyncMock()
    return service


class TestSentimentWorker:
    """Tests for sentiment worker batch behavior."""

    @pytest.mark.asyncio
    async def test_fetch_documents_uses_bulk_repository_call(
        self,
        mock_database,
    ):
        """Should fetch documents with one get_by_ids call."""
        worker = SentimentWorker(database=mock_database)

        expected_documents = [
            _make_document("doc_plain", title="Plain title", content="Plain content"),
            _make_document("doc_entity", title="Entity title", content="Entity content"),
        ]
        mock_repo = AsyncMock(spec=DocumentRepository)
        mock_repo.get_by_ids = AsyncMock(return_value=expected_documents)
        mock_repo.get_by_id = AsyncMock()
        worker._repository = mock_repo

        documents = await worker._fetch_documents(["doc_plain", "doc_entity"])

        assert documents == expected_documents
        mock_repo.get_by_ids.assert_awaited_once_with(["doc_plain", "doc_entity"])
        mock_repo.get_by_id.assert_not_called()

    @pytest.mark.asyncio
    async def test_process_batch_uses_batch_and_entity_lanes(
        self,
        mock_queue,
        mock_database,
        mock_sentiment_service,
    ):
        """Should batch plain docs and entity docs in separate lanes, then write once."""
        config = SentimentConfig(enable_entity_sentiment=True, batch_size=4)
        worker = SentimentWorker(
            queue=mock_queue,
            database=mock_database,
            sentiment_service=mock_sentiment_service,
            config=config,
        )

        plain_doc = _make_document(
            "doc_plain",
            title="Plain title",
            content="Plain content",
        )
        entity_doc = _make_document(
            "doc_entity",
            title="Entity title",
            content="Entity content",
            entities_mentioned=[{"text": "NVIDIA", "type": "COMPANY"}],
        )

        plain_result = {"label": "positive", "confidence": 0.91}
        entity_result = {
            "label": "neutral",
            "confidence": 0.72,
            "entity_sentiments": [{"entity": "NVIDIA", "label": "positive"}],
        }
        mock_sentiment_service.analyze_batch.return_value = [plain_result]
        mock_sentiment_service.analyze_with_entities_batch.return_value = [entity_result]

        mock_repo = AsyncMock(spec=DocumentRepository)
        mock_repo.get_by_ids = AsyncMock(return_value=[plain_doc, entity_doc])
        mock_repo.update_sentiment_batch = AsyncMock(return_value={"doc_plain", "doc_entity"})
        worker._repository = mock_repo

        metrics = MagicMock()
        jobs = [
            SentimentJob(message_id="msg_plain", document_id="doc_plain"),
            SentimentJob(message_id="msg_entity", document_id="doc_entity"),
        ]

        with patch("src.sentiment.worker.get_metrics", return_value=metrics):
            await worker._process_batch(jobs)

        mock_sentiment_service.analyze_batch.assert_awaited_once_with(
            ["Plain title. Plain content"]
        )
        mock_sentiment_service.analyze.assert_not_called()
        mock_sentiment_service.analyze_with_entities.assert_not_called()
        mock_sentiment_service.analyze_with_entities_batch.assert_awaited_once_with(
            [("Entity title. Entity content", entity_doc.entities_mentioned)]
        )
        mock_repo.update_sentiment_batch.assert_awaited_once_with(
            [("doc_plain", plain_result), ("doc_entity", entity_result)]
        )
        assert mock_queue.redis.xack.await_args.args[2:] == ("msg_plain", "msg_entity")
        mock_queue.nack.assert_not_called()
        mock_queue.ack.assert_not_called()

    @pytest.mark.asyncio
    async def test_process_batch_nacks_plain_jobs_on_batch_result_mismatch(
        self,
        mock_queue,
        mock_database,
        mock_sentiment_service,
    ):
        """Should nack all plain jobs without acking when batch result count mismatches."""
        config = SentimentConfig(enable_entity_sentiment=True, batch_size=4)
        worker = SentimentWorker(
            queue=mock_queue,
            database=mock_database,
            sentiment_service=mock_sentiment_service,
            config=config,
        )

        plain_doc_one = _make_document(
            "doc_plain_1",
            title="Plain title one",
            content="Plain content one",
        )
        plain_doc_two = _make_document(
            "doc_plain_2",
            title="Plain title two",
            content="Plain content two",
        )

        mock_sentiment_service.analyze_batch.return_value = [
            {"label": "positive", "confidence": 0.91}
        ]

        mock_repo = AsyncMock(spec=DocumentRepository)
        mock_repo.get_by_ids = AsyncMock(return_value=[plain_doc_one, plain_doc_two])
        mock_repo.update_sentiment_batch = AsyncMock(return_value=set())
        worker._repository = mock_repo

        metrics = MagicMock()
        jobs = [
            SentimentJob(message_id="msg_plain_1", document_id="doc_plain_1"),
            SentimentJob(message_id="msg_plain_2", document_id="doc_plain_2"),
        ]

        with patch("src.sentiment.worker.get_metrics", return_value=metrics):
            await worker._process_batch(jobs)

        mock_sentiment_service.analyze_batch.assert_awaited_once_with(
            [
                "Plain title one. Plain content one",
                "Plain title two. Plain content two",
            ]
        )
        mock_repo.update_sentiment_batch.assert_not_called()
        mock_queue.ack.assert_not_called()
        mock_queue.redis.xack.assert_not_called()
        assert mock_queue.nack.await_args_list == [
            call("msg_plain_1", "analyze_batch returned 1 results for 2 jobs"),
            call("msg_plain_2", "analyze_batch returned 1 results for 2 jobs"),
        ]
