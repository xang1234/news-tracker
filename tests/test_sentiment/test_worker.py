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


_TSMC_CONTENT = "Shares rose after TSMC raised its capex guidance."
_TSMC_START = _TSMC_CONTENT.index("TSMC")
_RESULT = {"label": "positive", "confidence": 0.9}


def _titled_tsmc_doc() -> NormalizedDocument:
    """A titled doc whose entity offsets index its content, as NER stores them."""
    return _make_document(
        "doc_entity",
        title="Chip stocks rally",
        content=_TSMC_CONTENT,
        entities_mentioned=[
            {"text": "TSMC", "type": "COMPANY", "start": _TSMC_START, "end": _TSMC_START + 4}
        ],
    )


def _entity_spans(text: str, entities: list[dict]) -> list[str]:
    return [text[e["start"] : e["end"]] for e in entities]


def _entity_worker(queue, database, service, doc: NormalizedDocument) -> SentimentWorker:
    worker = SentimentWorker(
        queue=queue,
        database=database,
        sentiment_service=service,
        config=SentimentConfig(enable_entity_sentiment=True),
    )
    repo = AsyncMock(spec=DocumentRepository)
    repo.get_by_ids = AsyncMock(return_value=[doc])
    repo.update_sentiment_batch = AsyncMock(return_value={doc.id})
    worker._repository = repo
    return worker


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
    async def test_entity_offsets_follow_the_prepended_title(
        self,
        mock_queue,
        mock_database,
        mock_sentiment_service,
    ):
        """NER offsets index doc.content, but the scored text starts with the title."""
        doc = _titled_tsmc_doc()
        worker = _entity_worker(mock_queue, mock_database, mock_sentiment_service, doc)
        mock_sentiment_service.analyze_with_entities_batch.return_value = [_RESULT]

        with patch("src.sentiment.worker.get_metrics", return_value=MagicMock()):
            await worker._process_batch([SentimentJob(message_id="m", document_id="doc_entity")])

        [(text, entities)] = mock_sentiment_service.analyze_with_entities_batch.await_args.args[0]
        assert _entity_spans(text, entities) == ["TSMC"]
        assert doc.entities_mentioned[0]["start"] == _TSMC_START  # stored offsets untouched

    @pytest.mark.asyncio
    async def test_per_document_retry_keeps_offsets_shifted(
        self,
        mock_queue,
        mock_database,
        mock_sentiment_service,
    ):
        """The fallback after a failed entity batch scores the same shifted input."""
        doc = _titled_tsmc_doc()
        worker = _entity_worker(mock_queue, mock_database, mock_sentiment_service, doc)
        mock_sentiment_service.analyze_with_entities_batch.side_effect = RuntimeError("batch")
        mock_sentiment_service.analyze_with_entities.return_value = _RESULT

        with patch("src.sentiment.worker.get_metrics", return_value=MagicMock()):
            await worker._process_batch([SentimentJob(message_id="m", document_id="doc_entity")])

        text, entities = mock_sentiment_service.analyze_with_entities.await_args.args
        assert _entity_spans(text, entities) == ["TSMC"]

    @pytest.mark.asyncio
    async def test_run_once_keeps_offsets_shifted(self, mock_database, mock_sentiment_service):
        """The queue-less backfill path scores the same shifted input."""
        doc = _titled_tsmc_doc()
        worker = _entity_worker(None, mock_database, mock_sentiment_service, doc)
        mock_sentiment_service.analyze_with_entities.return_value = _RESULT

        with (
            patch("src.sentiment.worker.DocumentRepository", return_value=worker._repository),
            patch("src.sentiment.worker.redis.from_url", return_value=AsyncMock()),
        ):
            stats = await worker.run_once(["doc_entity"])

        assert stats["processed"] == 1
        text, entities = mock_sentiment_service.analyze_with_entities.await_args.args
        assert _entity_spans(text, entities) == ["TSMC"]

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


class _MemoryDocuments:
    """Documents-table stand-in. A batch UPDATE is one statement, so a bad row fails it whole."""

    def __init__(self, docs: list[NormalizedDocument], poison: set[str]) -> None:
        self.docs = {d.id: d for d in docs}
        self.sentiment: dict[str, dict] = {}
        self.poison = poison

    async def get_by_ids(self, ids: list[str]) -> list[NormalizedDocument]:
        return [
            self.docs[i].model_copy(update={"sentiment": self.sentiment.get(i)})
            for i in ids
            if i in self.docs
        ]

    async def update_sentiment_batch(self, updates: list[tuple[str, dict]]) -> set[str]:
        if any(doc_id in self.poison for doc_id, _ in updates):
            raise ValueError("invalid input syntax for type json")
        self.sentiment.update(updates)
        return {doc_id for doc_id, _ in updates}

    async def update_sentiment(self, doc_id: str, sentiment: dict) -> bool:
        if doc_id in self.poison:
            raise ValueError("invalid input syntax for type json")
        self.sentiment[doc_id] = sentiment
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("entities", [False, True])
async def test_bad_row_dead_letters_only_itself_and_redelivery_converges(
    mock_queue, mock_database, mock_sentiment_service, entities
):
    """A failed batch write falls back to per-document writes (main's semantics): only the
    bad document is nacked, and redelivering the batch converges to the all-written state."""
    ents = [{"text": "NVIDIA", "type": "COMPANY", "start": 0, "end": 6}] if entities else []
    docs = [
        _make_document(f"doc_{i}", content=f"NVIDIA text {i}", entities_mentioned=ents)
        for i in range(4)
    ]
    repo = _MemoryDocuments(docs, poison={"doc_2"})

    def result(text: str) -> dict:
        return {"label": "positive", "confidence": 0.9, "text": text}

    mock_sentiment_service.analyze_batch.side_effect = lambda texts: [result(t) for t in texts]
    mock_sentiment_service.analyze_with_entities_batch.side_effect = lambda items: [
        result(t) for t, _ in items
    ]
    worker = SentimentWorker(
        queue=mock_queue,
        database=mock_database,
        sentiment_service=mock_sentiment_service,
        config=SentimentConfig(enable_entity_sentiment=True),
    )
    worker._repository = repo
    jobs = [SentimentJob(message_id=f"msg_{i}", document_id=f"doc_{i}") for i in range(4)]

    await worker._process_batch(jobs)

    assert [c.args[0] for c in mock_queue.nack.await_args_list] == ["msg_2"]
    assert mock_queue.redis.xack.await_args.args[2:] == ("msg_0", "msg_1", "msg_3")
    assert repo.sentiment == {f"doc_{i}": result(f"NVIDIA text {i}") for i in (0, 1, 3)}

    repo.poison.clear()  # the bad row is fixed and the whole batch is redelivered
    await worker._process_batch(jobs)

    assert repo.sentiment == {f"doc_{i}": result(f"NVIDIA text {i}") for i in range(4)}
    assert mock_queue.nack.await_count == 1


@pytest.mark.asyncio
async def test_failed_entity_batch_retries_each_document(
    mock_queue, mock_database, mock_sentiment_service
):
    """A failed entity batch is retried per document, so one bad document is the only nack."""
    ents = [{"text": "NVIDIA", "type": "COMPANY", "start": 0, "end": 6}]
    docs = [
        _make_document(f"doc_{i}", content=f"NVIDIA {i}", entities_mentioned=ents) for i in range(3)
    ]
    repo = _MemoryDocuments(docs, poison=set())

    async def one(text: str, _ents: list) -> dict:
        if text.endswith("1"):
            raise ValueError("bad entity span")
        return {"label": "neutral", "confidence": 0.5}

    mock_sentiment_service.analyze_with_entities_batch.side_effect = ValueError("bad entity span")
    mock_sentiment_service.analyze_with_entities.side_effect = one
    worker = SentimentWorker(
        queue=mock_queue,
        database=mock_database,
        sentiment_service=mock_sentiment_service,
        config=SentimentConfig(enable_entity_sentiment=True),
    )
    worker._repository = repo

    await worker._process_batch(
        [SentimentJob(message_id=f"msg_{i}", document_id=f"doc_{i}") for i in range(3)]
    )

    assert [c.args[0] for c in mock_queue.nack.await_args_list] == ["msg_1"]
    assert set(repo.sentiment) == {"doc_0", "doc_2"}
