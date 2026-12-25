"""Tests for theme REST API endpoints."""

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from src.api.routes.themes import _normal_exception_or_raise
from src.factors.regimes import FactorRegimeContext
from src.graph.propagation import PropagationImpact
from src.narrative.schemas import NarrativeRun, NarrativeRunBucket
from src.sentiment.aggregation import AggregatedSentiment
from tests.test_api.conftest import _make_metrics, _make_theme


def test_gather_exception_helper_propagates_system_exceptions() -> None:
    normal_error = RuntimeError("provider failed")

    assert _normal_exception_or_raise(normal_error) is normal_error
    with pytest.raises(SystemExit, match="shutdown"):
        _normal_exception_or_raise(SystemExit("shutdown"))


def _make_narrative_run(run_id: str = "run_abc123", theme_id: str = "theme_abc123") -> NarrativeRun:
    return NarrativeRun(
        run_id=run_id,
        theme_id=theme_id,
        status="active",
        centroid=np.ones(768, dtype=np.float32),
        label="NVDA / AMD",
        started_at=datetime(2026, 2, 5, 8, 0, 0, tzinfo=UTC),
        last_document_at=datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC),
        doc_count=12,
        platform_first_seen={
            "news": "2026-02-05T08:00:00+00:00",
            "twitter": "2026-02-05T08:30:00+00:00",
            "reddit": "2026-02-05T09:15:00+00:00",
        },
        ticker_counts={"NVDA": 8, "AMD": 4},
        avg_sentiment=0.35,
        avg_authority=0.72,
        platform_count=3,
        current_rate_per_hour=8.5,
        current_acceleration=2.5,
        conviction_score=78.0,
        metadata={},
        created_at=datetime(2026, 2, 5, 8, 0, 0, tzinfo=UTC),
        updated_at=datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC),
    )


def _make_narrative_bucket(run_id: str = "run_abc123") -> NarrativeRunBucket:
    return NarrativeRunBucket(
        run_id=run_id,
        bucket_start=datetime(2026, 2, 5, 9, 30, 0, tzinfo=UTC),
        doc_count=4,
    )


# ── GET /themes ─────────────────────────────────────────


class TestListThemes:
    """Tests for the list themes endpoint."""

    def test_empty_list(self, client, mock_theme_repo):
        mock_theme_repo.get_all.return_value = []
        resp = client.get("/themes")
        assert resp.status_code == 200
        data = resp.json()
        assert data["themes"] == []
        assert data["total"] == 0
        assert "latency_ms" in data

    def test_returns_themes(self, client, mock_theme_repo):
        themes = [_make_theme("t1", "theme_one"), _make_theme("t2", "theme_two")]
        mock_theme_repo.get_all.return_value = themes

        resp = client.get("/themes")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert data["themes"][0]["theme_id"] == "t1"
        assert data["themes"][1]["theme_id"] == "t2"

    def test_centroid_excluded_by_default(self, client, mock_theme_repo):
        mock_theme_repo.get_all.return_value = [_make_theme()]

        resp = client.get("/themes")
        data = resp.json()
        assert data["themes"][0]["centroid"] is None

    def test_centroid_included_when_requested(self, client, mock_theme_repo):
        theme = _make_theme(centroid=np.ones(768, dtype=np.float32))
        mock_theme_repo.get_all.return_value = [theme]

        resp = client.get("/themes?include_centroid=true")
        data = resp.json()
        centroid = data["themes"][0]["centroid"]
        assert centroid is not None
        assert len(centroid) == 768

    def test_lifecycle_stage_filter(self, client, mock_theme_repo):
        mock_theme_repo.get_all.return_value = []

        resp = client.get("/themes?lifecycle_stage=accelerating")
        assert resp.status_code == 200
        mock_theme_repo.get_all.assert_called_once_with(
            lifecycle_stages=["accelerating"],
            limit=50 + 0,
            include_centroid=False,
        )

    def test_pagination(self, client, mock_theme_repo):
        themes = [_make_theme(f"t{i}") for i in range(5)]
        mock_theme_repo.get_all.return_value = themes

        resp = client.get("/themes?limit=2&offset=1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert data["themes"][0]["theme_id"] == "t1"
        assert data["themes"][1]["theme_id"] == "t2"

    def test_theme_fields(self, client, mock_theme_repo):
        theme = _make_theme()
        mock_theme_repo.get_all.return_value = [theme]

        resp = client.get("/themes")
        item = resp.json()["themes"][0]
        assert item["name"] == "gpu_nvidia_hbm"
        assert item["top_keywords"] == ["gpu", "nvidia", "hbm"]
        assert item["top_tickers"] == ["NVDA", "AMD"]
        assert item["lifecycle_stage"] == "emerging"
        assert item["document_count"] == 42
        assert item["description"] == "GPU and NVIDIA HBM memory theme"
        assert item["metadata"] == {"bertopic_topic_id": 3}
        assert "created_at" in item
        assert "updated_at" in item


# ── GET /themes/{theme_id} ──────────────────────────────


class TestGetTheme:
    """Tests for the get theme detail endpoint."""

    def test_found(self, client, mock_theme_repo):
        theme = _make_theme()
        mock_theme_repo.get_by_id.return_value = theme

        resp = client.get("/themes/theme_abc123")
        assert resp.status_code == 200
        data = resp.json()
        assert data["theme"]["theme_id"] == "theme_abc123"
        assert "latency_ms" in data

    def test_not_found(self, client, mock_theme_repo):
        mock_theme_repo.get_by_id.return_value = None

        resp = client.get("/themes/nonexistent")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"]

    def test_centroid_opt_in(self, client, mock_theme_repo):
        theme = _make_theme(centroid=np.ones(768, dtype=np.float32))
        mock_theme_repo.get_by_id.return_value = theme

        # Without centroid
        resp = client.get("/themes/theme_abc123")
        assert resp.json()["theme"]["centroid"] is None

        # With centroid
        resp = client.get("/themes/theme_abc123?include_centroid=true")
        assert resp.json()["theme"]["centroid"] is not None
        assert len(resp.json()["theme"]["centroid"]) == 768


class TestNarrativeEndpoints:
    """Tests for narrative momentum theme endpoints."""

    def test_get_momentum(self, client, mock_narrative_repo):
        run = _make_narrative_run()
        mock_narrative_repo.list_global_momentum.return_value = [
            {"run": run, "theme_name": "gpu_nvidia_hbm"},
        ]
        mock_narrative_repo.get_recent_alerts_batch.return_value = {run.run_id: []}
        mock_narrative_repo.get_recent_buckets_batch.return_value = {
            run.run_id: [_make_narrative_bucket(run.run_id)]
        }

        resp = client.get("/themes/momentum")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["runs"][0]["run_id"] == run.run_id
        assert data["runs"][0]["theme_name"] == "gpu_nvidia_hbm"
        assert data["runs"][0]["top_tickers"][0] == {"ticker": "NVDA", "count": 8}
        mock_narrative_repo.list_global_momentum.assert_awaited_once_with(
            limit=20,
            include_centroid=False,
        )
        mock_narrative_repo.get_recent_alerts_batch.assert_awaited_once_with(
            [run.run_id],
            limit_per_run=3,
        )
        mock_narrative_repo.get_recent_buckets_batch.assert_awaited_once_with(
            [run.run_id],
            limit_per_run=12,
        )
        mock_narrative_repo.get_recent_alerts.assert_not_called()
        mock_narrative_repo.get_recent_buckets.assert_not_called()

    def test_get_momentum_many_runs_uses_o1_batch_calls(self, client, mock_narrative_repo):
        runs = [_make_narrative_run(f"run_{i:03d}", f"theme_{i:03d}") for i in range(50)]
        mock_narrative_repo.list_global_momentum.return_value = [
            {"run": run, "theme_name": f"theme_{i:03d}"} for i, run in enumerate(runs)
        ]
        mock_narrative_repo.get_recent_alerts_batch.return_value = {r.run_id: [] for r in runs}
        mock_narrative_repo.get_recent_buckets_batch.return_value = {
            r.run_id: [_make_narrative_bucket(r.run_id)] for r in runs
        }

        resp = client.get("/themes/momentum?limit=50")
        assert resp.status_code == 200
        assert resp.json()["total"] == 50
        assert mock_narrative_repo.list_global_momentum.await_count == 1
        assert mock_narrative_repo.get_recent_alerts_batch.await_count == 1
        assert mock_narrative_repo.get_recent_buckets_batch.await_count == 1
        mock_narrative_repo.get_recent_alerts.assert_not_called()
        mock_narrative_repo.get_recent_buckets.assert_not_called()

    def test_get_theme_narratives(self, client, mock_theme_repo, mock_narrative_repo):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        run = _make_narrative_run()
        mock_narrative_repo.list_theme_runs.return_value = [run]
        mock_narrative_repo.get_recent_alerts_batch.return_value = {run.run_id: []}
        mock_narrative_repo.get_recent_buckets_batch.return_value = {
            run.run_id: [_make_narrative_bucket(run.run_id)]
        }

        resp = client.get("/themes/theme_abc123/narratives")
        assert resp.status_code == 200
        data = resp.json()
        assert data["theme_id"] == "theme_abc123"
        assert data["total"] == 1
        assert data["runs"][0]["run_id"] == run.run_id
        mock_narrative_repo.get_recent_alerts_batch.assert_awaited_once()
        mock_narrative_repo.get_recent_buckets_batch.assert_awaited_once()
        mock_narrative_repo.get_recent_alerts.assert_not_called()
        mock_narrative_repo.get_recent_buckets.assert_not_called()

    def test_get_theme_narrative_detail(self, client, mock_theme_repo, mock_narrative_repo):
        run = _make_narrative_run()
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_narrative_repo.get_by_id.return_value = run
        mock_narrative_repo.get_recent_alerts.return_value = []
        mock_narrative_repo.get_recent_buckets.return_value = [_make_narrative_bucket(run.run_id)]
        mock_narrative_repo.get_run_documents.return_value = [
            {
                "document_id": "doc_1",
                "platform": "news",
                "title": "NVIDIA momentum keeps building",
                "content_preview": "Strong AI demand keeps lifting GPU narrative.",
                "url": "https://example.com/doc",
                "author_name": "Jane Doe",
                "tickers": ["NVDA"],
                "authority_score": 0.8,
                "sentiment": {"label": "positive", "confidence": 0.9},
                "timestamp": datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC),
                "similarity": 0.91,
                "assigned_at": datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC),
            }
        ]

        resp = client.get("/themes/theme_abc123/narratives/run_abc123")
        assert resp.status_code == 200
        data = resp.json()
        assert data["run"]["run_id"] == run.run_id
        assert data["documents"][0]["document_id"] == "doc_1"
        assert data["documents"][0]["sentiment_label"] == "positive"

    def test_get_theme_narrative_documents(self, client, mock_theme_repo, mock_narrative_repo):
        run = _make_narrative_run()
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_narrative_repo.get_by_id.return_value = run
        mock_narrative_repo.get_run_documents.return_value = [
            {
                "document_id": "doc_1",
                "platform": "news",
                "title": "NVIDIA momentum keeps building",
                "content_preview": "Strong AI demand keeps lifting GPU narrative.",
                "url": "https://example.com/doc",
                "author_name": "Jane Doe",
                "tickers": ["NVDA"],
                "authority_score": 0.8,
                "sentiment": {"label": "positive", "confidence": 0.9},
                "timestamp": datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC),
                "similarity": 0.91,
                "assigned_at": datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC),
            }
        ]

        resp = client.get("/themes/theme_abc123/narratives/run_abc123/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert data["theme_id"] == "theme_abc123"
        assert data["run_id"] == "run_abc123"
        assert data["total"] == 1


class TestMarketCatalysts:
    """Tests for the market catalyst radar endpoint."""

    def test_get_market_catalysts(
        self,
        client,
        mock_theme_repo,
        mock_doc_repo,
        mock_narrative_repo,
        mock_graph_repo,
        mock_propagation_service,
    ):
        run = _make_narrative_run()
        metric = _make_metrics()
        metric.volume_zscore = 2.4
        metric.avg_authority = 0.78

        mock_narrative_repo.list_global_momentum.return_value = [
            {"run": run, "theme_name": "ai_training_demand"},
        ]
        theme = _make_theme(
            name="ai_training_demand",
            lifecycle_stage="accelerating",
            top_tickers=["NVDA", "AMD"],
        )
        mock_theme_repo.get_by_ids.return_value = {theme.theme_id: theme}
        mock_theme_repo.get_latest_metrics_batch.return_value = {theme.theme_id: metric}
        mock_narrative_repo.get_run_documents_batch.return_value = {
            run.run_id: [
                {
                    "document_id": "doc_1",
                    "platform": "news_api",
                    "title": "Cloud buyers keep chasing NVIDIA AI capacity",
                    "url": "https://example.com/doc-1",
                    "author_name": "Analyst One",
                    "authority_score": 0.92,
                    "sentiment": {"label": "positive", "confidence": 0.95},
                    "timestamp": datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC),
                },
                {
                    "document_id": "doc_2",
                    "platform": "twitter",
                    "title": "AMD also benefits from the same demand pulse",
                    "url": "https://example.com/doc-2",
                    "author_name": "Analyst Two",
                    "authority_score": 0.61,
                    "sentiment": {"label": "positive", "confidence": 0.8},
                    "timestamp": datetime(2026, 2, 5, 9, 45, 0, tzinfo=UTC),
                },
            ]
        }
        mock_doc_repo.get_events_by_tickers_batch.return_value = {
            theme.theme_id: [
                {
                    "event_id": "evt_1",
                    "doc_id": "doc_1",
                    "event_type": "product_launch",
                    "actor": "NVIDIA",
                    "action": "launched",
                    "object": "new AI GPU",
                    "time_ref": "Q1 2026",
                    "tickers": ["NVDA"],
                    "confidence": 0.84,
                    "created_at": datetime(2026, 2, 5, 8, 30, 0, tzinfo=UTC),
                },
            ]
        }
        graph_nodes = {
            "AVGO": SimpleNamespace(node_id="AVGO", node_type="ticker"),
            "MRVL": SimpleNamespace(node_id="MRVL", node_type="ticker"),
        }
        mock_graph_repo.get_node.side_effect = lambda node_id: graph_nodes.get(node_id)

        def propagate_side_effect(source_node: str, sentiment_delta: float):
            if source_node == "NVDA":
                return {
                    "AVGO": PropagationImpact(
                        node_id="AVGO",
                        impact=0.18,
                        depth=1,
                        path_relation="drives",
                        edge_confidence=0.75,
                    ),
                    "HBM3E": PropagationImpact(
                        node_id="HBM3E",
                        impact=0.21,
                        depth=1,
                        path_relation="drives",
                        edge_confidence=0.8,
                    ),
                }
            if source_node == "AMD":
                return {
                    "MRVL": PropagationImpact(
                        node_id="MRVL",
                        impact=0.12,
                        depth=2,
                        path_relation="supplies_to",
                        edge_confidence=0.72,
                    ),
                }
            return {}

        mock_propagation_service.propagate.side_effect = propagate_side_effect

        resp = client.get("/themes/catalysts?limit=5&days=7")
        assert resp.status_code == 200
        data = resp.json()

        assert data["total"] == 1
        catalyst = data["catalysts"][0]
        assert catalyst["theme_id"] == "theme_abc123"
        assert catalyst["bias"] == "bullish"
        assert catalyst["investment_signal"] == "product_momentum"
        assert catalyst["market_impact_score"] > 0
        assert catalyst["primary_tickers"][0] == {"ticker": "NVDA", "mention_count": 8}
        assert catalyst["related_tickers"][0]["ticker"] == "AVGO"
        assert catalyst["related_tickers"][1]["ticker"] == "MRVL"
        assert len(catalyst["related_tickers"]) == 2
        assert "HBM3E" not in {item["ticker"] for item in catalyst["related_tickers"]}
        assert catalyst["dominant_event_types"] == ["product_launch"]
        assert catalyst["evidence"][0]["document_id"] == "doc_1"
        assert "Bullish setup" in catalyst["summary"]
        mock_graph_repo.get_all_nodes.assert_not_called()

    def test_get_market_catalysts_empty(self, client, mock_narrative_repo):
        mock_narrative_repo.list_global_momentum.return_value = []

        resp = client.get("/themes/catalysts")
        assert resp.status_code == 200
        data = resp.json()
        assert data["catalysts"] == []
        assert data["total"] == 0

    def test_get_market_catalysts_o1_queries_with_real_repos(self) -> None:
        """Verify GET /themes/catalysts runs <= 7 SQL queries even with 30 runs."""
        from fastapi.testclient import TestClient

        from src.api.app import create_app
        from src.api.auth import verify_api_key
        from src.api.dependencies import (
            get_document_repository,
            get_graph_repository,
            get_narrative_repository,
            get_propagation_service,
            get_theme_repository,
        )
        from src.graph.causal_graph import CausalGraph
        from src.graph.propagation import SentimentPropagation
        from src.graph.storage import GraphRepository
        from src.narrative.repository import NarrativeRepository
        from src.storage.repository import DocumentRepository
        from src.themes.repository import ThemeRepository

        now = datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC)
        queries: list[str] = []

        class _CountingDB:
            async def fetch(self, sql: str, *args):
                queries.append(sql)
                if "FROM narrative_runs nr" in sql:
                    return [
                        {
                            "run_id": f"run_{i:02d}",
                            "theme_id": f"theme_{i:02d}",
                            "theme_name": f"theme_name_{i:02d}",
                            "status": "active",
                            "label": f"NVDA / AMD {i}",
                            "started_at": now,
                            "last_document_at": now,
                            "closed_at": None,
                            "doc_count": 10,
                            "platform_first_seen": {},
                            "ticker_counts": {"NVDA": 8, "AMD": 4},
                            "avg_sentiment": 0.4,
                            "avg_authority": 0.75,
                            "platform_count": 3,
                            "current_rate_per_hour": 8.0,
                            "current_acceleration": 2.0,
                            "conviction_score": 80.0 - i * 0.5,
                            "last_signal_at": None,
                            "metadata": {},
                            "created_at": now,
                            "updated_at": now,
                        }
                        for i in range(30)
                    ]
                if "FROM themes" in sql:
                    return [
                        {
                            "theme_id": f"theme_{i:02d}",
                            "name": f"theme_name_{i:02d}",
                            "description": "desc",
                            "top_keywords": ["gpu"],
                            "top_tickers": ["NVDA", "AMD"],
                            "top_entities": [],
                            "document_count": 20,
                            "lifecycle_stage": "accelerating",
                            "created_at": now,
                            "updated_at": now,
                            "metadata": {},
                            "deleted_at": None,
                        }
                        for i in range(30)
                    ]
                if "FROM theme_metrics" in sql:
                    return [
                        {
                            "theme_id": f"theme_{i:02d}",
                            "date": date(2026, 2, 5),
                            "document_count": 10,
                            "weighted_volume": 100.0,
                            "sentiment_score": 0.3,
                            "volume_zscore": 2.0,
                            "velocity": 0.1,
                            "acceleration": 0.05,
                            "avg_authority": 0.8,
                            "bullish_ratio": 0.7,
                        }
                        for i in range(30)
                    ]
                if "FROM ranked_nrd" in sql:
                    return [
                        {
                            "run_id": f"run_{i:02d}",
                            "id": f"doc_{i:02d}",
                            "platform": "news",
                            "title": f"Headline {i}",
                            "content_preview": "Preview",
                            "url": "https://example.com",
                            "author_name": "Analyst",
                            "tickers": ["NVDA"],
                            "authority_score": 0.85,
                            "sentiment": {"label": "positive", "confidence": 0.9},
                            "timestamp": now,
                            "similarity": 0.9,
                            "assigned_at": now,
                        }
                        for i in range(30)
                    ]
                if "FROM causal_edges" in sql:
                    return [
                        {
                            "source": "NVDA",
                            "target": "AVGO",
                            "relation": "drives",
                            "confidence": 0.8,
                        },
                        {
                            "source": "NVDA",
                            "target": "HBM3E",
                            "relation": "drives",
                            "confidence": 0.8,
                        },
                    ]
                if "FROM events" in sql:
                    return []
                if "FROM causal_nodes" in sql:
                    return [{"node_id": "AVGO"}]
                raise AssertionError(f"Unexpected SQL: {sql}")

            async def fetchrow(self, sql: str, *args):
                raise AssertionError(f"Unexpected fetchrow: {sql}")

        db = _CountingDB()
        theme_repo = ThemeRepository(db)  # type: ignore[arg-type]
        narrative_repo = NarrativeRepository(db)  # type: ignore[arg-type]
        doc_repo = DocumentRepository(db)  # type: ignore[arg-type]
        graph_repo = GraphRepository(db)  # type: ignore[arg-type]
        propagation = SentimentPropagation(CausalGraph(db))  # type: ignore[arg-type]

        app = create_app()
        app.dependency_overrides[verify_api_key] = lambda: "test-key"
        app.dependency_overrides[get_theme_repository] = lambda: theme_repo
        app.dependency_overrides[get_narrative_repository] = lambda: narrative_repo
        app.dependency_overrides[get_document_repository] = lambda: doc_repo
        app.dependency_overrides[get_graph_repository] = lambda: graph_repo
        app.dependency_overrides[get_propagation_service] = lambda: propagation

        with TestClient(app) as test_client:
            resp = test_client.get("/themes/catalysts?limit=10&days=7")

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 10
        assert len(queries) == 7
        assert all("centroid" not in q for q in queries)
        assert data["catalysts"][0]["related_tickers"][0]["ticker"] == "AVGO"
        assert "HBM3E" not in {t["ticker"] for t in data["catalysts"][0]["related_tickers"]}


# ── GET /themes/{theme_id}/documents ─────────────────────


class TestGetThemeDocuments:
    """Tests for the get theme documents endpoint."""

    def _make_slim_doc(self, doc_id: str = "news_article1") -> dict:
        """Create a slim projected document dict as returned by list_documents_by_theme."""
        return {
            "id": doc_id,
            "platform": "news",
            "url": "https://example.com/article",
            "timestamp": datetime(2026, 2, 5, 10, 0, 0, tzinfo=UTC),
            "author_name": "Jane Doe",
            "content_preview": (
                "NVIDIA announced new HBM3E support for H200 GPUs with improved memory bandwidth."
            ),
            "title": "NVIDIA HBM3E Announcement",
            "tickers": ["NVDA"],
            "authority_score": 0.85,
            "sentiment": {
                "label": "positive",
                "confidence": 0.92,
                "scores": {"positive": 0.92, "negative": 0.03, "neutral": 0.05},
            },
        }

    def test_returns_documents(self, client, mock_theme_repo, mock_doc_repo):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_doc_repo.list_documents_by_theme.return_value = [self._make_slim_doc()]

        resp = client.get("/themes/theme_abc123/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["theme_id"] == "theme_abc123"
        doc = data["documents"][0]
        assert doc["document_id"] == "news_article1"
        assert doc["platform"] == "news"
        assert doc["title"] == "NVIDIA HBM3E Announcement"
        assert doc["tickers"] == ["NVDA"]
        assert doc["authority_score"] == 0.85
        assert doc["sentiment_label"] == "positive"
        assert doc["sentiment_confidence"] == 0.92
        mock_doc_repo.get_documents_by_theme.assert_not_called()

    def test_content_preview_truncated(self, client, mock_theme_repo, mock_doc_repo):
        doc = self._make_slim_doc()
        doc["content_preview"] = "X" * 300
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_doc_repo.list_documents_by_theme.return_value = [doc]

        resp = client.get("/themes/theme_abc123/documents")
        preview = resp.json()["documents"][0]["content_preview"]
        assert len(preview) == 300

    def test_theme_not_found(self, client, mock_theme_repo):
        mock_theme_repo.get_by_id.return_value = None

        resp = client.get("/themes/nonexistent/documents")
        assert resp.status_code == 404

    def test_platform_filter(self, client, mock_theme_repo, mock_doc_repo):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_doc_repo.list_documents_by_theme.return_value = []

        resp = client.get("/themes/theme_abc123/documents?platform=twitter")
        assert resp.status_code == 200
        mock_doc_repo.list_documents_by_theme.assert_called_once_with(
            theme_id="theme_abc123",
            limit=50,
            offset=0,
            platform="twitter",
            min_authority=None,
        )

    def test_min_authority_filter(self, client, mock_theme_repo, mock_doc_repo):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_doc_repo.list_documents_by_theme.return_value = []

        resp = client.get("/themes/theme_abc123/documents?min_authority=0.5")
        assert resp.status_code == 200
        mock_doc_repo.list_documents_by_theme.assert_called_once_with(
            theme_id="theme_abc123",
            limit=50,
            offset=0,
            platform=None,
            min_authority=0.5,
        )

    def test_pagination(self, client, mock_theme_repo, mock_doc_repo):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_doc_repo.list_documents_by_theme.return_value = []

        resp = client.get("/themes/theme_abc123/documents?limit=10&offset=20")
        assert resp.status_code == 200
        mock_doc_repo.list_documents_by_theme.assert_called_once_with(
            theme_id="theme_abc123",
            limit=10,
            offset=20,
            platform=None,
            min_authority=None,
        )

    def test_doc_without_sentiment(self, client, mock_theme_repo, mock_doc_repo):
        doc = self._make_slim_doc()
        doc["sentiment"] = None
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_doc_repo.list_documents_by_theme.return_value = [doc]

        resp = client.get("/themes/theme_abc123/documents")
        item = resp.json()["documents"][0]
        assert item["sentiment_label"] is None
        assert item["sentiment_confidence"] is None


# ── GET /themes/{theme_id}/sentiment ─────────────────────


class TestGetThemeSentiment:
    """Tests for the theme sentiment aggregation endpoint."""

    def test_aggregation_flow(self, client, mock_theme_repo, mock_doc_repo, mock_aggregator):
        mock_theme_repo.get_by_id.return_value = _make_theme()

        # Return some sentiment rows
        now = datetime.now(UTC)
        mock_doc_repo.get_sentiments_for_theme.return_value = [
            {
                "document_id": "d1",
                "timestamp": now - timedelta(hours=2),
                "platform": "news",
                "authority_score": 0.8,
                "sentiment": {
                    "label": "positive",
                    "confidence": 0.9,
                    "scores": {"positive": 0.9, "negative": 0.05, "neutral": 0.05},
                },
            },
            {
                "document_id": "d2",
                "timestamp": now - timedelta(hours=5),
                "platform": "twitter",
                "authority_score": 0.6,
                "sentiment": {
                    "label": "negative",
                    "confidence": 0.7,
                    "scores": {"positive": 0.1, "negative": 0.7, "neutral": 0.2},
                },
            },
        ]

        # Mock aggregator return value
        mock_aggregator.aggregate_theme_sentiment.return_value = AggregatedSentiment(
            theme_id="theme_abc123",
            ticker=None,
            window_start=now - timedelta(days=7),
            window_end=now,
            document_count=2,
            bullish_ratio=0.55,
            bearish_ratio=0.35,
            neutral_ratio=0.10,
            avg_confidence=0.80,
            avg_authority=0.70,
            sentiment_velocity=0.02,
            extreme_sentiment=None,
        )

        resp = client.get("/themes/theme_abc123/sentiment?window_days=7")
        assert resp.status_code == 200
        data = resp.json()
        assert data["theme_id"] == "theme_abc123"
        assert data["bullish_ratio"] == 0.55
        assert data["bearish_ratio"] == 0.35
        assert data["neutral_ratio"] == 0.10
        assert data["document_count"] == 2
        assert data["sentiment_velocity"] == 0.02
        assert data["extreme_sentiment"] is None
        assert "latency_ms" in data

    def test_theme_not_found(self, client, mock_theme_repo):
        mock_theme_repo.get_by_id.return_value = None

        resp = client.get("/themes/nonexistent/sentiment")
        assert resp.status_code == 404

    def test_skips_invalid_sentiment_rows(
        self,
        client,
        mock_theme_repo,
        mock_doc_repo,
        mock_aggregator,
    ):
        mock_theme_repo.get_by_id.return_value = _make_theme()

        # Mix of valid and invalid rows
        now = datetime.now(UTC)
        mock_doc_repo.get_sentiments_for_theme.return_value = [
            {
                "document_id": "d1",
                "timestamp": now,
                "platform": "news",
                "authority_score": 0.8,
                "sentiment": {"label": "positive", "confidence": 0.9, "scores": {}},
            },
            {
                "document_id": "d2",
                "timestamp": now,
                "platform": "news",
                "authority_score": 0.5,
                "sentiment": {"label": "invalid_label", "confidence": 0.5, "scores": {}},
            },
            {
                "document_id": "d3",
                "timestamp": now,
                "platform": "news",
                "authority_score": 0.5,
                "sentiment": None,  # Missing sentiment
            },
        ]

        mock_aggregator.aggregate_theme_sentiment.return_value = AggregatedSentiment(
            theme_id="theme_abc123",
            ticker=None,
            window_start=now - timedelta(days=7),
            window_end=now,
            document_count=1,
            bullish_ratio=1.0,
            bearish_ratio=0.0,
            neutral_ratio=0.0,
            avg_confidence=0.9,
            avg_authority=0.8,
        )

        resp = client.get("/themes/theme_abc123/sentiment")
        assert resp.status_code == 200

        # Verify only 1 valid DocumentSentiment was passed to aggregator
        call_args = mock_aggregator.aggregate_theme_sentiment.call_args
        doc_sentiments = call_args.kwargs.get("document_sentiments") or call_args[1].get(
            "document_sentiments"
        )
        if doc_sentiments is None:
            # positional arg
            doc_sentiments = call_args[0][2]
        assert len(doc_sentiments) == 1
        assert doc_sentiments[0].document_id == "d1"

    def test_empty_sentiment(self, client, mock_theme_repo, mock_doc_repo, mock_aggregator):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_doc_repo.get_sentiments_for_theme.return_value = []

        now = datetime.now(UTC)
        mock_aggregator.aggregate_theme_sentiment.return_value = AggregatedSentiment(
            theme_id="theme_abc123",
            ticker=None,
            window_start=now - timedelta(days=7),
            window_end=now,
            document_count=0,
            bullish_ratio=0.0,
            bearish_ratio=0.0,
            neutral_ratio=0.0,
            avg_confidence=0.0,
            avg_authority=None,
        )

        resp = client.get("/themes/theme_abc123/sentiment")
        assert resp.status_code == 200
        assert resp.json()["document_count"] == 0


# ── GET /themes/{theme_id}/metrics ───────────────────────


class TestGetThemeMetrics:
    """Tests for the theme metrics endpoint."""

    def test_returns_metrics(self, client, mock_theme_repo):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        metrics = [
            _make_metrics(target_date=date(2026, 2, 3)),
            _make_metrics(target_date=date(2026, 2, 4)),
            _make_metrics(target_date=date(2026, 2, 5)),
        ]
        mock_theme_repo.get_metrics_range.return_value = metrics

        resp = client.get("/themes/theme_abc123/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3
        assert data["theme_id"] == "theme_abc123"
        assert data["metrics"][0]["date"] == "2026-02-03"
        assert data["metrics"][0]["document_count"] == 10
        assert data["metrics"][0]["sentiment_score"] == 0.3
        assert data["metrics"][0]["bullish_ratio"] == 0.6

    def test_theme_not_found(self, client, mock_theme_repo):
        mock_theme_repo.get_by_id.return_value = None

        resp = client.get("/themes/nonexistent/metrics")
        assert resp.status_code == 404

    def test_custom_date_range(self, client, mock_theme_repo):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_theme_repo.get_metrics_range.return_value = []

        resp = client.get("/themes/theme_abc123/metrics?start_date=2026-01-01&end_date=2026-01-31")
        assert resp.status_code == 200
        mock_theme_repo.get_metrics_range.assert_called_once_with(
            theme_id="theme_abc123",
            start=date(2026, 1, 1),
            end=date(2026, 1, 31),
        )

    def test_default_date_range(self, client, mock_theme_repo):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_theme_repo.get_metrics_range.return_value = []

        resp = client.get("/themes/theme_abc123/metrics")
        assert resp.status_code == 200

        # Should default to last 30 days
        call_args = mock_theme_repo.get_metrics_range.call_args
        assert call_args.kwargs["end"] == date.today()
        assert call_args.kwargs["start"] == date.today() - timedelta(days=30)

    def test_empty_metrics(self, client, mock_theme_repo):
        mock_theme_repo.get_by_id.return_value = _make_theme()
        mock_theme_repo.get_metrics_range.return_value = []

        resp = client.get("/themes/theme_abc123/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["metrics"] == []


# ── GET /themes/ranked ─────────────────────────────────


class TestRankedThemes:
    """Tests for the ranked themes endpoint."""

    def test_empty_ranked(self, client, mock_ranking_service):
        mock_ranking_service.get_actionable.return_value = []

        resp = client.get("/themes/ranked")
        assert resp.status_code == 200
        data = resp.json()
        assert data["themes"] == []
        assert data["total"] == 0
        assert data["strategy"] == "swing"
        assert "latency_ms" in data

    def test_returns_ranked_themes(self, client, mock_ranking_service):
        from src.themes.ranking import RankedTheme

        theme = _make_theme("t1", "ranked_theme", lifecycle_stage="accelerating")
        ranked = RankedTheme(
            theme_id="t1",
            theme=theme,
            score=8.5,
            tier=1,
            components={
                "volume_component": 2.0,
                "compellingness_component": 2.5,
                "lifecycle_multiplier": 1.2,
                "volume_zscore": 3.0,
                "strategy": "swing",
            },
        )
        mock_ranking_service.get_actionable.return_value = [ranked]

        resp = client.get("/themes/ranked")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        item = data["themes"][0]
        assert item["theme"]["theme_id"] == "t1"
        assert item["score"] == 8.5
        assert item["tier"] == 1
        assert "volume_component" in item["components"]

    def test_strategy_param(self, client, mock_ranking_service):
        mock_ranking_service.get_actionable.return_value = []

        resp = client.get("/themes/ranked?strategy=position")
        assert resp.status_code == 200
        data = resp.json()
        assert data["strategy"] == "position"
        mock_ranking_service.get_actionable.assert_called_once_with(
            strategy="position",
            max_tier=3,
        )

    def test_max_tier_param(self, client, mock_ranking_service):
        mock_ranking_service.get_actionable.return_value = []

        resp = client.get("/themes/ranked?max_tier=1")
        assert resp.status_code == 200
        mock_ranking_service.get_actionable.assert_called_once_with(
            strategy="swing",
            max_tier=1,
        )

    def test_limit_param(self, client, mock_ranking_service, mock_factor_regime_service):
        from src.themes.ranking import RankedTheme

        # Return 5 ranked themes
        ranked = [
            RankedTheme(
                theme_id=f"t{i}",
                theme=_make_theme(f"t{i}"),
                score=float(10 - i),
                tier=2,
                components={},
            )
            for i in range(5)
        ]
        mock_ranking_service.get_actionable.return_value = ranked
        context = FactorRegimeContext(
            factor_id="census:imports:hs854232:value",
            provider="census",
            name="Memory imports",
            observation_date=date(2026, 4, 1),
            value=100.0,
            units="usd",
            regime="observed",
            available_at=datetime(2026, 5, 15, tzinfo=UTC),
            relevance_tags=["memory"],
        )
        mock_factor_regime_service.build_ranked_context_map.return_value = {
            "t0": [context.to_dict()]
        }

        resp = client.get("/themes/ranked?limit=2")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert data["themes"][0]["factor_context"] == [context.to_dict()]
        mock_factor_regime_service.build_ranked_context_map.assert_awaited_once()
        context_ranked = mock_factor_regime_service.build_ranked_context_map.call_args.args[0]
        assert [ranked_theme.theme_id for ranked_theme in context_ranked] == ["t0", "t1"]

    def test_invalid_strategy(self, client, mock_ranking_service):
        resp = client.get("/themes/ranked?strategy=invalid")
        assert resp.status_code == 400
        assert "Invalid strategy" in resp.json()["detail"]

    def test_ranked_does_not_conflict_with_theme_id(self, client, mock_theme_repo):
        """Ensure /themes/ranked is not captured by /themes/{theme_id}."""
        # If routing is wrong, this would try to look up theme_id="ranked"
        # and return 404. Instead it should return 200 from the ranked endpoint.
        resp = client.get("/themes/ranked")
        assert resp.status_code == 200


class TestGetThemeAttribution:
    """Tests for the document→metric attribution endpoint."""

    def test_returns_ranked_contributions(self, client, mock_theme_repo):
        from src.api.dependencies import get_attribution_service
        from src.themes.attribution import DocumentContribution

        mock_theme_repo.get_by_id.return_value = _make_theme()
        contribs = [
            DocumentContribution(
                document_id="d1",
                timestamp=datetime(2026, 6, 1, tzinfo=UTC),
                platform="news",
                weight=2.0,
                polarity=1.0,
                sentiment_contribution=0.6,
                volume_contribution=0.5,
            ),
            DocumentContribution(
                document_id="d2",
                timestamp=datetime(2026, 6, 1, tzinfo=UTC),
                platform="x",
                weight=1.0,
                polarity=-1.0,
                sentiment_contribution=-0.3,
                volume_contribution=0.25,
            ),
        ]

        captured = {}

        class _StubService:
            async def attribute_theme(self, theme_id, **kwargs):
                captured["theme_id"] = theme_id
                captured.update(kwargs)
                return contribs

        client.app.dependency_overrides[get_attribution_service] = lambda: _StubService()

        resp = client.get("/themes/theme_abc123/attribution?window_days=14&limit=5")
        assert resp.status_code == 200
        data = resp.json()
        assert data["theme_id"] == "theme_abc123"
        assert data["window_days"] == 14
        assert data["count"] == 2
        assert data["contributions"][0]["document_id"] == "d1"
        assert data["contributions"][0]["sentiment_contribution"] == 0.6
        # Query params are forwarded to the service (regression guard).
        assert captured == {"theme_id": "theme_abc123", "window_days": 14, "limit": 5}

    def test_not_found(self, client, mock_theme_repo):
        mock_theme_repo.get_by_id.return_value = None
        resp = client.get("/themes/nonexistent/attribution")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"]
