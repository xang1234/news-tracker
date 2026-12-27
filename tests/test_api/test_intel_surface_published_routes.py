"""Tests for intel_surface assertion/claim routes using published objects only."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.auth import verify_api_key
from src.api.dependencies import get_database
from src.api.routes.intel_surface import router


def _ts(hour: int) -> datetime:
    return datetime(2026, 4, 16, hour, 0, 0, tzinfo=UTC)


class _FakeDB:
    def __init__(self) -> None:
        self.active_pointers = {
            "narrative": "manifest_narrative_active",
            "filing": "manifest_filing_active",
        }
        self.rows = [
            {
                "object_id": "obj_assert_1_new",
                "manifest_id": "manifest_narrative_active",
                "object_type": "assertion",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "narrative",
                "run_id": "run_1",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(12),
                "updated_at": _ts(13),
                "payload": {
                    "assertion_id": "asrt_1",
                    "subject_concept_id": "concept_issuer_nvidia",
                    "predicate": "supplies_to",
                    "object_concept_id": "concept_issuer_msft",
                    "confidence": 0.82,
                    "status": "active",
                    "support_count": 3,
                    "contradiction_count": 1,
                    "source_diversity": 2,
                    "claim_links": [
                        {
                            "claim_id": "claim_1",
                            "link_type": "support",
                            "contribution_weight": 0.9,
                        }
                    ],
                },
            },
            {
                "object_id": "obj_assert_1_old",
                "manifest_id": "manifest_narrative_prev",
                "object_type": "assertion",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "narrative",
                "run_id": "run_0",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(11),
                "updated_at": _ts(11),
                "payload": {
                    "assertion_id": "asrt_1",
                    "subject_concept_id": "concept_issuer_nvidia",
                    "predicate": "supplies_to",
                    "object_concept_id": "concept_issuer_msft",
                    "confidence": 0.51,
                    "status": "active",
                    "support_count": 2,
                    "contradiction_count": 0,
                    "source_diversity": 1,
                },
            },
            {
                "object_id": "obj_assert_2",
                "manifest_id": "manifest_narrative_active",
                "object_type": "assertion",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "narrative",
                "run_id": "run_1",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(10),
                "updated_at": _ts(10),
                "payload": {
                    "assertion_id": "asrt_2",
                    "subject_concept_id": "concept_issuer_amd",
                    "predicate": "competes_with",
                    "object_concept_id": "concept_issuer_intel",
                    "confidence": 0.25,
                    "status": "active",
                    "support_count": 1,
                    "contradiction_count": 0,
                    "source_diversity": 1,
                },
            },
            {
                "object_id": "obj_assert_3_new",
                "manifest_id": "manifest_narrative_active",
                "object_type": "assertion",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "narrative",
                "run_id": "run_1",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(5),
                "updated_at": _ts(5),
                "payload": {
                    "assertion_id": "asrt_3",
                    "subject_concept_id": "concept_issuer_hynix",
                    "predicate": "depends_on",
                    "object_concept_id": "concept_tech_hbm",
                    "confidence": 0.1,
                    "status": "active",
                    "support_count": 1,
                    "contradiction_count": 0,
                    "source_diversity": 1,
                },
            },
            {
                "object_id": "obj_assert_3_old",
                "manifest_id": "manifest_narrative_prev",
                "object_type": "assertion",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "narrative",
                "run_id": "run_0",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(4),
                "updated_at": _ts(4),
                "payload": {
                    "assertion_id": "asrt_3",
                    "subject_concept_id": "concept_issuer_hynix",
                    "predicate": "depends_on",
                    "object_concept_id": "concept_tech_hbm",
                    "confidence": 0.9,
                    "status": "active",
                    "support_count": 4,
                    "contradiction_count": 0,
                    "source_diversity": 2,
                },
            },
            {
                "object_id": "obj_claim_1_new",
                "manifest_id": "manifest_narrative_active",
                "object_type": "claim",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "narrative",
                "run_id": "run_1",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(9),
                "updated_at": _ts(9),
                "payload": {
                    "claim_id": "claim_1",
                    "claim_key": "key_1",
                    "source_id": "doc_1_new",
                    "source_type": "news",
                    "subject_text": "NVIDIA",
                    "predicate": "supplies_to",
                    "object_text": "Microsoft",
                    "confidence": 0.9,
                    "status": "active",
                    "assertion_id": "asrt_1",
                },
            },
            {
                "object_id": "obj_claim_1_old",
                "manifest_id": "manifest_narrative_prev",
                "object_type": "claim",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "narrative",
                "run_id": "run_0",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(8),
                "updated_at": _ts(8),
                "payload": {
                    "claim_id": "claim_1",
                    "claim_key": "key_1_old",
                    "source_id": "doc_1_old",
                    "source_type": "news",
                    "subject_text": "NVIDIA",
                    "predicate": "supplies_to",
                    "object_text": "Microsoft",
                    "confidence": 0.3,
                    "status": "active",
                    "assertion_id": "asrt_1",
                },
            },
            {
                "object_id": "obj_claim_2",
                "manifest_id": "manifest_narrative_active",
                "object_type": "claim",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "narrative",
                "run_id": "run_1",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(7),
                "updated_at": _ts(7),
                "payload": {
                    "claim_id": "claim_2",
                    "claim_key": "key_2",
                    "source_id": "doc_2",
                    "source_type": "reddit",
                    "subject_text": "NVIDIA",
                    "predicate": "supplies_to",
                    "object_text": "Microsoft",
                    "confidence": 0.7,
                    "status": "active",
                    "assertion_ids": ["asrt_1"],
                },
            },
            {
                "object_id": "obj_claim_3",
                "manifest_id": "manifest_filing_active",
                "object_type": "claim",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "filing",
                "run_id": "run_2",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(6),
                "updated_at": _ts(6),
                "payload": {
                    "claim_id": "claim_3",
                    "claim_key": "key_3",
                    "source_id": "doc_3",
                    "source_type": "sec_filing",
                    "subject_text": "Intel",
                    "predicate": "develops_technology",
                    "object_text": "Gaudi",
                    "confidence": 0.6,
                    "status": "active",
                    "assertion_id": "asrt_other",
                },
            },
            {
                "object_id": "obj_assert_unactivated",
                "manifest_id": "manifest_narrative_sealed",
                "object_type": "assertion",
                "publish_state": "published",
                "contract_version": "1.0.0",
                "lane": "narrative",
                "run_id": "run_3",
                "valid_from": None,
                "valid_to": None,
                "created_at": _ts(14),
                "updated_at": _ts(14),
                "payload": {
                    "assertion_id": "asrt_unactivated",
                    "subject_concept_id": "concept_issuer_broadcom",
                    "predicate": "supplies_to",
                    "object_concept_id": "concept_issuer_google",
                    "confidence": 0.91,
                    "status": "active",
                    "support_count": 4,
                    "contradiction_count": 0,
                    "source_diversity": 2,
                },
            },
        ]

    def _active_rows(self, object_type: str | None = None) -> list[dict[str, Any]]:
        rows = [
            r
            for r in self.rows
            if r["publish_state"] == "published"
            and self.active_pointers.get(r["lane"]) == r["manifest_id"]
        ]
        if object_type is not None:
            rows = [r for r in rows if r["object_type"] == object_type]
        return sorted(rows, key=lambda r: r["created_at"], reverse=True)

    @staticmethod
    def _assertion_key(row: dict[str, Any]) -> str:
        payload = row["payload"]
        assertion_id = payload.get("assertion_id")
        return assertion_id if assertion_id else row["object_id"]

    @staticmethod
    def _claim_key(row: dict[str, Any]) -> str:
        payload = row["payload"]
        claim_id = payload.get("claim_id")
        return claim_id if claim_id else row["object_id"]

    @staticmethod
    def _dedupe_latest(rows: list[dict[str, Any]], key_fn) -> list[dict[str, Any]]:
        deduped: dict[str, dict[str, Any]] = {}
        for row in sorted(rows, key=lambda r: r["created_at"], reverse=True):
            key = key_fn(row)
            if key not in deduped:
                deduped[key] = row
        return sorted(deduped.values(), key=lambda r: r["created_at"], reverse=True)

    @staticmethod
    def _claim_matches_assertion(
        payload: dict[str, Any],
        object_id: str,
        assertion_id: str,
        embedded_claim_ids: set[str],
    ) -> bool:
        if payload.get("assertion_id") == assertion_id:
            return True
        if payload.get("linked_assertion_id") == assertion_id:
            return True
        assertion_ids = payload.get("assertion_ids")
        if isinstance(assertion_ids, list) and assertion_id in assertion_ids:
            return True
        links = payload.get("links")
        if isinstance(links, list):
            for link in links:
                if isinstance(link, dict) and link.get("assertion_id") == assertion_id:
                    return True
        claim_id = payload.get("claim_id") or object_id
        return claim_id in embedded_claim_ids

    def _filtered_assertions(self, query: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        assert params and params[0] == "assertion"
        idx = 1
        rows = self._dedupe_latest(self._active_rows("assertion"), self._assertion_key)

        if "subject_concept_id" in query:
            concept_id = params[idx]
            rows = [
                r
                for r in rows
                if r["payload"].get("subject_concept_id") == concept_id
                or r["payload"].get("object_concept_id") == concept_id
            ]
            idx += 1
        if "payload->>'predicate'" in query:
            pred = params[idx]
            rows = [r for r in rows if r["payload"].get("predicate") == pred]
            idx += 1
        if "payload->>'status'" in query:
            status = params[idx]
            rows = [r for r in rows if r["payload"].get("status") == status]
            idx += 1
        if "jsonb_typeof(payload->'confidence')" in query:
            min_conf = float(params[idx])
            rows = [r for r in rows if float(r["payload"].get("confidence", 0.0)) >= min_conf]

        return sorted(rows, key=lambda r: r["created_at"], reverse=True)

    def _filtered_claims(self, query: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        assert params and params[0] == "claim"
        idx = 1
        rows = self._dedupe_latest(self._active_rows("claim"), self._claim_key)

        if "lane = $" in query:
            lane = params[idx]
            rows = [r for r in rows if r["lane"] == lane]
            idx += 1
        if "payload->>'source_id'" in query:
            source_id = params[idx]
            rows = [r for r in rows if r["payload"].get("source_id") == source_id]
            idx += 1
        if "payload->>'status'" in query:
            status = params[idx]
            rows = [r for r in rows if r["payload"].get("status") == status]
            idx += 1

        if "payload->>'linked_assertion_id'" in query:
            assertion_id = str(params[idx])
            embedded_claim_ids = set(params[idx + 1])
            rows = [
                r
                for r in rows
                if self._claim_matches_assertion(
                    r["payload"], r["object_id"], assertion_id, embedded_claim_ids
                )
            ]

        return sorted(rows, key=lambda r: r["created_at"], reverse=True)

    async def fetch(self, query: str, *params):
        if "intel_pub.read_model" not in query:
            return []

        # Assertion detail's linked-claims query: the only unpaginated claim read.
        if "claim_dedupe_id" in query and "LIMIT $" not in query:
            assertion_id = str(params[0])
            embedded_claim_ids = set(params[1])
            rows = self._active_rows("claim")
            rows = [
                r
                for r in rows
                if self._claim_matches_assertion(
                    r["payload"], r["object_id"], assertion_id, embedded_claim_ids
                )
            ]
            return self._dedupe_latest(rows, self._claim_key)

        # List routes: one query returns the total on every row of the page,
        # or one row with no read-model columns when the page is empty.
        if "total_count" in query:
            if params[0] == "assertion":
                rows = self._filtered_assertions(query, params)
            else:
                rows = self._filtered_claims(query, params)
            limit, offset = int(params[-2]), int(params[-1])
            page = [{**r, "total_count": len(rows)} for r in rows[offset : offset + limit]]
            return page or [{"total_count": len(rows), "object_id": None}]

        return []

    async def fetchrow(self, query: str, *params):
        if "intel_pub.read_model" not in query:
            return None

        if "SELECT payload" in query and "object_type = 'assertion'" in query:
            assertion_id = params[0]
            assertions = [
                r
                for r in self._active_rows("assertion")
                if (
                    r["object_id"] == assertion_id
                    or r["payload"].get("assertion_id") == assertion_id
                )
            ]
            if not assertions:
                return None
            top = sorted(assertions, key=lambda r: r["created_at"], reverse=True)[0]
            return {"payload": top["payload"]}

        if "SELECT *" in query and "object_type = 'assertion'" in query:
            assertion_id = params[0]
            assertions = [
                r
                for r in self._active_rows("assertion")
                if (
                    r["object_id"] == assertion_id
                    or r["payload"].get("assertion_id") == assertion_id
                )
            ]
            if not assertions:
                return None
            return sorted(assertions, key=lambda r: r["created_at"], reverse=True)[0]

        return None


def _make_client(fake_db: _FakeDB) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_api_key] = lambda: "test-key"
    app.dependency_overrides[get_database] = lambda: fake_db
    return TestClient(app)


def test_list_assertions_reads_from_active_read_model_only() -> None:
    client = _make_client(_FakeDB())
    resp = client.get("/intel/assertions")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert [a["assertion_id"] for a in body["assertions"]] == ["asrt_1", "asrt_2", "asrt_3"]

    resp = client.get("/intel/assertions?min_confidence=0.8")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["assertions"][0]["assertion_id"] == "asrt_1"


def test_list_assertions_dedupes_and_paginates() -> None:
    client = _make_client(_FakeDB())
    resp = client.get("/intel/assertions?limit=1&offset=1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert len(body["assertions"]) == 1
    assert body["assertions"][0]["assertion_id"] == "asrt_2"


def test_list_assertions_filters_apply_to_latest_versions_only() -> None:
    client = _make_client(_FakeDB())
    resp = client.get("/intel/assertions?min_confidence=0.6")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert [a["assertion_id"] for a in body["assertions"]] == ["asrt_1"]

    # asrt_3 has an older high-confidence version but latest is low-confidence.
    # It must be excluded after latest-only filtering.
    resp = client.get("/intel/assertions?predicate=depends_on&min_confidence=0.5")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 0
    assert body["assertions"] == []


def test_list_assertions_excludes_sealed_but_unactivated_manifest_rows() -> None:
    client = _make_client(_FakeDB())
    resp = client.get("/intel/assertions")
    assert resp.status_code == 200
    body = resp.json()
    assertion_ids = [item["assertion_id"] for item in body["assertions"]]
    assert "asrt_unactivated" not in assertion_ids


def test_get_assertion_detail_joins_published_claims_uses_latest_claim_version() -> None:
    client = _make_client(_FakeDB())
    resp = client.get("/intel/assertions/asrt_1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["assertion"]["assertion_id"] == "asrt_1"
    claim_ids = [item["claim_id"] for item in body["claim_links"]]
    assert claim_ids.count("claim_1") == 1
    assert "claim_2" in claim_ids
    assert "claim_3" not in claim_ids

    claim_1 = next(item for item in body["claim_links"] if item["claim_id"] == "claim_1")
    assert claim_1["claim"]["source_id"] == "doc_1_new"


def test_list_assertions_tolerates_missing_updated_at_column() -> None:
    fake_db = _FakeDB()
    for row in fake_db.rows:
        if row["object_id"] == "obj_assert_1_new":
            row.pop("updated_at")
            break
    client = _make_client(fake_db)

    resp = client.get("/intel/assertions")
    assert resp.status_code == 200
    body = resp.json()
    assert body["assertions"][0]["assertion_id"] == "asrt_1"
    assert body["assertions"][0]["updated_at"] == body["assertions"][0]["created_at"]


def test_list_claims_filters_by_assertion_using_published_payloads() -> None:
    client = _make_client(_FakeDB())
    resp = client.get("/intel/claims?assertion_id=asrt_1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    ids = [c["claim_id"] for c in body["claims"]]
    assert sorted(ids) == ["claim_1", "claim_2"]


def test_list_claims_dedupes_and_paginates() -> None:
    client = _make_client(_FakeDB())
    resp = client.get("/intel/claims?limit=1&offset=0")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert len(body["claims"]) == 1
    assert body["claims"][0]["claim_id"] == "claim_1"


def test_list_assertions_empty_assertion_id_falls_back_to_object_id() -> None:
    fake_db = _FakeDB()
    fake_db.rows.append(
        {
            "object_id": "obj_assert_empty_id",
            "manifest_id": "manifest_narrative_active",
            "object_type": "assertion",
            "publish_state": "published",
            "contract_version": "1.0.0",
            "lane": "narrative",
            "run_id": "run_empty",
            "valid_from": None,
            "valid_to": None,
            "created_at": _ts(14),
            "updated_at": _ts(14),
            "payload": {
                "assertion_id": "",
                "subject_concept_id": "concept_empty_assertion",
                "predicate": "depends_on",
                "object_concept_id": "concept_target",
                "confidence": 0.55,
                "status": "active",
                "support_count": 1,
                "contradiction_count": 0,
                "source_diversity": 1,
            },
        }
    )
    client = _make_client(fake_db)

    resp = client.get("/intel/assertions?concept_id=concept_empty_assertion")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["assertions"][0]["assertion_id"] == "obj_assert_empty_id"


def test_list_claims_empty_claim_id_falls_back_to_object_id() -> None:
    fake_db = _FakeDB()
    fake_db.rows.append(
        {
            "object_id": "obj_claim_empty_id",
            "manifest_id": "manifest_narrative_active",
            "object_type": "claim",
            "publish_state": "published",
            "contract_version": "1.0.0",
            "lane": "narrative",
            "run_id": "run_empty",
            "valid_from": None,
            "valid_to": None,
            "created_at": _ts(15),
            "updated_at": _ts(15),
            "payload": {
                "claim_id": "",
                "claim_key": "key_empty",
                "source_id": "doc_empty",
                "source_type": "news",
                "subject_text": "Empty Id Corp",
                "predicate": "depends_on",
                "object_text": "HBM",
                "confidence": 0.6,
                "status": "active",
            },
        }
    )
    client = _make_client(fake_db)

    resp = client.get("/intel/claims?source_id=doc_empty")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["claims"][0]["claim_id"] == "obj_claim_empty_id"


def test_row_to_claim_response_maps_numeric_fields() -> None:
    """Published claim payloads surface typed numeric facts on the API."""
    from src.api.routes.intel_surface import _row_to_claim_response

    row = {
        "object_id": "claim_x",
        "lane": "narrative",
        "run_id": None,
        "created_at": None,
        "updated_at": None,
        "valid_from": None,
        "valid_to": None,
        "contract_version": "1.0.0",
    }
    payload = {
        "claim_id": "claim_x",
        "subject_text": "TSMC",
        "predicate": "revises_guidance",
        "source_id": "doc_1",
        "metric": "capex",
        "numeric_value": 42_000_000_000.0,
        "unit": "USD",
        "period": "2026",
        "modality": "guided",
    }
    resp = _row_to_claim_response(row, payload)
    assert resp is not None
    assert resp.metric == "capex"
    assert resp.numeric_value == 42_000_000_000.0
    assert resp.unit == "USD"
    assert resp.period == "2026"
    assert resp.modality == "guided"


@pytest.mark.integration
async def test_fetch_latest_page_sql_filters_latest_versions_on_postgres(pg) -> None:
    """The page query's SQL on Postgres: latest version per ID, filter on it, total past the end."""
    from src.api.routes.intel_surface import _ASSERTION_DEDUPE_ID, _fetch_latest_page

    lane, active, stale = "backtest", "m_latest_page_active", "m_latest_page_stale"
    if await pg.fetchval("SELECT 1 FROM intel_pub.manifest_pointers WHERE lane = $1", lane):
        pytest.skip("test database already has a backtest pointer")
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [  # (manifest, object_id, assertion_id, status, minutes after t0)
        (active, "obj_a_old", "A", "disputed", 0),
        (active, "obj_a_new", "A", "active", 2),
        (active, "obj_b", "B", "disputed", 1),
        (active, "obj_c", "", "disputed", 3),  # empty ID: dedupes on object_id
        (stale, "obj_d", "D", "disputed", 4),  # manifest no pointer names
    ]
    await pg.execute(
        "INSERT INTO intel_pub.manifests (manifest_id, lane, run_id, contract_version)"
        " VALUES ($1, $3, 'r', '1'), ($2, $3, 'r', '1')",
        active,
        stale,
        lane,
    )
    try:
        await pg.execute(
            "INSERT INTO intel_pub.manifest_pointers (lane, manifest_id) VALUES ($1, $2)",
            lane,
            active,
        )
        for manifest, object_id, assertion_id, status, minutes in rows:
            await pg.execute(
                "INSERT INTO intel_pub.read_model (record_id, manifest_id, object_id,"
                " object_type, lane, contract_version, payload, created_at)"
                " VALUES ($1, $2, $3, 'assertion', $4, '1', $5::jsonb, $6)",
                f"rec_{object_id}",
                manifest,
                object_id,
                lane,
                json.dumps({"assertion_id": assertion_id, "status": status}),
                t0 + timedelta(minutes=minutes),
            )
        base_where = f"object_type = $1 AND manifest_id IN ('{active}', '{stale}')"

        async def page(latest_where, extra, limit, offset):
            total, got = await _fetch_latest_page(
                pg,
                _ASSERTION_DEDUPE_ID,
                base_where,
                latest_where,
                ["assertion", *extra],
                limit,
                offset,
            )
            return total, [r["object_id"] for r in got]

        assert await page("TRUE", [], 10, 0) == (3, ["obj_c", "obj_a_new", "obj_b"])
        assert await page("TRUE", [], 1, 1) == (3, ["obj_a_new"])
        assert await page("TRUE", [], 10, 5) == (3, [])
        # A's older version is disputed, but only its latest version counts.
        assert await page("payload->>'status' = $2", ["disputed"], 10, 0) == (
            2,
            ["obj_c", "obj_b"],
        )
    finally:
        await pg.execute(
            "DELETE FROM intel_pub.read_model WHERE manifest_id IN ($1, $2)", active, stale
        )
        await pg.execute("DELETE FROM intel_pub.manifest_pointers WHERE manifest_id = $1", active)
        await pg.execute(
            "DELETE FROM intel_pub.manifests WHERE manifest_id IN ($1, $2)", active, stale
        )
