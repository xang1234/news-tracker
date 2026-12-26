"""Regression tests verifying ReviewRepository uses GIN containment predicates."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from src.claims.review_repository import ReviewRepository


@pytest.mark.asyncio
async def test_review_repository_uses_gin_containment_for_claim_and_concept_ids() -> None:
    db = AsyncMock()
    db.fetch = AsyncMock(return_value=[])
    repo = ReviewRepository(db)

    await repo.get_tasks_for_claim("claim_1")
    sql_claim = db.fetch.call_args.args[0]
    assert "claim_ids @> ARRAY[$1]::text[]" in sql_claim
    assert "= ANY(claim_ids)" not in sql_claim

    await repo.get_tasks_for_concept("concept_1")
    sql_concept = db.fetch.call_args.args[0]
    assert "concept_ids @> ARRAY[$1]::text[]" in sql_concept
    assert "= ANY(concept_ids)" not in sql_concept

    await repo.list_tasks(claim_id="claim_1", concept_id="concept_1", limit=20)
    sql_list = db.fetch.call_args.args[0]
    assert "concept_ids @> ARRAY[$1]::text[]" in sql_list
    assert "claim_ids @> ARRAY[$2]::text[]" in sql_list
    assert "= ANY(concept_ids)" not in sql_list
    assert "= ANY(claim_ids)" not in sql_list
