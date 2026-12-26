"""AssertionRepository batch upserts."""

from unittest.mock import AsyncMock

import pytest

from src.assertions.repository import AssertionRepository
from src.assertions.schemas import AssertionClaimLink


@pytest.mark.asyncio
async def test_upsert_links_batch_writes_rows_in_key_order() -> None:
    """Concurrent batches lock rows in one order, so they cannot deadlock."""
    db = AsyncMock()
    db.fetch.return_value = []
    links = [
        AssertionClaimLink(assertion_id=a, claim_id=c, link_type="support")
        for a, c in [("asr_b", "c1"), ("asr_a", "c2"), ("asr_a", "c1"), ("asr_b", "c1")]
    ]

    await AssertionRepository(db).upsert_links_batch(links)

    assertion_ids, claim_ids = db.fetch.await_args.args[1:3]
    assert list(zip(assertion_ids, claim_ids, strict=True)) == [
        ("asr_a", "c1"),
        ("asr_a", "c2"),
        ("asr_b", "c1"),
    ]
