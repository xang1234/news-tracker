"""Tests for SubstackAdapter feed fetching."""

from __future__ import annotations

import asyncio

import httpx
import pytest
import respx

from src.ingestion.substack_adapter import SubstackAdapter

RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>{slug}</title>
<item><title>{slug} post</title><link>https://{slug}.substack.com/p/post</link></item>
</channel></rss>"""


@pytest.mark.asyncio
@respx.mock
async def test_first_publication_yields_before_a_slow_later_one_answers() -> None:
    first_entry_out = asyncio.Event()

    async def slow_second(request: httpx.Request) -> httpx.Response:
        await first_entry_out.wait()  # as on main: the first feed's entries go out first
        return httpx.Response(200, text=RSS.format(slug="second"))

    respx.get("https://first.substack.com/feed").mock(
        return_value=httpx.Response(200, text=RSS.format(slug="first"))
    )
    respx.get("https://second.substack.com/feed").mock(side_effect=slow_second)
    adapter = SubstackAdapter(publications=[("first", "First", ""), ("second", "Second", "")])
    raw_items = adapter._fetch_raw()
    try:
        first = await asyncio.wait_for(anext(raw_items), timeout=2)
        first_entry_out.set()
        rest = [item["publication_slug"] async for item in raw_items]
    finally:
        await raw_items.aclose()

    assert first["publication_slug"] == "first"
    assert rest == ["second"]
