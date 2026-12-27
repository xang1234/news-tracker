"""Tests for shared, persisted duplicate suppression."""

from __future__ import annotations

import fnmatch
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from src.ingestion.deduplication import SharedDeduplicator


class FakeDatabase:
    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        yield None


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.sets: dict[str, set[str]] = {}
        self.zsets: dict[str, set[str]] = {}
        self.pipelines = 0

    async def exists(self, key: str) -> bool:
        return key in self.values

    async def set(self, key: str, value: str, *, nx: bool = False, ex: int | None = None) -> bool:
        del ex  # TTL is not needed for unit tests.
        if nx and key in self.values:
            return False
        self.values[key] = value
        return True

    async def delete(self, key: str) -> int:
        deleted = 0
        if key in self.values:
            del self.values[key]
            deleted += 1
        if key in self.sets:
            del self.sets[key]
            deleted += 1
        if key in self.zsets:
            del self.zsets[key]
            deleted += 1
        return deleted

    async def unlink(self, *keys: str) -> int:
        return sum([await self.delete(key) for key in keys])

    async def scan_iter(self, *, match: str, count: int):
        del count
        for key in [*self.values, *self.sets, *self.zsets]:
            if fnmatch.fnmatchcase(key, match):
                yield key

    async def sadd(self, key: str, *values: str) -> int:
        members = self.sets.setdefault(key, set())
        before = len(members)
        members.update(values)
        return len(members) - before

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        members = self.zsets.setdefault(key, set())
        before = len(members)
        members.update(mapping)
        return len(members) - before

    async def zrange(self, key: str, start: str, end: str, *, bylex: bool = False) -> list[str]:
        assert bylex and start.startswith("[") and end.startswith("(")
        return sorted(m for m in self.zsets.get(key, ()) if start[1:] <= m < end[1:])

    def pipeline(self, transaction: bool = False) -> FakePipeline:
        del transaction
        self.pipelines += 1
        return FakePipeline(self)

    async def close(self) -> None:
        return None

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def eval(self, script: str, numkeys: int, key: str, token: str) -> int:
        del numkeys
        assert "redis.call('GET', KEYS[1])" in script
        if self.values.get(key) != token:
            return 0
        return await self.delete(key)


class FakePipeline:
    """Queues FakeRedis calls and runs them in order on execute()."""

    def __init__(self, client: FakeRedis) -> None:
        self._client = client
        self._calls: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name: str):
        def queue(*args, **kwargs):
            self._calls.append((name, args, kwargs))
            return self

        return queue

    async def execute(self) -> list:
        calls, self._calls = self._calls, []
        return [await getattr(self._client, n)(*a, **kw) for n, a, kw in calls]


class FakeRepository:
    def __init__(self) -> None:
        self.documents: dict[str, object] = {}
        self.signatures: dict[str, dict[str, object]] = {}
        self.exact_index: dict[str, str] = {}

    async def insert(self, doc, *, conn=None) -> bool:
        del conn
        inserted = doc.id not in self.documents
        self.documents[doc.id] = doc
        return inserted

    async def get_dedup_signature_by_exact_fingerprint(self, exact_fingerprint: str, *, conn=None):
        del conn
        document_id = self.exact_index.get(exact_fingerprint)
        if document_id is None:
            return None
        return self.signatures[document_id]

    async def fetch_dedup_signatures(self, document_ids: list[str], *, conn=None):
        del conn
        return [
            self.signatures[document_id]
            for document_id in document_ids
            if document_id in self.signatures
        ]

    async def list_dedup_signatures(self, *, conn=None):
        del conn
        return list(self.signatures.values())

    async def upsert_dedup_signature(
        self,
        *,
        document_id: str,
        canonical_document_id: str,
        exact_fingerprint: str,
        minhash_signature: list[str],
        conn=None,
    ) -> None:
        del conn
        row = {
            "document_id": document_id,
            "canonical_document_id": canonical_document_id,
            "exact_fingerprint": exact_fingerprint,
            "minhash_signature": minhash_signature,
        }
        self.signatures[document_id] = row
        self.exact_index[exact_fingerprint] = document_id


@pytest.mark.asyncio
async def test_shared_deduplicator_suppresses_exact_duplicates_across_workers(
    duplicate_documents,
) -> None:
    database = FakeDatabase()
    redis_client = FakeRedis()
    repository = FakeRepository()

    worker_a = SharedDeduplicator(database, redis_client=redis_client, threshold=0.5)
    worker_b = SharedDeduplicator(database, redis_client=redis_client, threshold=0.5)

    original = duplicate_documents[0]
    duplicate = original.model_copy(update={"id": "news_1_copy"})

    first_result = await worker_a.store_if_unique(original, repository=repository)
    second_result = await worker_b.store_if_unique(duplicate, repository=repository)

    assert first_result.is_duplicate is False
    assert second_result.is_duplicate is True
    assert second_result.duplicate_type == "exact"
    assert second_result.canonical_document_id == original.id
    assert len(repository.documents) == 1


@pytest.mark.asyncio
async def test_shared_deduplicator_warms_redis_from_persisted_signatures_for_near_duplicates(
    duplicate_documents,
) -> None:
    database = FakeDatabase()
    repository = FakeRepository()

    first_redis = FakeRedis()
    first_worker = SharedDeduplicator(database, redis_client=first_redis, threshold=0.5)
    original = duplicate_documents[0]
    near_duplicate = duplicate_documents[1]

    first_result = await first_worker.store_if_unique(original, repository=repository)
    assert first_result.is_duplicate is False

    restarted_worker = SharedDeduplicator(database, redis_client=FakeRedis(), threshold=0.5)
    second_result = await restarted_worker.store_if_unique(near_duplicate, repository=repository)

    assert second_result.is_duplicate is True
    assert second_result.duplicate_type == "near"
    assert second_result.canonical_document_id == original.id


@pytest.mark.asyncio
async def test_shared_deduplicator_does_not_delete_a_newer_lock_owner() -> None:
    deduplicator = SharedDeduplicator(FakeDatabase(), redis_client=FakeRedis(), threshold=0.5)

    redis_client = deduplicator._redis_client
    lock_key = "dedupe:lsh:band:0:test:lock"
    await redis_client.set(lock_key, "new-owner")

    released = await deduplicator._release_lock(lock_key, "stale-owner")

    assert released == 0
    assert await redis_client.get(lock_key) == "new-owner"


def _vanilla_minhash(text: str, num_perm: int = 128):
    """main's MinHash: fresh permutations, one update() per shingle (duplicates included)."""
    import re

    from datasketch import MinHash

    m = MinHash(num_perm=num_perm)
    words = re.sub(r"[^\w\s]", "", text.lower()).split()
    for i in range(len(words) - 2):
        m.update(" ".join(words[i : i + 3]).encode("utf-8"))
    if len(words) < 6:
        for w in words:
            m.update(w.encode("utf-8"))
    return m


MINHASH_SAMPLES = [
    "",
    "short",
    "NVDA TSMC CoWoS!",
    "a a a a",  # repeated words: deduped shingles must not change the min
    "TSMC and NVIDIA announced major CoWoS-L packaging expansion in Taiwan and Arizona.",
    "Ünïcode — fabs in 台灣 and Dresden; HBM3E/HBM4 ramp.",
    "HBM3E wafer supply constraints impact GPU shipments across hyperscalers. " * 400,
]


def test_minhash_bit_exact_parity_with_vanilla_datasketch() -> None:
    """Cached permutations + deduped update_batch give main's exact hash values."""
    import numpy as np

    from src.ingestion.deduplication import DeduplicationIndex

    index = DeduplicationIndex(num_perm=128)
    shared = SharedDeduplicator(FakeDatabase(), redis_client=FakeRedis(), threshold=0.5)
    for text in MINHASH_SAMPLES:
        expected = _vanilla_minhash(text).hashvalues
        assert np.array_equal(index._create_minhash(text).hashvalues, expected)
        assert shared.create_signature(text) == [int(v) for v in expected]


def test_deduplication_index_insert_computes_minhash_once(duplicate_documents, monkeypatch) -> None:
    """insert() reuses its MinHash for the LSH query instead of building it twice."""
    import src.ingestion.deduplication as dedup_module
    from src.ingestion.deduplication import DeduplicationIndex

    calls = 0
    real = dedup_module._minhash

    def counted(text: str, num_perm: int):
        nonlocal calls
        calls += 1
        return real(text, num_perm)

    monkeypatch.setattr(dedup_module, "_minhash", counted)
    index = DeduplicationIndex(threshold=0.5)
    assert index.insert(duplicate_documents[0]) is True
    assert calls == 1
    assert index.insert(duplicate_documents[1]) is False  # near duplicate still caught
    assert calls == 2


@pytest.mark.asyncio
async def test_shared_deduplicator_takes_uncontended_locks_in_one_pipeline(
    duplicate_documents,
) -> None:
    redis_client = FakeRedis()
    dedup = SharedDeduplicator(FakeDatabase(), redis_client=redis_client, threshold=0.5)
    signature = dedup.create_signature(duplicate_documents[0].content)
    bucket_keys = dedup._bucket_keys(signature)

    tokens = await dedup._acquire_locks(bucket_keys)

    assert redis_client.pipelines == 1
    assert sorted(tokens) == sorted({f"{key}:lock" for key in bucket_keys})
    assert all(redis_client.values[key] == token for key, token in tokens.items())

    await dedup._release_locks(tokens)
    assert not any(key in redis_client.values for key in tokens)


@pytest.mark.asyncio
async def test_shared_deduplicator_contested_lock_falls_back_safely(duplicate_documents) -> None:
    """A held bucket lock: the fast path gives back what it won, then waits its turn."""
    import asyncio

    repository = FakeRepository()
    redis_client = FakeRedis()
    await redis_client.set("dedupe:lsh:v2:warm", "1")

    dedup = SharedDeduplicator(FakeDatabase(), redis_client=redis_client, threshold=0.5)
    doc = duplicate_documents[0]
    signature = dedup.create_signature(doc.content)
    lock_keys = sorted({f"{key}:lock" for key in dedup._bucket_keys(signature)})
    contested_key = lock_keys[-1]
    await redis_client.set(contested_key, "other-worker")
    won_while_contested: list[str] = []

    async def release_soon() -> None:
        await asyncio.sleep(0.08)
        # The fast path must not keep partial locks while the other owner holds one.
        won_while_contested.extend(k for k in redis_client.values if k.endswith(":lock"))
        await redis_client.delete(contested_key)

    releaser = asyncio.create_task(release_soon())
    result = await dedup.store_if_unique(doc, repository=repository)
    await releaser

    assert result.stored is True
    assert result.is_duplicate is False
    assert doc.id in repository.documents
    # While waiting, it held only a sorted prefix of its locks (deadlock-free order).
    held = sorted(k for k in won_while_contested if k != contested_key)
    assert held == lock_keys[: len(held)]
    assert not any(k.endswith(":lock") for k in redis_client.values)  # all released


@pytest.mark.asyncio
async def test_shared_deduplicator_releases_locks_when_the_pipeline_reply_is_lost(
    duplicate_documents,
) -> None:
    """The SETs ran but execute() raised: no lock may stay held until its TTL."""
    import redis.asyncio as aioredis

    redis_client = FakeRedis()
    dedup = SharedDeduplicator(FakeDatabase(), redis_client=redis_client, threshold=0.5)
    signature = dedup.create_signature(duplicate_documents[0].content)
    real_pipeline = redis_client.pipeline
    first = True

    def pipeline(transaction: bool = False) -> FakePipeline:
        nonlocal first
        pipe = real_pipeline(transaction)
        if first:  # only the acquiring pipeline loses its reply
            first = False
            run = pipe.execute

            async def execute() -> list:
                await run()
                raise aioredis.ConnectionError("reply lost")

            pipe.execute = execute
        return pipe

    redis_client.pipeline = pipeline

    with pytest.raises(aioredis.ConnectionError):
        await dedup._acquire_locks(dedup._bucket_keys(signature))

    assert not any(key.endswith(":lock") for key in redis_client.values)


async def test_silent_redis_fails_fast_instead_of_hanging() -> None:
    """A Redis that accepts but never answers (partition, failover) must time out."""
    import asyncio

    import redis.asyncio as aioredis

    async def swallow(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.read()  # read requests, never reply

    server = await asyncio.start_server(swallow, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    dedup = SharedDeduplicator(FakeDatabase(), redis_url=f"redis://127.0.0.1:{port}/0")
    dedup._socket_timeout = 0.5
    await dedup.connect()
    try:
        with pytest.raises(aioredis.TimeoutError):
            await asyncio.wait_for(dedup._redis_client.exists("k"), 5)
    finally:
        await dedup.close()
        server.close()


async def test_redelivery_finishes_a_doc_that_committed_but_was_never_indexed(
    duplicate_documents,
) -> None:
    """Redis timed out after the DB commit: the redelivered doc is stored, not a duplicate."""
    import redis.asyncio as aioredis

    redis_client = FakeRedis()
    repository = FakeRepository()
    dedup = SharedDeduplicator(FakeDatabase(), redis_client=redis_client, threshold=0.5)
    doc = duplicate_documents[0]
    index = dedup._index_signature

    async def index_times_out(document_id: str, signature: list[int]) -> None:
        raise aioredis.TimeoutError("Timeout reading from socket")

    dedup._index_signature = index_times_out
    with pytest.raises(aioredis.TimeoutError):
        await dedup.store_if_unique(doc, repository=repository)
    assert doc.id in repository.documents  # committed, but in no LSH bucket
    dedup._index_signature = index

    result = await dedup.store_if_unique(doc, repository=repository)

    assert result.is_duplicate is False
    assert result.stored is True
    assert await dedup._candidate_document_ids(dedup.create_signature(doc.content)) == {doc.id}
    # A different document with the same content is still an exact duplicate.
    copy = await dedup.store_if_unique(
        doc.model_copy(update={"id": "news_1_copy"}), repository=repository
    )
    assert copy.is_duplicate is True


@pytest.mark.asyncio
async def test_shared_deduplicator_rewarm_drops_legacy_bucket_sets(duplicate_documents) -> None:
    """Pre-v2 one-set-per-bucket keys never expire: the re-warm deletes them, not live locks."""
    redis_client = FakeRedis()
    await redis_client.sadd("dedupe:lsh:band:3:abc", "news_old")
    await redis_client.set("dedupe:lsh:band:3:abc:lock", "old-worker")
    repository = FakeRepository()
    dedup = SharedDeduplicator(FakeDatabase(), redis_client=redis_client, threshold=0.5)

    first = await dedup.store_if_unique(duplicate_documents[0], repository=repository)
    near = await dedup.store_if_unique(duplicate_documents[1], repository=repository)

    assert "dedupe:lsh:band:3:abc" not in redis_client.sets
    assert redis_client.values["dedupe:lsh:band:3:abc:lock"] == "old-worker"
    assert first.stored is True
    assert near.duplicate_type == "near"
    assert near.canonical_document_id == duplicate_documents[0].id
