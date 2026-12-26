"""EmbeddingService: length-sorted chunk batching, bounded long-doc passes, MGET/pipeline cache."""

from __future__ import annotations

import numpy as np
import torch

from src.embedding.config import EmbeddingConfig
from src.embedding.service import EmbeddingService, ModelType
from tests.inference_fakes import FakeRedis, TokenModel, WordTokenizer

TWEET = "nvda up on datacenter demand"
ARTICLE = "TSMC raises capex guidance " + " ".join(f"w{i}" for i in range(100))
FILING = " ".join(f"f{i % 3000}" for i in range(8_000))  # ~50KB, many chunks


def _service(redis: FakeRedis | None = None, **config) -> tuple[EmbeddingService, TokenModel]:
    config = {"max_sequence_length": 128, "chunk_overlap": 16, "max_batch_tokens": 512, **config}
    svc = EmbeddingService(
        config=EmbeddingConfig(
            backend="torch",
            device="cpu",
            cache_enabled=redis is not None,
            embedding_dim=8,
            minilm_embedding_dim=8,
            **config,
        ),
        redis_client=redis,
    )
    tokenizer, model = WordTokenizer(), TokenModel(dim=8)
    svc._tokenizers = {ModelType.FINBERT: tokenizer, ModelType.MINILM: tokenizer}
    svc._models = {ModelType.FINBERT: model, ModelType.MINILM: model}
    svc._device = torch.device("cpu")
    svc._runtime = svc._resolve_runtime()
    svc._initialized = {ModelType.FINBERT: True, ModelType.MINILM: True}
    return svc, model


def _unbatched(svc: EmbeddingService, text: str) -> np.ndarray:
    """The pre-batching path: chunk one text and embed all its chunks in one pass."""
    return svc._mean_pool(svc._embed_text_batch(svc._chunk_text(text), ModelType.FINBERT))


async def test_embed_batch_matches_unbatched_path_in_input_order() -> None:
    svc, model = _service()
    texts = [FILING, TWEET, "", ARTICLE, f"{TWEET} again", FILING[:2_000]]

    results = await svc.embed_batch(texts)
    shapes = list(model.shapes)

    assert results[2] == [0.0] * 8
    for text, result in zip(texts, results, strict=True):
        if text:
            np.testing.assert_allclose(result, _unbatched(svc, text), rtol=0, atol=1e-6)
    # Every forward pass stays inside the token budget (a filing's ~70 chunks are
    # never one (70, 128) pass), and length sorting keeps padding near zero.
    chunks = [c for t in texts if t for c in svc._chunk_text(t)]
    real = sum(len(ids) for ids in svc._get_tokenizer(ModelType.FINBERT)(chunks)["input_ids"])
    assert all(rows * width <= 512 for rows, width in shapes)
    assert sum(rows * width for rows, width in shapes) <= 1.1 * real


async def test_single_embed_uses_the_same_bounded_path() -> None:
    svc, model = _service()

    result = await svc.embed(FILING)
    shapes = list(model.shapes)

    np.testing.assert_allclose(result, _unbatched(svc, FILING), rtol=0, atol=1e-6)
    assert len(shapes) > 1 and all(rows * width <= 512 for rows, width in shapes)


async def test_cache_uses_one_mget_and_one_pipeline_and_skips_hits() -> None:
    redis = FakeRedis()
    svc, model = _service(redis)

    first = await svc.embed_batch([TWEET, ARTICLE], ModelType.MINILM)
    model.shapes.clear()
    second = await svc.embed_batch([TWEET, ARTICLE, "new text"], ModelType.MINILM)

    assert redis.calls == {"get": 0, "mget": 2, "setex": 0, "pipeline": 2}
    assert model.shapes == [(1, 4)]  # only the miss ran
    assert second[:2] == first
    assert all(key.startswith("emb:minilm:") for key in redis.store)


async def test_redis_down_falls_back_to_inference() -> None:
    redis = FakeRedis()
    svc, _ = _service(redis)
    healthy = await svc.embed_batch([TWEET, ARTICLE])

    redis.down = True
    dropped = await svc.embed_batch([TWEET, ARTICLE])

    np.testing.assert_allclose(dropped, healthy, rtol=0, atol=1e-6)


async def test_batch_cache_matches_the_single_key_entries_main_wrote() -> None:
    """main wrote one SETEX per text via _cache_embedding (unchanged here): those entries are
    hits for the batch path, and batch writes carry the same key, value and TTL."""
    main_redis = FakeRedis()
    svc, model = _service(main_redis)
    await svc._cache_embedding(TWEET, [0.5] * 8, ModelType.FINBERT)
    assert await svc.embed_batch([TWEET], ModelType.FINBERT) == [[0.5] * 8]
    assert model.shapes == []

    batch_redis, single_redis = FakeRedis(), FakeRedis()
    batch_svc, _ = _service(batch_redis)
    embedding = (await batch_svc.embed_batch([ARTICLE], ModelType.FINBERT))[0]
    single_svc, _ = _service(single_redis)
    await single_svc._cache_embedding(ARTICLE, embedding, ModelType.FINBERT)
    assert (batch_redis.store, batch_redis.ttls) == (single_redis.store, single_redis.ttls)


async def test_cache_round_trips_are_chunked_and_a_corrupt_entry_is_one_miss() -> None:
    redis = FakeRedis()
    svc, model = _service(redis)
    texts = [f"chip news {i}" for i in range(1_100)]

    await svc.embed_batch(texts, ModelType.FINBERT)
    assert redis.calls == {"get": 0, "mget": 3, "setex": 0, "pipeline": 3}  # 500 keys each

    redis.store[svc._make_cache_key(texts[7], ModelType.FINBERT)] = "{not json"
    model.shapes.clear()
    await svc.embed_batch(texts, ModelType.FINBERT)
    assert sum(rows for rows, _ in model.shapes) == 1  # only the corrupt entry re-ran
