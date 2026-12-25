"""SentimentService: length-sorted batching, entity shape split, and MGET/pipeline cache."""

from __future__ import annotations

import numpy as np
import torch

from src.inference.token_batching import pack_token_budget_batches
from src.sentiment.config import SentimentConfig
from src.sentiment.service import SentimentService
from tests.inference_fakes import FakeRedis, TokenModel, WordTokenizer

TWEET = "nvda up on datacenter demand"
ARTICLE = "TSMC raises capex guidance " + " ".join(f"w{i}" for i in range(200))


def _service(redis: FakeRedis | None = None, **config) -> tuple[SentimentService, TokenModel]:
    config = {"max_batch_tokens": 512, "emoji_modifier_enabled": False, **config}
    svc = SentimentService(
        config=SentimentConfig(
            backend="torch", device="cpu", cache_enabled=redis is not None, **config
        ),
        redis_client=redis,
    )
    model = TokenModel()
    svc._tokenizer, svc._model, svc._device = WordTokenizer(), model, torch.device("cpu")
    svc._runtime = svc._resolve_runtime()
    svc._initialized = True
    return svc, model


def test_pack_token_budget_batches_keeps_every_index_within_budget() -> None:
    lengths = [400, 12, 15, 420, 10, 14, 11, 390, 600]
    batches = pack_token_budget_batches(lengths, max_tokens=500, max_batch_size=3)

    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for batch in batches:
        assert len(batch) <= 3
        assert len(batch) == 1 or len(batch) * max(lengths[i] for i in batch) <= 500
    assert [600] in [[lengths[i] for i in b] for b in batches]  # oversize runs alone


async def test_analyze_batch_matches_per_text_scores_in_input_order() -> None:
    svc, model = _service()
    texts = [ARTICLE, TWEET, "", f"{TWEET} again", ARTICLE[:300], "amd flat"]

    results = await svc.analyze_batch(texts)
    (short_rows, short_width), (long_rows, long_width) = model.shapes

    # Tweets never pay for the article's padding: it runs alone in a wider batch.
    assert (short_rows, long_rows) == (4, 1) and short_width < long_width
    assert results[2]["scores"] == {"positive": 0.0, "neutral": 1.0, "negative": 0.0}
    for text, result in zip(texts, results, strict=True):
        if text:
            label, _, scores = svc._scores_to_prediction(svc._predict_scores([text])[0])
            assert result["label"] == label
            assert result["scores"] == {k: round(v, 4) for k, v in scores.items()}


async def test_entity_batch_splits_docs_from_contexts_and_keeps_scores() -> None:
    svc, model = _service(max_batch_tokens=4096)
    doc_a = ARTICLE + " AMD guidance beat"
    doc_b = "Intel delays " + " ".join(f"x{i}" for i in range(150)) + " Micron gains"
    amd = doc_a.index("AMD")
    ents_a = [
        {"text": "TSMC", "type": "COMPANY", "start": 0, "end": 4},
        {"text": "AMD", "normalized": "AMD", "start": amd, "end": amd + 3},
        {"text": "bad", "start": 5, "end": 2},
    ]
    ents_b = [{"text": "Micron", "start": doc_b.index("Micron"), "end": len(doc_b)}]

    batched = await svc.analyze_with_entities_batch([(doc_a, ents_a), (doc_b, ents_b)])
    shapes = list(model.shapes)
    single = await svc.analyze_with_entities(doc_b, ents_b)

    assert shapes[0][1] > 150 and shapes[1][0] == 3 and shapes[1][1] < 60  # docs, then contexts
    assert [e["entity"] for e in batched[0]["entity_sentiments"]] == ["TSMC", "AMD"]
    for result, text in [(batched[0], doc_a), (batched[1], doc_b)]:
        _, _, scores = svc._scores_to_prediction(svc._predict_scores([text])[0])
        assert result["scores"] == {k: round(v, 4) for k, v in scores.items()}
        for ent in result["entity_sentiments"]:
            _, _, ctx = svc._scores_to_prediction(svc._predict_scores([ent["context"]])[0])
            assert ent["scores"] == {k: round(v, 4) for k, v in ctx.items()}
    assert {k: v for k, v in single.items() if k not in ("analyzed_at", "processing_time_ms")} == {
        k: v for k, v in batched[1].items() if k not in ("analyzed_at", "processing_time_ms")
    }


async def test_cache_uses_one_mget_and_one_pipeline_and_skips_hits() -> None:
    redis = FakeRedis()
    svc, model = _service(redis)
    texts = [TWEET, ARTICLE, "amd flat"]

    first = await svc.analyze_batch(texts)
    model.shapes.clear()
    second = await svc.analyze_batch([*texts, "new text"])

    assert redis.calls == {"get": 0, "mget": 2, "setex": 0, "pipeline": 2}
    assert sum(rows for rows, _ in model.shapes) == 1  # only the miss ran
    assert [r["label"] for r in second[:3]] == [r["label"] for r in first]


async def test_redis_down_falls_back_to_inference() -> None:
    redis = FakeRedis()
    svc, _ = _service(redis)
    healthy = await svc.analyze_batch([TWEET, ARTICLE])

    redis.down = True
    dropped = await svc.analyze_batch([TWEET, ARTICLE, "amd flat"])

    assert [r["scores"] for r in dropped[:2]] == [r["scores"] for r in healthy]
    assert np.isclose(sum(dropped[2]["scores"].values()), 1.0, atol=1e-3)
