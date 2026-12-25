"""Deterministic tokenizer/model/Redis fakes for inference batching tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


class WordTokenizer:
    """Whitespace tokenizer with BERT-style special ids and an invertible vocab."""

    pad_token_id, cls_token_id, sep_token_id = 0, 101, 102
    model_max_length = 512

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.words: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self.vocab:
                self.vocab[word] = 1000 + len(self.vocab)
                self.words[self.vocab[word]] = word
            ids.append(self.vocab[word])
        return [self.cls_token_id, *ids, self.sep_token_id] if add_special_tokens else ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self.words[i] for i in ids if i in self.words)

    def __call__(
        self,
        texts: str | list[str],
        *,
        truncation: bool = False,
        max_length: int = 512,
        padding: bool = False,
        return_tensors: str | None = None,
        **_: object,
    ) -> dict:
        seqs = [self.encode(t) for t in ([texts] if isinstance(texts, str) else texts)]
        if truncation:
            seqs = [s if len(s) <= max_length else [*s[: max_length - 1], 102] for s in seqs]
        if return_tensors is None and not padding:
            return {"input_ids": seqs}
        width = max(map(len, seqs))
        ids = [s + [0] * (width - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (width - len(s)) for s in seqs]
        to = torch.tensor if return_tensors == "pt" else np.array
        return {"input_ids": to(ids), "attention_mask": to(mask)}


class TokenModel:
    """Padding-invariant toy encoder/classifier that records every batch shape."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.shapes: list[tuple[int, int]] = []

    def __call__(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: object):
        self.shapes.append(tuple(input_ids.shape))
        scales = torch.arange(1, self.dim + 1, dtype=torch.float32)
        hidden = torch.sin(input_ids.float().unsqueeze(-1) / scales)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return SimpleNamespace(last_hidden_state=hidden, logits=pooled[:, :3] * 5)


class FakeRedis:
    """Async Redis stand-in counting round trips; ``down=True`` fails every call."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.calls: dict[str, int] = {"get": 0, "mget": 0, "setex": 0, "pipeline": 0}
        self.down = False

    def _hit(self, op: str) -> None:
        self.calls[op] += 1
        if self.down:
            raise ConnectionError("Redis connection dropped")

    async def get(self, key: str) -> str | None:
        self._hit("get")
        return self.store.get(key)

    async def mget(self, keys: list[str]) -> list[str | None]:
        self._hit("mget")
        return [self.store.get(k) for k in keys]

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self._hit("setex")
        self.store[key] = value
        self.ttls[key] = ttl

    def pipeline(self, transaction: bool = True) -> _FakePipeline:
        return _FakePipeline(self)


class _FakePipeline:
    def __init__(self, redis: FakeRedis) -> None:
        self._redis = redis
        self._ops: list[tuple[str, int, str]] = []

    def setex(self, key: str, ttl: int, value: str) -> _FakePipeline:
        self._ops.append((key, ttl, value))
        return self

    async def execute(self) -> list[bool]:
        self._redis._hit("pipeline")
        for key, ttl, value in self._ops:
            self._redis.store[key] = value
            self._redis.ttls[key] = ttl
        return [True] * len(self._ops)
