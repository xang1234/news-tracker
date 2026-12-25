"""Length-sorted, token-budget micro-batching for transformer inference."""

from __future__ import annotations


def pack_token_budget_batches(
    lengths: list[int],
    *,
    max_tokens: int,
    max_batch_size: int,
) -> list[list[int]]:
    """Group sequence indices into micro-batches of similar length.

    A padded batch costs ``len(batch) * longest`` tokens, so one article in a
    batch of tweets pads every tweet to the article's length. Indices are sorted
    by length and packed greedily so each batch holds at most ``max_batch_size``
    sequences and ``len(batch) * longest <= max_tokens``. A sequence longer than
    ``max_tokens`` gets a batch of its own.
    """
    batches: list[list[int]] = []
    current: list[int] = []
    for idx in sorted(range(len(lengths)), key=lengths.__getitem__):
        if current and (
            len(current) >= max_batch_size or lengths[idx] * (len(current) + 1) > max_tokens
        ):
            batches.append(current)
            current = []
        current.append(idx)
    if current:
        batches.append(current)
    return batches
