"""Exact and near-duplicate removal (first occurrence wins, input order)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..common.text import char_shingles, content_hash, similarity_join


@dataclass
class DedupeResult:
    keep: list[int]
    exact: list[tuple[int, int]] = field(default_factory=list)  # (removed, kept)
    near: list[tuple[int, int, float]] = field(default_factory=list)  # (removed, kept, sim)


def dedupe(texts: Sequence[str], threshold: float = 0.8, shingle_k: int = 5) -> DedupeResult:
    """Exact: identical normalised text (case/whitespace/punctuation-insensitive).
    Near: char-``shingle_k`` shingle Jaccard >= ``threshold`` with an earlier kept record."""
    first_seen: dict[str, int] = {}
    survivors: list[int] = []
    result = DedupeResult(keep=[])
    for i, text in enumerate(texts):
        h = content_hash(text)
        if h in first_seen:
            result.exact.append((i, first_seen[h]))
        else:
            first_seen[h] = i
            survivors.append(i)

    sets = [char_shingles(texts[i], shingle_k) for i in survivors]
    partners: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for a, b, sim in similarity_join(sets, threshold):
        partners[b].append((a, sim))  # a < b in survivor order
    removed: set[int] = set()
    for pos, idx in enumerate(survivors):
        match = next(((a, s) for a, s in partners.get(pos, []) if a not in removed), None)
        if match is None:
            result.keep.append(idx)
        else:
            removed.add(pos)
            result.near.append((idx, survivors[match[0]], match[1]))
    return result
