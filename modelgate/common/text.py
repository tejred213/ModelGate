"""Text normalisation and overlap primitives (dedupe, leakage, contamination, redundancy)."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence

from .io import sha256_text

_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    """NFKC, lowercase, punctuation -> space, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _NON_WORD.sub(" ", text)
    return " ".join(text.split())


def content_hash(text: str) -> str:
    return sha256_text(normalize(text))


def char_shingles(text: str, k: int = 5) -> frozenset[str]:
    norm = normalize(text)
    if len(norm) <= k:
        return frozenset([norm])
    return frozenset(norm[i : i + k] for i in range(len(norm) - k + 1))


def word_ngrams(text: str, n: int = 8) -> frozenset[tuple[str, ...]]:
    tokens = normalize(text).split()
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset([tuple(tokens)])
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def similarity_join(sets: Sequence[frozenset], threshold: float) -> list[tuple[int, int, float]]:
    """All pairs (i < j) with Jaccard >= threshold. Exact, via prefix filtering.

    Tokens are ordered rarest-first globally; two sets can only reach the threshold if their
    short "prefixes" share a token, so only those candidate pairs are verified. This avoids
    the O(n^2) all-pairs comparison without the approximation error of MinHash.
    """
    freq = Counter(tok for s in sets for tok in s)
    rank = {tok: r for r, tok in enumerate(sorted(freq, key=lambda t: (freq[t], t)))}
    index: dict[object, list[int]] = defaultdict(list)
    pairs: list[tuple[int, int, float]] = []
    for j, s in enumerate(sets):
        if not s:
            continue
        ordered = sorted(s, key=rank.__getitem__)
        prefix_len = len(ordered) - math.ceil(threshold * len(ordered)) + 1
        prefix = ordered[: max(prefix_len, 1)]
        candidates: set[int] = set()
        for tok in prefix:
            candidates.update(index[tok])
        for i in sorted(candidates):
            sim = jaccard(sets[i], s)
            if sim >= threshold:
                pairs.append((i, j, sim))
        for tok in prefix:
            index[tok].append(j)
    return pairs


def best_containment(
    queries: Sequence[frozenset], corpus: Sequence[frozenset]
) -> list[tuple[int, float]]:
    """For each query set, the corpus item containing the largest share of it.

    Returns ``(corpus_index, containment)`` per query, where containment is
    |query ∩ item| / |query|; ``(-1, 0.0)`` when nothing overlaps.
    """
    index: dict[object, list[int]] = defaultdict(list)
    for i, grams in enumerate(corpus):
        for g in grams:
            index[g].append(i)
    out: list[tuple[int, float]] = []
    for q in queries:
        if not q:
            out.append((-1, 0.0))
            continue
        hits: Counter[int] = Counter()
        for g in q:
            for i in index.get(g, ()):
                hits[i] += 1
        if not hits:
            out.append((-1, 0.0))
            continue
        best_i = min(hits, key=lambda i: (-hits[i], i))
        out.append((best_i, hits[best_i] / len(q)))
    return out


def containment_matches(
    queries: Sequence[frozenset], corpus: Sequence[frozenset], threshold: float
) -> list[list[tuple[int, float]]]:
    """For each query, *every* corpus item containing >= ``threshold`` of the query's grams.

    Returns, per query, ``(corpus_index, containment)`` pairs sorted by index.
    """
    index: dict[object, list[int]] = defaultdict(list)
    for i, grams in enumerate(corpus):
        for g in grams:
            index[g].append(i)
    out: list[list[tuple[int, float]]] = []
    for q in queries:
        hits: Counter[int] = Counter()
        for g in q:
            for i in index.get(g, ()):
                hits[i] += 1
        size = len(q) or 1
        out.append(sorted((i, c / size) for i, c in hits.items() if c / size >= threshold))
    return out
