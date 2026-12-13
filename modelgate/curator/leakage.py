"""Train/eval leakage: held-out examples that also appear in less held-out splits.

Hierarchy: test > val > train (plus optional external eval sets above test). Each held-out
split is compared with every split below it; matching lower-split records are removed, so
the held-out example stays and the copy the model would train on goes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ..common.text import containment_matches, content_hash, word_ngrams

ORDER = {"train": 0, "val": 1, "test": 2, "external": 3}


@dataclass
class LeakHit:
    eval_index: int
    eval_split: str
    lower_index: int
    lower_split: str
    method: str
    containment: float


@dataclass
class LeakageResult:
    remove: set[int] = field(default_factory=set)
    hits: list[LeakHit] = field(default_factory=list)
    eval_examples: set[int] = field(default_factory=set)
    by_method: dict[str, int] = field(default_factory=dict)


def find_leakage(
    texts: Sequence[str],
    splits: Sequence[str],
    n: int = 8,
    threshold: float = 0.5,
) -> LeakageResult:
    """``texts``/``splits`` cover every record (external eval records use split 'external')."""
    result = LeakageResult()
    hashes = [content_hash(t) for t in texts]
    grams = [word_ngrams(t, n) for t in texts]
    eval_methods: dict[int, str] = {}
    for held_out in ("external", "test", "val"):
        evals = [i for i, s in enumerate(splits) if s == held_out]
        lowers = [
            i
            for i, s in enumerate(splits)
            if ORDER[s] < ORDER[held_out]
            and s != "external"
            and not (held_out == "external" and s == "test")  # benchmark overlap in test is fine
            and i not in result.remove
        ]
        if not evals or not lowers:
            continue
        by_hash: dict[str, list[int]] = {}
        for j in lowers:
            by_hash.setdefault(hashes[j], []).append(j)
        partial = containment_matches(
            [grams[i] for i in evals], [grams[j] for j in lowers], threshold
        )
        for e, matches in zip(evals, partial, strict=True):
            exact = by_hash.get(hashes[e], [])
            found = [(j, "exact", 1.0) for j in exact]
            found += [(lowers[k], "ngram", c) for k, c in matches if lowers[k] not in exact]
            for j, method, c in found:
                if j in result.remove:
                    continue
                result.remove.add(j)
                result.hits.append(LeakHit(e, held_out, j, splits[j], method, round(c, 4)))
                if method == "exact" or e not in eval_methods:
                    eval_methods[e] = method
            if found:
                result.eval_examples.add(e)
    for method in eval_methods.values():
        result.by_method[method] = result.by_method.get(method, 0) + 1
    result.by_method = dict(sorted(result.by_method.items()))
    return result
