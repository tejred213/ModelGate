"""Train/eval contamination: word n-gram containment of eval inputs in training records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..artifacts import Contamination, ContaminationExample
from ..common.text import best_containment, content_hash, word_ngrams


def contamination(
    eval_rows: Sequence[Mapping[str, Any]],
    train_rows: Sequence[Mapping[str, Any]],
    input_field: str = "text",
    id_field: str = "id",
    n: int = 8,
    threshold: float = 0.5,
    max_examples: int = 20,
) -> Contamination:
    """An eval example is contaminated if an exact (normalised) copy exists in train, or a
    single training record contains >= ``threshold`` of its word ``n``-grams."""
    train_hash = {}
    for row in train_rows:
        train_hash.setdefault(content_hash(str(row[input_field])), str(row[id_field]))
    eval_grams = [word_ngrams(str(r[input_field]), n) for r in eval_rows]
    train_grams = [word_ngrams(str(r[input_field]), n) for r in train_rows]
    best = best_containment(eval_grams, train_grams)
    hits = []
    for row, (j, overlap) in zip(eval_rows, best, strict=True):
        exact = train_hash.get(content_hash(str(row[input_field])))
        if exact is not None:
            hits.append((1.0, str(row[id_field]), exact, str(row[input_field])))
        elif overlap >= threshold:
            hits.append(
                (overlap, str(row[id_field]), str(train_rows[j][id_field]), str(row[input_field]))
            )
    hits.sort(key=lambda h: (-h[0], h[1]))
    examples = [
        ContaminationExample(
            eval_id=e,
            train_id=t,
            overlap=round(o, 4),
            snippet=text[:80] + ("..." if len(text) > 80 else ""),
        )
        for o, e, t, text in hits[:max_examples]
    ]
    total = len(eval_rows)
    return Contamination(
        overlap_ratio=round(len(hits) / total, 4) if total else 0.0,
        examples=examples,
        n_eval=total,
        n_contaminated=len(hits),
        ngram_n=n,
        threshold=threshold,
    )
