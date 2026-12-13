"""Seeded, optionally label-stratified train/val/test assignment."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from ..common.rng import stable_hash

SPLITS = ("train", "val", "test")


def assign_splits(
    ids: Sequence[str],
    labels: Sequence[str | None],
    ratios: tuple[float, float, float],
    seed: int,
    stratify: bool = True,
) -> list[str]:
    """Split by a stable hash of (seed, id): independent of input order, reproducible.

    With ``stratify``, each label is split separately so every split keeps the label mix.
    Counts per stratum use cumulative rounding so they always add up exactly.
    """
    total = sum(ratios)
    if total <= 0:
        raise ValueError("split ratios must sum to a positive number")
    r_train, r_val, _ = (r / total for r in ratios)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        groups[str(label) if stratify and label is not None else "_all"].append(i)
    out = [""] * len(ids)
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda i: (stable_hash(seed, "split", ids[i]), i))
        n = len(members)
        cut_train = round(n * r_train)
        cut_val = round(n * (r_train + r_val))
        for rank, i in enumerate(members):
            out[i] = "train" if rank < cut_train else ("val" if rank < cut_val else "test")
    return out
