"""Controlled, deterministic corruptions of a classification prediction set.

Each perturbation simulates a realistic way a model can regress, so we can see which
metrics notice. Affected examples are chosen by a stable hash of (seed, name, example id),
so the choice does not depend on file order and is identical on every run.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..common.metrics import ClsData
from ..common.rng import stable_hash


@dataclass
class Perturbation:
    name: str
    kind: str
    description: str
    apply: Callable[[ClsData, int], tuple[ClsData, int]]
    params: dict[str, Any] = field(default_factory=dict)


def _pick(d: ClsData, eligible: list[int], rate: float, seed: int, name: str) -> list[int]:
    k = round(rate * len(eligible))
    ranked = sorted(eligible, key=lambda i: (stable_hash(seed, name, d.ids[i]), i))
    return sorted(ranked[:k])


def _swap_probs(probs: list[float], a: int, b: int) -> None:
    probs[a], probs[b] = probs[b], probs[a]


def most_confusable_pair(d: ClsData) -> tuple[int, int] | None:
    k = len(d.classes)
    if k < 2:
        return None
    conf = Counter((t, p) for t, p in zip(d.y, d.pred, strict=True) if p >= 0 and p != t)
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    return max(pairs, key=lambda ab: (conf[ab] + conf[ab[::-1]], -ab[0], -ab[1]))


def swap_confusable(rate: float) -> Perturbation:
    name = f"swap_confusable_{round(rate * 100)}"

    def apply(d: ClsData, seed: int) -> tuple[ClsData, int]:
        out = d.clone()
        pair = most_confusable_pair(d)
        if pair is None:
            return out, 0
        a, b = pair
        chosen = _pick(d, [i for i in range(d.n) if d.pred[i] in pair], rate, seed, name)
        for i in chosen:
            out.pred[i] = b if d.pred[i] == a else a
            _swap_probs(out.probs[i], a, b)
        return out, len(chosen)

    return Perturbation(
        name,
        "label_swap",
        f"Swap {rate:.0%} of predictions between the two most-confused classes "
        "(from the confusion matrix), scores swapped too.",
        apply,
        {"rate": rate},
    )


def abstain(rate: float) -> Perturbation:
    name = f"abstain_{round(rate * 100)}"

    def apply(d: ClsData, seed: int) -> tuple[ClsData, int]:
        out = d.clone()
        k = len(d.classes)
        chosen = _pick(d, list(range(d.n)), rate, seed, name)
        for i in chosen:
            out.pred[i] = -1
            out.probs[i] = [1.0 / k] * k
        return out, len(chosen)

    return Perturbation(
        name,
        "abstention",
        f"Model abstains on {rate:.0%} of inputs (counted wrong, uniform scores).",
        apply,
        {"rate": rate},
    )


def temperature(t: float) -> Perturbation:
    name = f"temperature_{t:g}"

    def apply(d: ClsData, seed: int) -> tuple[ClsData, int]:
        out = d.clone()
        for i, probs in enumerate(d.probs):
            logits = [math.log(max(p, 1e-12)) / t for p in probs]
            top = max(logits)
            exps = [math.exp(v - top) for v in logits]
            total = sum(exps)
            out.probs[i] = [v / total for v in exps]
        return out, d.n

    direction = "overconfident" if t < 1 else "underconfident"
    return Perturbation(
        name,
        "calibration_shift",
        f"Temperature-scale scores by T={t:g} ({direction}); argmax predictions unchanged.",
        apply,
        {"temperature": t},
    )


def label_noise(rate: float) -> Perturbation:
    name = f"noise_{round(rate * 100)}"

    def apply(d: ClsData, seed: int) -> tuple[ClsData, int]:
        out = d.clone()
        k = len(d.classes)
        if k < 2:
            return out, 0
        chosen = _pick(d, [i for i in range(d.n) if d.pred[i] >= 0], rate, seed, name)
        for i in chosen:
            old = d.pred[i]
            new = (old + 1 + stable_hash(seed, name, "class", d.ids[i]) % (k - 1)) % k
            out.pred[i] = new
            _swap_probs(out.probs[i], old, new)
        return out, len(chosen)

    return Perturbation(
        name,
        "random_noise",
        f"Replace {rate:.0%} of predictions with a random wrong class.",
        apply,
        {"rate": rate},
    )


def smallest_stratum(d: ClsData) -> str:
    counts = Counter(d.strata)
    return min(counts, key=lambda s: (counts[s], s))


def minority_shift(compress: float, flip: float) -> Perturbation:
    name = "minority_shift"

    def apply(d: ClsData, seed: int) -> tuple[ClsData, int]:
        out = d.clone()
        k = len(d.classes)
        target = smallest_stratum(d)
        members = [i for i in range(d.n) if d.strata[i] == target]
        for i in members:
            # Mix with uniform: confidence collapses toward chance, argmax is preserved.
            out.probs[i] = [compress * p + (1 - compress) / k for p in d.probs[i]]
        # Flip only currently-correct predictions: flipping a wrong binary prediction fixes it.
        for i in _pick(d, [i for i in members if d.pred[i] == d.y[i]], flip, seed, name):
            old = d.pred[i]
            runner_up = max((j for j in range(k) if j != old), key=lambda j: (out.probs[i][j], -j))
            out.pred[i] = runner_up
            _swap_probs(out.probs[i], old, runner_up)
        return out, len(members)

    return Perturbation(
        name,
        "subgroup_shift",
        f"Degrade only the smallest stratum: scores pulled {1 - compress:.0%} toward chance "
        f"and {flip:.0%} of its correct predictions flipped to the runner-up class.",
        apply,
        {"compress": compress, "flip": flip},
    )


def default_perturbations(compress: float = 0.25, flip: float = 0.1) -> list[Perturbation]:
    return [
        swap_confusable(0.10),
        abstain(0.01),
        abstain(0.05),
        abstain(0.10),
        temperature(0.5),
        temperature(2.0),
        label_noise(0.05),
        label_noise(0.10),
        minority_shift(compress, flip),
    ]
