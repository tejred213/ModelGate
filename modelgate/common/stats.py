"""Small, dependency-free statistics: bootstrap, percentiles, agreement, correlation."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache

from .rng import Rng, seed_from

DEFAULT_BOOTSTRAP = 1000


@lru_cache(maxsize=32)
def bootstrap_weights(n: int, n_boot: int, seed: int) -> tuple[tuple[int, ...], ...]:
    """Resampling multiplicities: weights[b][i] = times example i is drawn in resample b.

    Expressing a resample as integer weights lets every metric run in O(n) per resample
    (no re-sorting), and lets two models be compared on *identical* resamples (paired).
    """
    rng = Rng(seed_from("bootstrap", n, n_boot, seed))
    out = []
    for _ in range(n_boot):
        counts = [0] * n
        for _ in range(n):
            counts[int(rng.random() * n)] += 1
        out.append(tuple(counts))
    return tuple(out)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def ci95(samples: Sequence[float], min_valid: float = 0.9) -> tuple[float, float] | None:
    """Percentile 95% interval, ignoring NaN resamples (e.g. no positives drawn).

    Returns None if fewer than ``min_valid`` of the resamples were defined.
    """
    valid = sorted(s for s in samples if s == s)
    if not samples or len(valid) < min_valid * len(samples):
        return None
    return percentile(valid, 0.025), percentile(valid, 0.975)


def bootstrap_ci(
    stat: Callable[[Sequence[int] | None], float], n: int, n_boot: int, seed: int
) -> tuple[float, tuple[float, float] | None]:
    """Point estimate plus percentile CI for ``stat(weights)``."""
    point = stat(None)
    samples = [stat(w) for w in bootstrap_weights(n, n_boot, seed)]
    return point, ci95(samples)


def cohen_kappa(a: Sequence[object], b: Sequence[object]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted({*a, *b}, key=str)
    p_obs = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    p_exp = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in cats)
    if p_exp >= 1.0:
        return 1.0 if p_obs >= 1.0 else 0.0
    return (p_obs - p_exp) / (1 - p_exp)


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((v - mx) ** 2 for v in x)
    syy = sum((v - my) ** 2 for v in y)
    if sxx == 0 or syy == 0:
        return 0.0
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    return sxy / math.sqrt(sxx * syy)


def wilson_halfwidth(p: float, n: int, z: float = 1.96) -> float:
    """Half-width of the Wilson interval for a proportion (used for expected CI width)."""
    if n == 0:
        return float("inf")
    denom = 1 + z * z / n
    return (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))


def quantile(values: Sequence[float], q: float) -> float:
    return percentile(sorted(values), q)
