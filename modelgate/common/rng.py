"""Portable deterministic randomness.

``random.Random(int).random()`` (MT19937) is stable across CPython versions and platforms,
but helpers such as ``shuffle``/``sample``/``choice``/``gauss`` have changed implementation
between releases. ``Rng`` builds everything from ``random()`` alone so the same seed yields
the same stream on Python 3.11, 3.12 and 3.13.

``stable_hash`` gives order-independent per-item randomness: the value for item X does not
depend on which other items were processed first.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def stable_hash(*parts: object) -> int:
    key = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def stable_uniform(*parts: object) -> float:
    return stable_hash(*parts) / 2**64


def seed_from(*parts: object) -> int:
    return stable_hash(*parts) & 0x7FFFFFFF


class Rng:
    def __init__(self, seed: int):
        self._r = random.Random(int(seed))
        self._spare: float | None = None

    def random(self) -> float:
        return self._r.random()

    def randint(self, low: int, high: int) -> int:
        """Inclusive on both ends."""
        return low + int(self.random() * (high - low + 1))

    def choice(self, seq: Sequence[T]) -> T:
        return seq[int(self.random() * len(seq))]

    def shuffle(self, items: list[T]) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = int(self.random() * (i + 1))
            items[i], items[j] = items[j], items[i]

    def sample(self, seq: Sequence[T], k: int) -> list[T]:
        pool = list(seq)
        for i in range(min(k, len(pool))):
            j = i + int(self.random() * (len(pool) - i))
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        if self._spare is not None:
            z, self._spare = self._spare, None
            return mu + sigma * z
        u1 = max(self.random(), 1e-12)
        u2 = self.random()
        radius = math.sqrt(-2.0 * math.log(u1))
        self._spare = radius * math.sin(2 * math.pi * u2)
        return mu + sigma * radius * math.cos(2 * math.pi * u2)
