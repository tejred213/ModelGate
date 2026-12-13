"""Cost/quality Pareto frontier, knee point and release selection.

* A run is *dominated* if another run is no more expensive and no worse in quality, and
  strictly better on at least one of the two.
* The *knee* is the frontier point furthest above the straight line joining the frontier's
  cheapest and best points, after normalising both axes to [0, 1] over the frontier (the
  Kneedle definition; it reduces to maximising ``quality_norm - cost_norm``). Cost is
  normalised on a log scale when costs span more than 20x.
* Release selection only ever considers candidates whose verdict is ``pass``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

LOG_SPAN = 20.0


@dataclass
class Point:
    run_id: str
    x: float | None
    y: float | None
    y_ci: list[float] | None
    status: str
    is_baseline: bool = False


def use_log_x(points: Sequence[Point]) -> bool:
    xs = [p.x for p in points if p.x is not None]
    return bool(xs) and min(xs) > 0 and max(xs) / min(xs) > LOG_SPAN


def _q(p: Point, higher_is_better: bool) -> float:
    return p.y if higher_is_better else -p.y  # type: ignore[operator]


def dominated(points: Sequence[Point], higher_is_better: bool = True) -> set[str]:
    valid = [p for p in points if p.x is not None and p.y is not None]
    out = set()
    for p in valid:
        for q in valid:
            if q is p:
                continue
            no_worse = q.x <= p.x and _q(q, higher_is_better) >= _q(p, higher_is_better)
            strictly = q.x < p.x or _q(q, higher_is_better) > _q(p, higher_is_better)
            if no_worse and strictly:
                out.add(p.run_id)
                break
    return out


def frontier(points: Sequence[Point], higher_is_better: bool = True) -> list[Point]:
    dom = dominated(points, higher_is_better)
    keep = [p for p in points if p.x is not None and p.y is not None and p.run_id not in dom]
    return sorted(keep, key=lambda p: (p.x, -_q(p, higher_is_better), p.run_id))


def knee(
    front: Sequence[Point], higher_is_better: bool = True, log_x: bool = False
) -> Point | None:
    eligible = [p for p in front if not p.is_baseline]
    if not eligible:
        return None
    if len(front) < 2:
        return eligible[0]

    def tx(p: Point) -> float:
        return math.log10(p.x) if log_x else p.x  # type: ignore[arg-type]

    xs = [tx(p) for p in front]
    ys = [_q(p, higher_is_better) for p in front]
    x_span = (max(xs) - min(xs)) or 1.0
    y_span = (max(ys) - min(ys)) or 1.0

    def gain(p: Point) -> float:
        return (_q(p, higher_is_better) - min(ys)) / y_span - (tx(p) - min(xs)) / x_span

    return max(eligible, key=lambda p: (round(gain(p), 9), -p.x, p.run_id))  # type: ignore[operator]


def select_release(
    points: Sequence[Point], how: str, higher_is_better: bool = True, log_x: bool = False
) -> Point | None:
    passing = [
        p
        for p in points
        if p.status == "pass" and not p.is_baseline and p.x is not None and p.y is not None
    ]
    if not passing:
        return None
    if how == "best_quality":
        return max(passing, key=lambda p: (_q(p, higher_is_better), -p.x, p.run_id))
    if how == "cheapest":
        return min(passing, key=lambda p: (p.x, -_q(p, higher_is_better), p.run_id))
    return knee(frontier(passing, higher_is_better), higher_is_better, log_x)
