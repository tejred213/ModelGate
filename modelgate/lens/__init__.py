"""Lens - which metric should I trust?

A task-aware metric recommender plus a perturbation analyzer that shows which metrics
actually discriminate between models. Standalone: reads a task spec / evalpack, labels and
prediction files; writes metrics.json and sensitivity.json.
"""

from .analyze import analyze
from .recommend import recommend

__all__ = ["analyze", "recommend"]
