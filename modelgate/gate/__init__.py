"""Gate - release policy engine.

Pass/fail per metric with reasons (CI-aware: a straddling CI is inconclusive, never a silent
pass), a cost/quality Pareto frontier with its knee, and a signed, self-contained HTML
release report. Standalone: reads run.json files + policy.yaml; writes release.html/.json.
"""

from .check import gate_check
from .evidence import load_run
from .pareto import Point, dominated, frontier, knee, select_release
from .report import render_html
from .rules import evaluate_run
from .signing import sign, verify

__all__ = [
    "Point",
    "dominated",
    "evaluate_run",
    "frontier",
    "gate_check",
    "knee",
    "load_run",
    "render_html",
    "select_release",
    "sign",
    "verify",
]
