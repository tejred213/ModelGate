"""Curator - dataset hygiene.

Dedupe (exact + near), PII scrub, train/eval leakage check, seeded stratified splits.
Standalone: reads raw JSONL; writes dataset.json + records.jsonl.
"""

from .dedupe import dedupe
from .leakage import find_leakage
from .pii import scan
from .pipeline import CurateConfig, curate
from .split import assign_splits

__all__ = ["CurateConfig", "assign_splits", "curate", "dedupe", "find_leakage", "scan"]
