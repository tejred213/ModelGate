"""Probe - pytest for models.

YAML eval specs, pluggable graders (exact + LLM judge), judge calibration and eval-set lint.
Standalone: reads a dataset.json + task YAMLs (+ optional candidate predictions); writes
evalpack.json and graded.json.
"""

from .build import build_evalpack, load_tasks
from .calibration import calibrate
from .grade import grade
from .judges import Judge, JudgeRequest, JudgeVerdict, StubJudge, load_judge

__all__ = [
    "Judge",
    "JudgeRequest",
    "JudgeVerdict",
    "StubJudge",
    "build_evalpack",
    "calibrate",
    "grade",
    "load_judge",
    "load_tasks",
]
