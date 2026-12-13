"""Graders. ``exact`` is the normalised match every metric is built on; ``llm_judge`` asks a
pluggable judge for a structured pass/fail verdict per example."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..artifacts import TaskSpec
from ..common.evaldata import Gold
from ..common.metrics import normalize_answer
from .judges import JudgeRequest, load_judge


def exact_match(prediction: Any, reference: Any) -> bool:
    """Case-, whitespace- and punctuation-insensitive match (order-insensitive for lists)."""
    if prediction is None:
        return False
    return normalize_answer(prediction) == normalize_answer(reference)


def judge_verdicts(
    task: TaskSpec,
    golds: Sequence[Gold],
    preds: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
) -> dict[str, bool] | None:
    """Judge verdict per gold id, or None when the task has no llm_judge grader."""
    grader = next((g for g in task.graders if g.type == "llm_judge"), None)
    if grader is None:
        return None
    judge = load_judge(grader.judge, grader.params)
    labels = list(task.labels or sorted({str(g[1]) for g in golds}))
    out: dict[str, bool] = {}
    for gid, label, _ in golds:
        p = preds.get(gid)
        answer = getattr(p, "prediction", None) if p is not None else None
        if answer is None:
            out[gid] = False
            continue
        candidate = answer if isinstance(answer, str) else " | ".join(answer)
        verdict = judge.judge(
            JudgeRequest(
                item_id=gid,
                rubric=grader.rubric or "",
                input=str(records[gid].get(task.input_field, "")),
                candidate=candidate,
                reference=label if isinstance(label, str) else " | ".join(map(str, label)),
                labels=labels,
            )
        )
        out[gid] = bool(verdict.passed)
    return out
