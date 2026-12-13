"""Eval-set lint: is this eval set capable of telling models apart?

* saturation   - every candidate already scores >= 95%: the eval cannot rank them
* label noise  - examples where all candidates agree with each other but not with the label
                 (consensus estimate); falls back to judge disagreement as an upper bound
* redundancy   - share of eval inputs that are near-duplicates of another eval input
* min-n        - tasks/classes too small for stable estimates
* CI width     - bootstrap 95% CI width of the primary metric (or the expected width)
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from ..artifacts import CIWidthCheck, JudgeCalibration, Lint, MinNWarning, SaturationFlag, TaskSpec
from ..common.evaldata import Gold, build_task_data
from ..common.io import rnd
from ..common.metrics import ClsData, estimate, higher_is_better, unavailable_reason
from ..common.stats import wilson_halfwidth
from ..common.text import char_shingles, similarity_join

SATURATION = 0.95
NOISE_FLAG = 0.05
REDUNDANCY_FLAG = 0.02


def _primary_metric(task: TaskSpec) -> str:
    for m in task.metrics:
        if higher_is_better(m):
            return m
    return "accuracy"


def consensus_noise(golds: Sequence[Gold], datas: Sequence[ClsData]) -> tuple[float | None, int]:
    """Among examples where every candidate predicts the same class, the share where that
    class differs from the gold label. Returns (estimate, number of unanimous examples)."""
    unanimous = disagree = 0
    for i in range(len(golds)):
        preds = {d.pred[i] for d in datas}
        if len(preds) == 1 and -1 not in preds:
            unanimous += 1
            disagree += datas[0].pred[i] != datas[0].y[i]
    return (disagree / unanimous if unanimous else None), unanimous


def lint(
    tasks: Sequence[TaskSpec],
    golds_by_task: Mapping[str, Sequence[Gold]],
    inputs_by_task: Mapping[str, Mapping[str, str]],
    candidates: Mapping[str, Mapping[str, Mapping[str, Any]]],
    calibration: JudgeCalibration | None = None,
    min_n: int = 100,
    min_class_n: int = 30,
    max_ci_width: float = 0.10,
    n_boot: int = 1000,
    seed: int = 0,
    dup_threshold: float = 0.8,
) -> Lint:
    out = Lint()
    noise_by_task: dict[str, float] = {}
    redundancy_by_task: dict[str, float] = {}
    for task in tasks:
        golds = golds_by_task[task.id]
        n = len(golds)
        metric = _primary_metric(task)

        # min-n
        if n < min_n:
            out.min_n_warning.append(MinNWarning(task_id=task.id, scope="task", n=n, min_n=min_n))
        if task.type in ("classification", "ordinal"):
            for label, count in sorted(Counter(str(g[1]) for g in golds).items()):
                if count < min_class_n:
                    out.min_n_warning.append(
                        MinNWarning(
                            task_id=task.id, scope=f"class:{label}", n=count, min_n=min_class_n
                        )
                    )

        # candidate-based checks
        datas = {}
        for run_id, preds in candidates.items():
            data, _ = build_task_data(task, golds, preds)
            datas[run_id] = data
        if datas:
            values, widths = {}, []
            for run_id, data in datas.items():
                if unavailable_reason(metric, data):
                    continue
                est = estimate(metric, data, n_boot=n_boot, seed=seed)
                values[run_id] = rnd(est.value)
                if est.ci95:
                    widths.append(est.ci95[1] - est.ci95[0])
            if values and all(v is not None and v >= SATURATION for v in values.values()):
                out.saturation.append(
                    SaturationFlag(
                        task_id=task.id, metric=metric, threshold=SATURATION, values=values
                    )
                )
            if widths:
                width = max(widths)
                out.ci_width.append(
                    CIWidthCheck(
                        task_id=task.id,
                        metric=metric,
                        width=round(width, 4),
                        max_width=max_ci_width,
                        flagged=width > max_ci_width,
                        method=f"bootstrap, widest of {len(widths)} candidates",
                    )
                )
            cls_datas = [d for d in datas.values() if isinstance(d, ClsData)]
            if len(cls_datas) >= 2:
                est_noise, _ = consensus_noise(golds, cls_datas)
                if est_noise is not None:
                    noise_by_task[task.id] = est_noise
        elif n:
            width = 2 * wilson_halfwidth(0.85, n)
            out.ci_width.append(
                CIWidthCheck(
                    task_id=task.id,
                    metric=metric,
                    width=round(width, 4),
                    max_width=max_ci_width,
                    flagged=width > max_ci_width,
                    method="expected (Wilson interval at p=0.85), no candidates given",
                )
            )

        # redundancy: near-duplicate inputs within the eval split
        inputs = inputs_by_task[task.id]
        sets = [char_shingles(inputs[g[0]]) for g in golds]
        dup_of = {j for _, j, _ in similarity_join(sets, dup_threshold)}
        redundancy_by_task[task.id] = len(dup_of) / n if n else 0.0

    if noise_by_task:
        worst = max(noise_by_task, key=lambda t: (noise_by_task[t], t))
        out.label_noise_est = rnd(noise_by_task[worst])
        out.label_noise_method = f"candidate_consensus ({len(candidates)} candidates)"
    elif calibration is not None and calibration.agreement is not None:
        out.label_noise_est = rnd(1 - calibration.agreement)
        out.label_noise_method = "judge_disagreement (upper bound: includes judge error)"
    out.redundancy = rnd(max(redundancy_by_task.values(), default=0.0)) or 0.0

    # human-readable flags
    for s in out.saturation:
        vals = ", ".join(f"{k}={v:.3f}" for k, v in s.values.items())
        out.flags.append(
            f"saturation: every candidate scores >= {s.threshold:.0%} {s.metric} on "
            f"'{s.task_id}' ({vals}); this task cannot separate them"
        )
    for task_id, est_noise in sorted(noise_by_task.items()):
        if est_noise >= NOISE_FLAG:
            out.flags.append(
                f"label noise: ~{est_noise:.0%} of '{task_id}' labels contradict a unanimous "
                "candidate consensus; scores are capped and comparisons blurred"
            )
    if out.redundancy > REDUNDANCY_FLAG:
        out.flags.append(f"redundancy: {out.redundancy:.1%} of eval inputs are near-duplicates")
    for w in out.min_n_warning:
        out.flags.append(f"min-n: '{w.task_id}' {w.scope} has n={w.n} < {w.min_n}")
    for c in out.ci_width:
        if c.flagged:
            out.flags.append(
                f"ci-width: '{c.task_id}' {c.metric} 95% CI is {c.width:.3f} wide "
                f"(> {c.max_width}); differences below that are noise"
            )
    extra = {
        "label_noise_by_task": {k: rnd(v) for k, v in sorted(noise_by_task.items())},
        "redundancy_by_task": {k: rnd(v) for k, v in sorted(redundancy_by_task.items())},
    }
    for key, value in extra.items():
        setattr(out, key, value)
    return out
