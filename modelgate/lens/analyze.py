"""Perturbation analysis: which metrics actually move when a model gets worse?

For a reference prediction set we apply each perturbation, recompute every metric on the
*same* bootstrap resamples (paired), and report:

* ``delta``      - perturbed minus base point estimate
* ``delta_ci95`` - paired-bootstrap 95% CI of that delta
* ``snr``        - |delta| / half-width of the base metric's own 95% CI. Below 1.0 the shift
                   stays inside the metric's normal sampling noise, i.e. a release gate on
                   that metric cannot tell the regressed model from the original.

With several prediction sets it also reports, per metric, which candidate pairs it can
separate (paired-bootstrap delta CI excludes zero).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

from ..artifacts import (
    CandidateComparison,
    CandidateResults,
    Finding,
    MetricDiscrimination,
    MetricValue,
    PerturbationInfo,
    SensitivityCell,
    SensitivityReport,
    TaskResult,
    TaskSpec,
)
from ..common.evaldata import Gold, build_task_data
from ..common.io import now_iso, rnd
from ..common.metrics import (
    ClsData,
    compute,
    estimate,
    higher_is_better,
    paired_delta,
    unavailable_reason,
)
from ..common.stats import DEFAULT_BOOTSTRAP, bootstrap_weights, ci95
from .perturb import default_perturbations, smallest_stratum

DEFAULT_METRICS = ["accuracy", "f1_macro", "pr_auc", "ece", "brier"]
ORDINAL_EXTRA = ["mae", "qwk"]
SNR_CAP = 999.0
# Metrics whose blindness is the headline story when accuracy misses a regression.
HEADLINE_SENSITIVE = ["pr_auc", "ece", "brier", "f1_macro", "balanced_accuracy"]


def _snr(delta: float | None, halfwidth: float | None) -> float | None:
    if delta is None:
        return None
    if not halfwidth:
        return 0.0 if delta == 0 else SNR_CAP
    return min(abs(delta) / halfwidth, SNR_CAP)


def _mv(value: float | None, ci: tuple[float, float] | None) -> MetricValue:
    return MetricValue(
        value=rnd(value),
        ci95=[rnd(ci[0]), rnd(ci[1])] if ci else None,  # type: ignore[list-item]
    )


def candidate_results(
    task: TaskSpec, data: ClsData, metrics: Sequence[str], n_boot: int, seed: int
) -> TaskResult:
    out: dict[str, MetricValue] = {}
    for m in metrics:
        if unavailable_reason(m, data) is None:
            est = estimate(m, data, n_boot=n_boot, seed=seed)
            out[m] = MetricValue(**est.to_metric_value())
    return TaskResult(task_id=task.id, metrics=out, n=data.n, source="lens.analyze")


def analyze(
    task: TaskSpec,
    golds: Sequence[Gold],
    prediction_sets: Sequence[tuple[str, str, Mapping[str, Any]]],
    evalpack_ref: str,
    metrics: Sequence[str] | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    detect_threshold: float = 1.0,
    compress: float = 0.25,
    flip: float = 0.1,
) -> SensitivityReport:
    if task.type not in ("classification", "ordinal"):
        raise ValueError(
            f"perturbation analysis supports classification/ordinal tasks, not {task.type!r}"
        )
    if not prediction_sets:
        raise ValueError("need at least one prediction set")
    ref_run, _, ref_preds = prediction_sets[0]
    base, _ = build_task_data(task, golds, ref_preds)
    assert isinstance(base, ClsData)

    wanted = (
        list(metrics)
        if metrics
        else DEFAULT_METRICS + (ORDINAL_EXTRA if task.type == "ordinal" else [])
    )
    skipped = {m: r for m in wanted if (r := unavailable_reason(m, base)) is not None}
    used = [m for m in wanted if m not in skipped]

    weights = bootstrap_weights(base.n, n_boot, seed)
    base_point = {m: compute(m, base) for m in used}
    base_samples = {m: [compute(m, base, w) for w in weights] for m in used}
    base_ci = {m: ci95(base_samples[m]) for m in used}
    base_hw = {m: (ci[1] - ci[0]) / 2 if (ci := base_ci[m]) else None for m in used}

    infos: list[PerturbationInfo] = []
    matrix: list[SensitivityCell] = []
    for pert in default_perturbations(compress, flip):
        pdata, n_aff = pert.apply(base, seed)
        params = dict(pert.params)
        if pert.kind == "subgroup_shift":
            params["stratum"] = smallest_stratum(base)
        infos.append(
            PerturbationInfo(
                name=pert.name,
                kind=pert.kind,
                description=pert.description,
                params=params,
                n_affected=n_aff,
            )
        )
        for m in used:
            value = compute(m, pdata)
            deltas = []
            for w, b in zip(weights, base_samples[m], strict=True):
                s = compute(m, pdata, w)
                deltas.append(s - b if s == s and b == b else float("nan"))
            b0 = base_point[m]
            delta = value - b0 if value == value and b0 == b0 else None
            snr = _snr(delta, base_hw[m])
            dci = ci95(deltas)
            matrix.append(
                SensitivityCell(
                    metric=m,
                    perturbation=pert.name,
                    base=rnd(b0),
                    perturbed=rnd(value),
                    delta=rnd(delta),
                    delta_ci95=[rnd(dci[0]), rnd(dci[1])] if dci else None,  # type: ignore[list-item]
                    snr=rnd(snr, 2),
                    detectable=bool(snr is not None and snr >= detect_threshold),
                )
            )

    summary = _summarise(used, infos, matrix)
    findings = _findings(infos, matrix)

    candidates: list[CandidateResults] = []
    datas: list[tuple[str, ClsData]] = []
    result_metrics = list(dict.fromkeys([*task.metrics, *used]))
    for run_id, ref, preds in prediction_sets:
        data, _ = build_task_data(task, golds, preds)
        assert isinstance(data, ClsData)
        datas.append((run_id, data))
        candidates.append(
            CandidateResults(
                run_id=run_id,
                predictions_ref=ref,
                results=[candidate_results(task, data, result_metrics, n_boot, seed)],
            )
        )

    comparisons: list[CandidateComparison] = []
    for (ra, da), (rb, db) in combinations(datas, 2):
        for m in used:
            if unavailable_reason(m, da) or unavailable_reason(m, db):
                continue
            delta, dci = paired_delta(m, da, db, n_boot=n_boot, seed=seed)
            comparisons.append(
                CandidateComparison(
                    metric=m,
                    a=ra,
                    b=rb,
                    delta=rnd(delta),
                    delta_ci95=[rnd(dci[0]), rnd(dci[1])] if dci else None,  # type: ignore[list-item]
                    separable=bool(dci and (dci[0] > 0 or dci[1] < 0)),
                )
            )

    report = SensitivityReport(
        created_at=now_iso(),
        evalpack_ref=evalpack_ref,
        task_id=task.id,
        reference_run=ref_run,
        n=base.n,
        detect_threshold=detect_threshold,
        bootstrap={"n_boot": n_boot, "seed": seed},
        metrics=used,
        base_metrics={m: _mv(base_point[m], base_ci[m]) for m in used},
        perturbations=infos,
        matrix=matrix,
        metric_summary=summary,
        findings=findings,
        candidates=candidates,
        comparisons=comparisons,
    )
    report.conclusion = conclusions(report, skipped)
    return report


def _summarise(
    metrics: Sequence[str], infos: Sequence[PerturbationInfo], matrix: Sequence[SensitivityCell]
) -> list[MetricDiscrimination]:
    out = []
    for m in metrics:
        cells = [c for c in matrix if c.metric == m]
        snrs = [c.snr for c in cells if c.snr is not None]
        out.append(
            MetricDiscrimination(
                metric=m,
                detected=sum(c.detectable for c in cells),
                total=len(infos),
                mean_snr=round(sum(snrs) / len(snrs), 2) if snrs else 0.0,
                blind_to=[c.perturbation for c in cells if not c.detectable],
            )
        )
    return out


def _findings(
    infos: Sequence[PerturbationInfo], matrix: Sequence[SensitivityCell]
) -> list[Finding]:
    out = []
    for info in infos:
        cells = [c for c in matrix if c.perturbation == info.name]
        blind = [c.metric for c in cells if not c.detectable]
        sensitive = [c.metric for c in cells if c.detectable]
        if blind and sensitive:
            out.append(
                Finding(
                    kind="blind_metric",
                    perturbation=info.name,
                    blind=blind,
                    sensitive=sensitive,
                    message=f"{', '.join(blind)} blind to {info.name}; "
                    f"detected by {', '.join(sensitive)}",
                )
            )
    return out


def _worse(metric: str, delta: float | None) -> bool:
    if delta is None:
        return False
    return delta < 0 if higher_is_better(metric) else delta > 0


def _fmt_cell(c: SensitivityCell) -> str:
    return f"{c.metric} moved {c.delta:+.3f} ({c.snr:.1f}x its CI half-width)"


def conclusions(report: SensitivityReport, skipped: Mapping[str, str]) -> list[str]:
    lines: list[str] = []
    cell = {(c.perturbation, c.metric): c for c in report.matrix}
    order = ["minority_shift"] + [
        p.name for p in report.perturbations if p.name != "minority_shift"
    ]
    for pname in order:
        acc = cell.get((pname, "accuracy"))
        if acc is None or acc.detectable or acc.delta is None:
            continue
        # Only metrics that moved in the *worse* direction count: a perturbation can improve
        # a metric on an already-degenerate model, and that is not "catching a regression".
        loud = [
            c
            for m in HEADLINE_SENSITIVE
            if (c := cell.get((pname, m))) is not None and c.detectable and _worse(m, c.delta)
        ]
        if not loud:
            continue
        lines.append(
            f"Under {pname}, accuracy moved {acc.delta:+.3f} ({acc.snr:.1f}x its CI "
            f"half-width: indistinguishable from noise) while "
            + " and ".join(_fmt_cell(c) for c in loud[:2])
            + f". Accuracy is blind to this regression; gate on {loud[0].metric}"
            + (f" / {loud[1].metric}" if len(loud) > 1 else "")
            + " instead."
        )
        break
    ranked = sorted(report.metric_summary, key=lambda s: (-s.detected, -s.mean_snr, s.metric))
    lines.append(
        "Metric sensitivity (perturbations detected): "
        + ", ".join(f"{s.metric} {s.detected}/{s.total}" for s in ranked)
        + "."
    )
    for pname in ("temperature_0.5", "temperature_2"):
        acc = cell.get((pname, "accuracy"))
        ece = cell.get((pname, "ece"))
        if acc and ece and not acc.detectable and ece.detectable:
            lines.append(
                f"Calibration shift ({pname}) leaves accuracy unchanged ({acc.delta:+.3f}) but "
                f"moves ECE {ece.delta:+.3f}: only calibration metrics see confidence regressions."
            )
            break
    if len(report.candidates) > 1:
        by_metric: dict[str, list[CandidateComparison]] = {}
        for comp in report.comparisons:
            by_metric.setdefault(comp.metric, []).append(comp)
        parts = [
            f"{m} {sum(c.separable for c in comps)}/{len(comps)}" for m, comps in by_metric.items()
        ]
        lines.append("Candidate pairs separated (paired bootstrap): " + ", ".join(parts) + ".")
    for m, reason in skipped.items():
        lines.append(f"Skipped {m}: {reason}.")
    return lines
