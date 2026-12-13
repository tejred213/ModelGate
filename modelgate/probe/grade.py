"""`probe grade`: one predictions file + an evalpack -> graded.json (metrics with CIs)."""

from __future__ import annotations

from pathlib import Path

from ..artifacts import EvalPack, GradedExample, GradedReport, Latency, MetricValue, TaskResult
from ..common.evaldata import (
    build_task_data,
    golds_for_task,
    load_dataset,
    load_predictions,
    predictions_run_id,
)
from ..common.io import load_model, now_iso, relref, resolve_ref, rnd, sha256_file
from ..common.metrics import ClsData, GenData, MLData, estimate, unavailable_reason
from ..common.stats import DEFAULT_BOOTSTRAP, quantile
from .graders import judge_verdicts


def _correct(data, i: int) -> bool:
    if isinstance(data, ClsData):
        return data.pred[i] == data.y[i]
    if isinstance(data, MLData):
        return data.pred[i] == data.y[i]
    return bool(data.exact[i])


def grade(
    evalpack_path: str | Path,
    predictions_path: str | Path,
    out_path: str | Path,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    run_id: str | None = None,
) -> GradedReport:
    evalpack_path, predictions_path, out_path = map(
        Path, (evalpack_path, predictions_path, out_path)
    )
    pack = load_model(evalpack_path, EvalPack)
    manifest, records = load_dataset(resolve_ref(pack.dataset_ref, evalpack_path.parent))
    id_f, split_f = manifest.id_field, manifest.split_field
    inputs = {str(r[id_f]): r for r in records}

    results, examples = [], []
    agreement, missing, unavailable = {}, {}, {}
    latencies: list[float] = []
    for task in pack.tasks:
        golds = golds_for_task(records, task, id_f, split_f)
        preds = load_predictions(predictions_path, task.id)
        verdicts = judge_verdicts(task, golds, preds, inputs)
        data, n_missing = build_task_data(task, golds, preds, judge=verdicts)
        missing[task.id] = n_missing

        metrics: dict[str, MetricValue] = {}
        for m in task.metrics:
            reason = unavailable_reason(m, data)
            if reason:
                unavailable[f"{task.id}.{m}"] = reason
                continue
            metrics[m] = MetricValue(
                **estimate(m, data, n_boot=n_boot, seed=seed).to_metric_value()
            )

        correct = [_correct(data, i) for i in range(data.n)]
        if verdicts is not None:
            judged = [int(verdicts[g[0]]) for g in golds]
            jdata = GenData(
                ids=[g[0] for g in golds],
                exact=[int(c) for c in correct],
                judge=judged,
                strata=["all"] * len(golds),
            )
            est = estimate("judge_pass_rate", jdata, n_boot=n_boot, seed=seed)
            metrics.setdefault("judge_pass_rate", MetricValue(**est.to_metric_value()))
            agreement[task.id] = rnd(
                sum(int(c) == j for c, j in zip(correct, judged, strict=True)) / len(golds)
            )

        for i, (gid, label, stratum) in enumerate(golds):
            p = preds.get(gid)
            examples.append(
                GradedExample(
                    task_id=task.id,
                    id=gid,
                    label=label,
                    prediction=p.prediction if p else None,
                    scores=p.scores if p else None,
                    correct=correct[i],
                    judge_pass=bool(verdicts[gid]) if verdicts is not None else None,
                    stratum=None if stratum is None else str(stratum),
                )
            )
            if p is not None and p.latency_ms is not None:
                latencies.append(p.latency_ms)
        results.append(
            TaskResult(task_id=task.id, metrics=metrics, n=len(golds), source="probe.grade")
        )

    latency = None
    if latencies:
        latency = Latency(
            mean_ms=rnd(sum(latencies) / len(latencies), 2),
            p95_ms=rnd(quantile(latencies, 0.95), 2),
        )
    return GradedReport(
        created_at=now_iso(),
        run_id=run_id or predictions_run_id(predictions_path),
        evalpack_ref=relref(evalpack_path, out_path.parent),
        predictions_ref=relref(predictions_path, out_path.parent),
        predictions_sha256=sha256_file(predictions_path),
        results=results,
        examples=examples,
        grader_agreement=agreement,
        missing=missing,
        unavailable_metrics=unavailable,
        latency=latency,
        bootstrap={"n_boot": n_boot, "seed": seed},
    )
