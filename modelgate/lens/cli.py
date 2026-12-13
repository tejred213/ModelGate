"""`modelgate lens ...` - metric recommender and perturbation analyzer."""

from pathlib import Path
from typing import Annotated

import typer

from ..artifacts import EvalPack, TaskSpec
from ..common.evaldata import golds_for_task, load_dataset, load_predictions, predictions_run_id
from ..common.io import load_model, read_jsonl, relref, resolve_ref, write_json
from ..common.stats import DEFAULT_BOOTSTRAP
from ..common.table import fmt_ci, format_table
from .analyze import analyze
from .recommend import recommend

app = typer.Typer(
    help="Lens: which metric should I trust? Task-aware recommendations plus perturbation "
    "analysis showing which metrics actually discriminate between models.",
    no_args_is_help=True,
    add_completion=False,
)


def _golds_from_labels(path: Path, task: TaskSpec):
    return golds_for_task(read_jsonl(path), task, filter_split=False)


@app.command("recommend")
def recommend_cmd(
    task: Annotated[Path, typer.Option("--task", help="Task spec YAML.")],
    labels: Annotated[Path, typer.Option("--labels", help="JSONL with id + label field.")],
    sample: Annotated[
        Path | None, typer.Option("--sample", help="Sample predictions JSONL (optional).")
    ] = None,
    out: Annotated[Path, typer.Option("--out")] = Path("metrics.json"),
    bootstrap: Annotated[int, typer.Option(help="Bootstrap resamples for CIs.")] = (
        DEFAULT_BOOTSTRAP
    ),
    seed: int = 0,
) -> None:
    """Recommend metrics for a task from its type and measured data properties."""
    spec = load_model(task, TaskSpec)
    golds = _golds_from_labels(labels, spec)
    preds = load_predictions(sample, spec.id) if sample else None
    report = recommend(spec, golds, preds, n_boot=bootstrap, seed=seed)
    write_json(out, report)

    p = report.profile
    typer.echo(f"Lens recommend - task '{spec.id}' ({spec.type}), n={p.n}")
    if p.class_counts:
        dist = ", ".join(f"{k}={v}" for k, v in p.class_counts.items())
        typer.echo(f"labels: {dist}  (majority share {p.majority_share})")
    rows = []
    for r in report.recommendations:
        val = fmt_ci(r.value.value, r.value.ci95) if r.value else "-"
        rows.append([r.role, r.metric, val, r.rule])
    typer.echo(format_table(["role", "metric", "value [95% CI]", "rule"], rows))
    typer.echo("")
    for r in report.recommendations:
        typer.echo(f"- {r.metric} ({r.role}): {r.rationale}\n    pitfall: {r.pitfall}")
    for c in report.caveats:
        typer.echo(f"note: {c}")
    typer.echo(f"primary metric: {report.primary}")
    typer.echo(f"wrote {out}")


def _task_and_golds(source: Path, labels: Path | None, task_id: str | None):
    """Accept an evalpack.json (labels from its dataset) or a task YAML (labels via --labels)."""
    if source.suffix in {".yaml", ".yml"}:
        spec = load_model(source, TaskSpec)
        if labels is None:
            raise typer.BadParameter("--labels is required when passing a task YAML")
        return spec, _golds_from_labels(labels, spec)
    pack = load_model(source, EvalPack)
    tasks = [t for t in pack.tasks if task_id in (None, t.id)]
    tasks = [t for t in tasks if t.type in ("classification", "ordinal")] or tasks
    if not tasks:
        raise typer.BadParameter(f"no task {task_id!r} in {source}")
    spec = tasks[0]
    if labels is not None:
        return spec, _golds_from_labels(labels, spec)
    manifest, records = load_dataset(resolve_ref(pack.dataset_ref, source.parent))
    golds = golds_for_task(records, spec, manifest.id_field, manifest.split_field)
    return spec, golds


@app.command("analyze")
def analyze_cmd(
    evalpack: Annotated[Path, typer.Argument(help="evalpack.json (or a task YAML + --labels).")],
    predictions: Annotated[
        list[Path],
        typer.Option(
            "--predictions",
            "-p",
            help="Predictions JSONL. Repeat to compare candidates; the first is perturbed.",
        ),
    ],
    out: Annotated[Path, typer.Option("--out")] = Path("sensitivity.json"),
    labels: Annotated[Path | None, typer.Option(help="Override gold labels (JSONL).")] = None,
    task_id: Annotated[str | None, typer.Option("--task-id")] = None,
    bootstrap: Annotated[int, typer.Option(help="Bootstrap resamples.")] = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    threshold: Annotated[
        float, typer.Option(help="Detectable if |delta| >= threshold x CI half-width.")
    ] = 1.0,
    compress: Annotated[float, typer.Option(help="minority_shift: confidence kept.")] = 0.25,
    flip: Annotated[float, typer.Option(help="minority_shift: share of flips.")] = 0.1,
) -> None:
    """Perturb a prediction set and report a metric x perturbation sensitivity matrix."""
    spec, golds = _task_and_golds(evalpack, labels, task_id)
    sets = []
    for path in predictions:
        sets.append(
            (predictions_run_id(path), relref(path, out.parent), load_predictions(path, spec.id))
        )
    report = analyze(
        spec,
        golds,
        sets,
        evalpack_ref=relref(evalpack, out.parent),
        n_boot=bootstrap,
        seed=seed,
        detect_threshold=threshold,
        compress=compress,
        flip=flip,
    )
    write_json(out, report)

    typer.echo(
        f"Lens analyze - task '{report.task_id}', reference run '{report.reference_run}', "
        f"n={report.n}, bootstrap={bootstrap}"
    )
    typer.echo(
        "base: "
        + " | ".join(f"{m} {fmt_ci(v.value, v.ci95)}" for m, v in report.base_metrics.items())
    )
    cell = {(c.perturbation, c.metric): c for c in report.matrix}
    rows = []
    for p in report.perturbations:
        row: list[object] = [p.name]
        for m in report.metrics:
            c = cell[(p.name, m)]
            mark = "*" if c.detectable else " "
            row.append(f"{c.delta:+.3f} ({c.snr:.1f}x){mark}" if c.delta is not None else "n/a")
        rows.append(row)
    typer.echo("")
    typer.echo(format_table(["perturbation", *report.metrics], rows))
    typer.echo(f"* detectable: |delta| >= {threshold:g}x the base metric's 95% CI half-width")
    if len(report.candidates) > 1:
        typer.echo("")
        crow = []
        for cand in report.candidates:
            res = cand.results[0].metrics
            crow.append(
                [cand.run_id]
                + [fmt_ci(res[m].value, res[m].ci95) if m in res else "-" for m in report.metrics]
            )
        typer.echo(format_table(["candidate", *report.metrics], crow))
    typer.echo("")
    typer.echo("Conclusion:")
    for line in report.conclusion:
        typer.echo(f"  - {line}")
    typer.echo(f"wrote {out}")
