"""`modelgate probe ...` - build evalpacks and grade predictions."""

from pathlib import Path
from typing import Annotated, Optional

import typer

from ..common.io import write_json
from ..common.stats import DEFAULT_BOOTSTRAP
from ..common.table import fmt_ci, format_table
from .build import build_evalpack
from .grade import grade

app = typer.Typer(
    help="Probe: pytest for models. YAML eval specs, pluggable graders, judge calibration "
    "and eval-set lint.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command("build")
def build_cmd(
    dataset: Annotated[Path, typer.Argument(help="dataset.json (Curator manifest).")],
    tasks: Annotated[Path, typer.Option("--tasks", help="Task YAML file or directory.")],
    out: Annotated[Path, typer.Option("--out")] = Path("evalpack.json"),
    candidates: Annotated[
        Optional[list[Path]],
        typer.Option("--candidates", "-c", help="Candidate predictions for lint (repeat)."),
    ] = None,
    calibration_n: Annotated[int, typer.Option(help="Judge calibration sample size.")] = 60,
    bootstrap: Annotated[int, typer.Option(help="Bootstrap resamples.")] = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    min_n: Annotated[int, typer.Option(help="Warn when a task has fewer examples.")] = 100,
    ngram: Annotated[int, typer.Option(help="n for contamination n-grams.")] = 8,
    train_split: Annotated[str, typer.Option(help="Split checked for contamination.")] = "train",
    strict: Annotated[bool, typer.Option(help="Exit 1 if lint raises any flag.")] = False,
) -> None:
    """Build an evalpack from task specs, with judge calibration, lint and contamination."""
    pack = build_evalpack(
        dataset, tasks, out, candidates, calibration_n, seed, bootstrap, min_n, ngram, train_split
    )
    write_json(out, pack)

    typer.echo(f"Probe build - {len(pack.tasks)} task(s) from {tasks}")
    typer.echo(
        format_table(
            ["task", "type", "split", "labels", "graders", "metrics"],
            [
                [
                    t.id,
                    t.type,
                    t.split,
                    ",".join(t.labels or []) or "-",
                    ",".join(g.type for g in t.graders),
                    ",".join(t.metrics),
                ]
                for t in pack.tasks
            ],
        )
    )
    c = pack.judge_calibration
    if c is not None:
        pos, verb = c.bias_checks["position"], c.bias_checks["verbosity"]
        typer.echo(
            f"\njudge calibration ({c.judge}, task '{c.task_id}', n={c.n}): agreement "
            f"{c.agreement:.2f}, Cohen's kappa {c.cohen_kappa:.2f}\n"
            f"  position bias: first-slot rate {pos.value:.2f}, order consistency "
            f"{pos.detail['order_consistency']:.2f} -> {'FLAGGED' if pos.flagged else 'ok'}\n"
            f"  verbosity bias: length/score r = {verb.value:+.2f} -> "
            f"{'FLAGGED' if verb.flagged else 'ok'}"
        )
    lint = pack.lint
    noise = "n/a" if lint.label_noise_est is None else f"{lint.label_noise_est:.3f}"
    typer.echo(
        f"\nlint: label_noise_est={noise} ({lint.label_noise_method}), "
        f"redundancy={lint.redundancy:.3f}, saturated tasks={len(lint.saturation)}"
    )
    ct = pack.contamination
    typer.echo(
        f"contamination: {ct.n_contaminated}/{ct.n_eval} eval examples "
        f"(overlap_ratio={ct.overlap_ratio:.3f})"
    )
    for ex in ct.examples[:3]:
        typer.echo(f"  {ex.eval_id} <- {ex.train_id} ({ex.overlap:.0%}): {ex.snippet}")
    typer.echo("")
    if lint.flags:
        typer.echo(f"{len(lint.flags)} flag(s):")
        for f in lint.flags:
            typer.echo(f"  ! {f}")
    else:
        typer.echo("no lint flags")
    typer.echo(f"wrote {out}")
    if strict and lint.flags:
        raise typer.Exit(1)


@app.command("grade")
def grade_cmd(
    evalpack: Annotated[Path, typer.Argument(help="evalpack.json")],
    predictions: Annotated[Path, typer.Option("--predictions", help="Predictions JSONL.")],
    out: Annotated[Path, typer.Option("--out")] = Path("graded.json"),
    bootstrap: Annotated[int, typer.Option(help="Bootstrap resamples.")] = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    run_id: Annotated[Optional[str], typer.Option(help="Override the run id.")] = None,
) -> None:
    """Grade one predictions file against every task in an evalpack."""
    report = grade(evalpack, predictions, out, bootstrap, seed, run_id)
    write_json(out, report)
    typer.echo(f"Probe grade - run '{report.run_id}'")
    rows = []
    for res in report.results:
        for m, v in res.metrics.items():
            rows.append([res.task_id, m, fmt_ci(v.value, v.ci95), res.n])
    typer.echo(format_table(["task", "metric", "value [95% CI]", "n"], rows))
    for task_id, agree in report.grader_agreement.items():
        typer.echo(f"exact vs judge agreement on '{task_id}': {agree:.3f}")
    for task_id, k in report.missing.items():
        if k:
            typer.echo(f"warning: {k} example(s) of '{task_id}' have no prediction (scored wrong)")
    for key, reason in report.unavailable_metrics.items():
        typer.echo(f"skipped {key}: {reason}")
    typer.echo(f"wrote {out}")
