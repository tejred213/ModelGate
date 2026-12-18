"""`modelgate gate ...` - release policy engine."""

from pathlib import Path
from typing import Annotated, Optional

import typer

from ..common.stats import DEFAULT_BOOTSTRAP
from ..common.table import fmt_ci
from .check import gate_check
from .report import REPORT_FORMAT, render_html
from .signing import load_decision, verify

app = typer.Typer(
    help="Gate: release policy engine. Pass/fail per metric with reasons, a cost/quality "
    "Pareto frontier, and a signed HTML release report. Exit 0 pass, 1 fail, 2 inconclusive.",
    no_args_is_help=True,
    add_completion=False,
)
MARK = {"pass": "PASS", "fail": "FAIL", "inconclusive": "INCONCLUSIVE"}


@app.command("check")
def check_cmd(
    runs: Annotated[list[Path], typer.Argument(help="run.json files to gate.")],
    policy: Annotated[Path, typer.Option("--policy", help="policy.yaml")],
    report: Annotated[Path, typer.Option("--report", help="HTML report path.")] = Path(
        "release.html"
    ),
    json_out: Annotated[
        Optional[Path], typer.Option(help="Decision JSON (default: report path with .json).")
    ] = None,
    evalpack: Annotated[
        Optional[Path], typer.Option(help="Evalpack for caveats (default: from the runs).")
    ] = None,
    sensitivity: Annotated[
        Optional[Path], typer.Option(help="Lens sensitivity.json: metric-blindness caveats.")
    ] = None,
    baseline: Annotated[Optional[Path], typer.Option(help="Override the policy baseline.")] = None,
    bootstrap: Annotated[int, typer.Option(help="Resamples for paired deltas.")] = (
        DEFAULT_BOOTSTRAP
    ),
    seed: int = 0,
    write_back: Annotated[
        bool, typer.Option(help="Write completed results back into each run.json.")
    ] = True,
) -> None:
    """Evaluate every policy rule for every run; exit 0 all pass, 1 any fail, 2 inconclusive."""
    result = gate_check(
        runs, policy, report, json_out, evalpack, sensitivity, baseline, bootstrap, seed, write_back
    )
    d = result.decision
    base = f"'{d.baseline.run_id}' ({d.baseline.run_ref})" if d.baseline else "none"
    typer.echo(f"Gate check - policy {policy}, baseline {base}, {len(d.runs)} candidate(s)")
    for run in d.runs:
        typer.echo(f"\n{run.run_id}  {MARK[run.status]}  (evidence: {run.evidence or 'none'})")
        for v in run.verdicts:
            obs = (
                "-"
                if v.observed is None
                else (fmt_ci(v.observed, v.ci95) if v.task else f"{v.observed:g}")
            )
            typer.echo(
                f"  [{MARK[v.status]:>12}] {v.rule_id} {v.metric}"
                f"{'[' + v.task + ']' if v.task else ''} = {obs} | {v.threshold}"
            )
            typer.echo(f"                 {v.reason}")
    if d.pareto:
        p = d.pareto
        dom = [pt.run_id for pt in p.points if pt.dominated]
        typer.echo(
            f"\nPareto ({p.x_metric} vs {p.y_metric} on {p.task}, x {p.x_scale}): frontier "
            f"{' -> '.join(p.frontier)}; knee {p.knee or '-'}; dominated "
            f"{', '.join(dom) or 'none'}"
        )
    warn = [c for c in d.caveats if c.severity == "warn"]
    typer.echo(f"caveats: {len(warn)} warning(s), {len(d.caveats) - len(warn)} note(s)")
    for c in warn:
        typer.echo(f"  ! [{c.source}] {c.message}")
    typer.echo(f"\nrelease: {d.released or 'none'} (select: {d.selection})")
    meaning = {
        0: "all candidates pass",
        1: "at least one candidate failed",
        2: "inconclusive verdicts, no failures",
    }[d.exit_code]
    typer.echo(f"exit code {d.exit_code}: {meaning}")
    sig = d.signature
    typer.echo(
        f"wrote {result.report_path} and {result.json_path} "
        f"(signature: {sig.alg}{' key ' + sig.key_id if sig.key_id else ''})"
    )
    raise typer.Exit(d.exit_code)


@app.command("verify")
def verify_cmd(
    path: Annotated[Path, typer.Argument(help="release.html or release.json")],
) -> None:
    """Verify a report's signature and that its body matches the signed decision."""
    ok, notes = verify(path)
    for note in notes:
        typer.echo(("ok: " if ok else "") + note)
    typer.echo("VERIFIED" if ok else "VERIFICATION FAILED")
    raise typer.Exit(0 if ok else 1)


@app.command("render")
def render_cmd(
    path: Annotated[Path, typer.Argument(help="release.json, or a release.html to re-render")],
    out: Annotated[
        Optional[Path],
        typer.Option(
            "--out",
            help="HTML to write (default: release.html next to a .json; an .html is replaced).",
        ),
    ] = None,
) -> None:
    """Re-render the HTML report from its signed decision, e.g. after upgrading ModelGate.

    The decision and its signature are copied unchanged, so a genuine decision still verifies
    and an edited one still fails.
    """
    decision, _ = load_decision(path)
    is_html = path.suffix.lower() in {".html", ".htm"}
    target = out or (path if is_html else path.with_suffix(".html"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_html(decision), encoding="utf-8")
    typer.echo(f"wrote {target} (report format {REPORT_FORMAT})")
    typer.echo(f"check it with: modelgate gate verify {target}")
