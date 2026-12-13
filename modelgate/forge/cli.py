"""`modelgate forge ...` - reproducible fine-tuning runs."""

from pathlib import Path
from typing import Annotated, Optional

import typer

from .config import load_config
from .runner import train_run

app = typer.Typer(
    help="Forge: one-command reproducible fine-tuning. Config in, checkpoint plus a complete "
    "run record out.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command("train")
def train_cmd(
    dataset: Annotated[Path, typer.Argument(help="dataset.json (Curator manifest).")],
    config: Annotated[Path, typer.Option("--config", help="Training config YAML.")],
    run_id: Annotated[str, typer.Option("--run-id", help="Name of the run directory.")],
    out: Annotated[Path, typer.Option("--out", help="Parent directory for runs.")] = Path("runs"),
    backend: Annotated[
        Optional[str], typer.Option(help="Override the config's backend: mock or peft.")
    ] = None,
    evalpack: Annotated[
        Optional[Path], typer.Option(help="Record which evalpack will judge this run.")
    ] = None,
) -> None:
    """Fine-tune (or simulate fine-tuning) and write runs/<run-id>/run.json."""
    cfg = load_config(config)
    run = train_run(dataset, cfg, run_id, out, backend, evalpack)
    t = run.training
    run_dir = out / run_id
    sim = getattr(run, "simulation", {}) or {}
    typer.echo(
        f"Forge train - run '{run_id}' ({run.model.backend} backend, config {t.config_hash})"
    )
    typer.echo(
        f"base {cfg.base_model} | LoRA r={cfg.lora.rank} alpha={cfg.lora.alpha} "
        f"dropout={cfg.lora.dropout} | lr {cfg.lr:g} | {cfg.epochs} epochs | "
        f"batch {cfg.batch_size} | seed {cfg.seed}"
    )
    typer.echo(f"steps {t.steps} | final train loss {t.final_loss}")
    if "profile" in sim:
        p = sim["profile"]
        typer.echo(
            f"simulated profile: separation {p['separation']} (minority {p['minority_separation']}"
            f"), sharpness {p['sharpness']}, instability {p['instability']}"
        )
    typer.echo(
        f"predictions on '{t.predict_split}' | latency mean {run.latency.mean_ms} ms, "
        f"p95 {run.latency.p95_ms} ms"
    )
    typer.echo(f"cost: train ${run.cost.train_usd:.4f}, eval ${run.cost.eval_usd:.4f}")
    typer.echo(
        "metrics: pending evaluation -> modelgate probe grade <evalpack.json> --predictions "
        f"{run_dir / 'predictions.jsonl'} --out {run_dir / 'graded.json'}"
    )
    typer.echo(f"wrote {run_dir}/run.json, predictions.jsonl, loss_curve.json, train.log, adapter/")
