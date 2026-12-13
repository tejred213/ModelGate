"""Thin composition layer: one `modelgate` command, one sub-command per standalone module.

Modules never import each other; this file only mounts each module's public CLI.
"""

from pathlib import Path
from typing import Annotated

import typer

from . import __version__
from .curator.cli import curate_cmd
from .forge.cli import app as forge_app
from .gate.cli import app as gate_app
from .lens.cli import app as lens_app
from .probe.cli import app as probe_app

app = typer.Typer(
    help="ModelGate - a model release gate built from five standalone tools that talk only "
    "through versioned JSON artifacts.",
    no_args_is_help=True,
    add_completion=False,
)
app.command("curate")(curate_cmd)
app.add_typer(probe_app, name="probe")
app.add_typer(lens_app, name="lens")
app.add_typer(forge_app, name="forge")
app.add_typer(gate_app, name="gate")

schema_app = typer.Typer(help="Artifact JSON Schemas.", no_args_is_help=True)
app.add_typer(schema_app, name="schema")


@schema_app.command("export")
def schema_export(out: Annotated[Path, typer.Option("--out")] = Path("schemas")) -> None:
    """Write the JSON Schema of every artifact contract to OUT/<name>.schema.json."""
    from .artifacts import SCHEMAS
    from .common.io import write_json

    for name, model in SCHEMAS.items():
        write_json(out / f"{name}.schema.json", model.model_json_schema())
        typer.echo(f"wrote {out / f'{name}.schema.json'}")


@app.command("version")
def version() -> None:
    """Print the ModelGate version."""
    typer.echo(__version__)


def main() -> None:
    app(prog_name="modelgate")


if __name__ == "__main__":
    main()
