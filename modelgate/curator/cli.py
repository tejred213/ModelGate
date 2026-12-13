"""`modelgate curate` - dataset hygiene."""

from pathlib import Path
from typing import Annotated, Optional

import typer

from ..common.io import read_json, write_json
from ..common.table import format_table
from .pipeline import CurateConfig, curate

app = typer.Typer(
    help="Curator: dedupe, PII scrub, train/eval leakage check and stratified splits.",
    no_args_is_help=True,
    add_completion=False,
)


def _ratios(text: str) -> tuple[float, float, float]:
    parts = [float(p) for p in text.split(",")]
    if len(parts) != 3 or any(p < 0 for p in parts) or sum(parts) <= 0:
        raise typer.BadParameter("expected three non-negative numbers, e.g. 0.8,0.1,0.1")
    return parts[0], parts[1], parts[2]


def _expected_rows(expect: dict, manifest) -> list[list[object]]:
    c = manifest.checks
    found = {
        "exact_duplicates": c.dedupe.exact_duplicates,
        "near_duplicates": c.dedupe.near_duplicates,
        "pii.emails": c.pii.emails,
        "pii.phones": c.pii.phones,
        "pii.names": c.pii.names,
        "leakage": c.leakage.eval_examples_in_train,
    }
    flat = {k: v for k, v in expect.items() if not isinstance(v, dict)}
    flat.update({f"pii.{k}": v for k, v in expect.get("pii", {}).items()})
    return [
        [k, flat[k], found[k], "ok" if flat[k] == found[k] else "MISMATCH"]
        for k in found
        if k in flat
    ]


def curate_cmd(
    raw: Annotated[Path, typer.Argument(help="A .jsonl file or a directory of .jsonl files.")],
    out: Annotated[
        Path, typer.Option("--out", help="Manifest path; records.jsonl goes next to it.")
    ] = Path("dataset.json"),
    text_field: Annotated[str, typer.Option(help="Field holding the text.")] = "text",
    label_field: Annotated[str, typer.Option(help="Field holding the label.")] = "label",
    id_field: Annotated[str, typer.Option(help="Field holding a unique id.")] = "id",
    seed: Annotated[int, typer.Option(help="Split seed.")] = 0,
    ratios: Annotated[
        str, typer.Option(help="train,val,test ratios for unpinned records.")
    ] = "0.8,0.1,0.1",
    near_threshold: Annotated[
        float, typer.Option(help="Shingle-Jaccard near-dup threshold.")
    ] = 0.8,
    ngram: Annotated[int, typer.Option(help="n for leakage n-gram containment.")] = 8,
    containment: Annotated[float, typer.Option(help="Leakage containment threshold.")] = 0.5,
    redact: Annotated[bool, typer.Option(help="Replace PII with placeholders.")] = True,
    stratify: Annotated[bool, typer.Option(help="Stratify splits by label.")] = True,
    strata_field: Annotated[
        Optional[str], typer.Option(help="Report this field's distribution.")
    ] = None,
    eval_set: Annotated[
        Optional[list[Path]],
        typer.Option("--eval-set", help="External eval JSONL to keep out of train/val (repeat)."),
    ] = None,
    expect: Annotated[
        Optional[Path], typer.Option(help="JSON of expected counts; exit 1 on mismatch.")
    ] = None,
) -> None:
    """Clean a raw dataset and write dataset.json + records.jsonl."""
    cfg = CurateConfig(
        text_field=text_field,
        label_field=label_field,
        id_field=id_field,
        seed=seed,
        ratios=_ratios(ratios),
        near_threshold=near_threshold,
        ngram=ngram,
        containment=containment,
        redact=redact,
        stratify=stratify,
        strata_field=strata_field,
        eval_sets=list(eval_set or []),
    )
    result = curate(raw, out, cfg)
    m = result.manifest
    write_json(out, m)

    c = m.checks
    files = ", ".join(
        f"{f.path}: {f.n_records}" + (f" pinned->{f.pinned_split}" if f.pinned_split else "")
        for f in m.source.files
    )
    typer.echo(f"Curator - {result.n_raw} raw records from {raw} ({files})")
    redaction = "redacted" if c.pii.redacted else "NOT redacted"
    by = ", ".join(f"{k} {v}" for k, v in c.leakage.by_method.items()) or "-"
    typer.echo(
        format_table(
            ["check", "found", "removed", "detail"],
            [
                [
                    "exact duplicates",
                    c.dedupe.exact_duplicates,
                    c.dedupe.exact_duplicates,
                    "identical after normalisation",
                ],
                [
                    "near duplicates",
                    c.dedupe.near_duplicates,
                    c.dedupe.near_duplicates,
                    f"char-5-shingle Jaccard >= {c.dedupe.near_threshold}",
                ],
                [
                    "pii",
                    c.pii.emails + c.pii.phones + c.pii.names,
                    0,
                    f"{c.pii.emails} emails, {c.pii.phones} phones, {c.pii.names} names in "
                    f"{c.pii.records_affected} records ({redaction})",
                ],
                [
                    "leakage",
                    c.leakage.eval_examples_in_train,
                    c.leakage.removed,
                    f"held-out examples copied into lower splits ({by})",
                ],
            ],
        )
    )
    typer.echo(f"records: {result.n_raw} -> {len(result.records)}")
    typer.echo(
        "splits: "
        + " | ".join(f"{k} {v}" for k, v in m.splits.items())
        + f"  (seed {seed}, {'stratified by ' + label_field if stratify else 'unstratified'})"
    )
    if m.labels.distribution:
        typer.echo(
            "labels: " + " | ".join(f"{k} {v:.3f}" for k, v in m.labels.distribution.items())
        )
    typer.echo(f"wrote {out} and {out.parent / m.records_path}")

    if expect is not None:
        rows = _expected_rows(read_json(expect), m)
        typer.echo("")
        typer.echo(format_table(["expected", "want", "got", "status"], rows))
        if any(r[3] != "ok" for r in rows):
            raise typer.Exit(1)
        typer.echo("all expected counts match")


app.command("curate")(curate_cmd)
