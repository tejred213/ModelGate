"""Load gold labels and predictions for a task into metric-ready data structures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..artifacts import DatasetManifest, Prediction, TaskSpec
from .io import read_json, read_jsonl, resolve_ref
from .metrics import EvalData, build_cls_data, build_gen_data, build_ml_data

Gold = tuple[str, Any, str | None]


def load_predictions(path: str | Path, task_id: str | None = None) -> dict[str, Prediction]:
    """Predictions keyed by example id. Lines tagged with another task_id are skipped."""
    out: dict[str, Prediction] = {}
    for row in read_jsonl(path):
        pred = Prediction.model_validate(row)
        if task_id is not None and pred.task_id not in (None, task_id):
            continue
        out[pred.id] = pred
    return out


def predictions_run_id(path: str | Path) -> str:
    """run_id recorded in the predictions file, else the parent directory or file stem."""
    for row in read_jsonl(path):
        if row.get("run_id"):
            return str(row["run_id"])
        break
    p = Path(path)
    return p.parent.name if p.stem == "predictions" else p.stem


def load_dataset(path: str | Path) -> tuple[DatasetManifest, list[dict[str, Any]]]:
    path = Path(path)
    manifest = DatasetManifest.model_validate(read_json(path))
    records = read_jsonl(resolve_ref(manifest.records_path, path.parent))
    return manifest, records


def golds_for_task(
    records: Sequence[Mapping[str, Any]],
    task: TaskSpec,
    id_field: str = "id",
    split_field: str = "split",
    filter_split: bool = True,
) -> list[Gold]:
    """(id, label, stratum) for every record of the task's split that has a label."""
    out: list[Gold] = []
    for rec in records:
        if filter_split and split_field in rec and rec[split_field] != task.split:
            continue
        if task.label_field not in rec or rec[task.label_field] is None:
            continue
        stratum = rec.get(task.stratum_field) if task.stratum_field else None
        out.append((str(rec[id_field]), rec[task.label_field], stratum))
    return out


def build_task_data(
    task: TaskSpec, golds: Sequence[Gold], preds: Mapping[str, Any], judge: Mapping | None = None
) -> tuple[EvalData, int]:
    if task.type in ("classification", "ordinal"):
        return build_cls_data(
            golds,
            preds,
            classes=task.labels,
            positive_label=task.positive_label,
            ordinal=task.type == "ordinal",
        )
    if task.type == "multilabel":
        return build_ml_data(golds, preds, labels=task.labels)
    return build_gen_data(golds, preds, judge=judge)
