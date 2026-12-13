"""`probe build`: YAML task specs + a dataset -> evalpack.json (with calibration and lint)."""

from __future__ import annotations

from pathlib import Path

import yaml

from ..artifacts import EvalPack, TaskSpec
from ..common.evaldata import golds_for_task, load_dataset, load_predictions, predictions_run_id
from ..common.io import now_iso, relref, sha256_file
from ..common.stats import DEFAULT_BOOTSTRAP
from .calibration import calibrate
from .contamination import contamination
from .judges import load_judge
from .lint import lint


def load_tasks(path: str | Path) -> list[TaskSpec]:
    """A directory of YAML files (sorted by name) or one file; a file may hold one task
    mapping, a list of tasks, or ``{tasks: [...]}``."""
    path = Path(path)
    files = sorted([*path.glob("*.yaml"), *path.glob("*.yml")]) if path.is_dir() else [path]
    tasks: list[TaskSpec] = []
    for f in files:
        doc = yaml.safe_load(f.read_text(encoding="utf-8"))
        items = doc.get("tasks", [doc]) if isinstance(doc, dict) else doc
        for item in items or []:
            try:
                tasks.append(TaskSpec.model_validate(item))
            except Exception as exc:
                raise ValueError(f"{f}: invalid task spec: {exc}") from exc
    if not tasks:
        raise ValueError(f"no task specs found in {path}")
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate task ids: {ids}")
    return tasks


def build_evalpack(
    dataset_path: str | Path,
    tasks_path: str | Path,
    out_path: str | Path,
    candidate_paths: list[Path] | None = None,
    calibration_n: int = 60,
    seed: int = 0,
    n_boot: int = DEFAULT_BOOTSTRAP,
    min_n: int = 100,
    ngram: int = 8,
    train_split: str = "train",
) -> EvalPack:
    dataset_path, out_path = Path(dataset_path), Path(out_path)
    manifest, records = load_dataset(dataset_path)
    tasks = load_tasks(tasks_path)
    id_f, split_f = manifest.id_field, manifest.split_field

    golds_by_task, inputs_by_task, eval_rows_by_split = {}, {}, {}
    for task in tasks:
        rows = [r for r in records if r.get(split_f) == task.split]
        if not rows:
            raise ValueError(f"task {task.id!r}: dataset has no records in split {task.split!r}")
        missing = [f for f in (task.input_field, task.label_field) if f not in rows[0]]
        if missing:
            raise ValueError(f"task {task.id!r}: records lack field(s) {missing}")
        golds = golds_for_task(records, task, id_f, split_f)
        if task.labels is None and task.type in ("classification", "ordinal"):
            task.labels = sorted({str(g[1]) for g in golds})
        golds_by_task[task.id] = golds
        inputs_by_task[task.id] = {str(r[id_f]): str(r[task.input_field]) for r in rows}
        eval_rows_by_split.setdefault((task.split, task.input_field), rows)

    # Judge calibration on the first task that uses an llm_judge grader.
    calib = None
    for task in tasks:
        grader = next((g for g in task.graders if g.type == "llm_judge"), None)
        if grader is None:
            continue
        judge = load_judge(grader.judge, grader.params)
        calib = calibrate(
            task,
            golds_by_task[task.id],
            inputs_by_task[task.id],
            judge,
            grader.rubric or "",
            n=calibration_n,
            seed=seed,
        )
        break

    candidate_runs = {predictions_run_id(p): Path(p) for p in candidate_paths or []}
    per_task_candidates = {
        task.id: {rid: load_predictions(p, task.id) for rid, p in candidate_runs.items()}
        for task in tasks
    }
    lint_result = _lint_all(
        tasks, golds_by_task, inputs_by_task, per_task_candidates, calib, min_n, n_boot, seed
    )

    # Contamination per distinct (eval split, input field); report the worst one.
    train_rows = [r for r in records if r.get(split_f) == train_split]
    contam = max(
        (
            contamination(rows, train_rows, field, id_f, n=ngram)
            for (_, field), rows in eval_rows_by_split.items()
        ),
        key=lambda c: c.overlap_ratio,
    )
    if contam.overlap_ratio > 0.01:
        lint_result.flags.append(
            f"contamination: {contam.n_contaminated}/{contam.n_eval} eval examples "
            f"({contam.overlap_ratio:.1%}) overlap training records "
            f"(>= {contam.threshold:.0%} of their {contam.ngram_n}-grams)"
        )
    if calib is not None and calib.flagged:
        lint_result.flags.extend(f"judge: {note}" for note in calib.notes)

    return EvalPack(
        created_at=now_iso(),
        dataset_ref=relref(dataset_path, out_path.parent),
        dataset_sha256=sha256_file(dataset_path),
        tasks=tasks,
        judge_calibration=calib,
        lint=lint_result,
        contamination=contam,
        params={
            "seed": seed,
            "n_boot": n_boot,
            "calibration_n": calibration_n,
            "min_n": min_n,
            "ngram": ngram,
            "train_split": train_split,
            "candidates": sorted(candidate_runs),
        },
    )


def _lint_all(
    tasks, golds_by_task, inputs_by_task, per_task_candidates, calib, min_n, n_boot, seed
):
    """Lint each task with only the candidates that have predictions for it."""
    merged = None
    for task in tasks:
        cands = {rid: p for rid, p in per_task_candidates[task.id].items() if p}
        part = lint(
            [task],
            golds_by_task,
            inputs_by_task,
            cands,
            calib,
            min_n=min_n,
            n_boot=n_boot,
            seed=seed,
        )
        if merged is None:
            merged = part
            continue
        merged.saturation += part.saturation
        merged.min_n_warning += part.min_n_warning
        merged.ci_width += part.ci_width
        merged.flags += part.flags
        merged.redundancy = max(merged.redundancy, part.redundancy)
        for key in ("label_noise_by_task", "redundancy_by_task"):
            getattr(merged, key).update(getattr(part, key))
        if part.label_noise_est is not None and (
            merged.label_noise_est is None
            or part.label_noise_method.startswith("candidate")
            and (
                not merged.label_noise_method.startswith("candidate")
                or part.label_noise_est > merged.label_noise_est
            )
        ):
            merged.label_noise_est = part.label_noise_est
            merged.label_noise_method = part.label_noise_method
    return merged
