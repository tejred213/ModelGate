"""`forge train`: dataset + config -> runs/<run_id>/ with a complete run record."""

from __future__ import annotations

from pathlib import Path

from ..artifacts import Cost, Latency, ModelInfo, Run, TrainingInfo
from ..common.evaldata import load_dataset
from ..common.io import now_iso, relref, rnd, sha256_file, write_json, write_jsonl
from ..common.stats import quantile
from .backends import TrainInputs, get_backend
from .config import TrainConfig, load_config


def train_run(
    dataset_path: str | Path,
    config: TrainConfig | str | Path,
    run_id: str,
    out_dir: str | Path,
    backend: str | None = None,
    evalpack: str | Path | None = None,
) -> Run:
    dataset_path, out_dir = Path(dataset_path), Path(out_dir)
    cfg = config if isinstance(config, TrainConfig) else load_config(config)
    if backend:
        cfg = cfg.model_copy(update={"backend": backend})
    manifest, records = load_dataset(dataset_path)
    split_f = manifest.split_field
    text_field = cfg.text_field or manifest.text_field
    label_field = cfg.label_field or manifest.labels.field or "label"
    labels = sorted(manifest.labels.distribution) or sorted(
        {str(r[label_field]) for r in records if r.get(label_field) is not None}
    )
    train = [r for r in records if r.get(split_f) == "train"]
    val = [r for r in records if r.get(split_f) == "val"]
    predict = [r for r in records if r.get(split_f) == cfg.predict_split]
    if not train:
        raise ValueError(f"{dataset_path}: no records in split 'train'")
    if not predict:
        raise ValueError(f"{dataset_path}: no records in predict split {cfg.predict_split!r}")

    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config_hash = cfg.config_hash()
    data_sha = manifest.records_sha256 or sha256_file(dataset_path)
    out = get_backend(cfg.backend)(
        TrainInputs(
            config=cfg,
            config_hash=config_hash,
            dataset_sha256=data_sha,
            labels=labels,
            id_field=manifest.id_field,
            text_field=text_field,
            label_field=label_field,
            train=train,
            val=val,
            predict=predict,
            run_id=run_id,
            run_dir=run_dir,
        )
    )

    write_jsonl(run_dir / "predictions.jsonl", out.predictions)
    write_json(
        run_dir / "loss_curve.json",
        {
            "run_id": run_id,
            "config_hash": config_hash,
            "steps": out.steps,
            "steps_per_epoch": out.steps_per_epoch,
            "train": out.loss_points,
            "val": out.val_points,
        },
    )
    (run_dir / "train.log").write_text("\n".join(out.log_lines) + "\n", encoding="utf-8")

    lat = [p["latency_ms"] for p in out.predictions if p.get("latency_ms") is not None]
    run = Run(
        run_id=run_id,
        created_at=now_iso(),
        model=ModelInfo(
            base=cfg.base_model,
            adapter_path="adapter",
            config=cfg.model_dump(mode="json"),
            backend=cfg.backend,
        ),
        evalpack_ref=relref(evalpack, run_dir) if evalpack else None,
        evaluation_status="pending",
        results=[],
        cost=Cost(train_usd=out.train_usd, eval_usd=out.eval_usd),
        latency=Latency(
            mean_ms=rnd(sum(lat) / len(lat), 2) if lat else None,
            p95_ms=rnd(quantile(lat, 0.95), 2) if lat else None,
        ),
        training=TrainingInfo(
            config_hash=config_hash,
            dataset_ref=relref(dataset_path, run_dir),
            dataset_sha256=data_sha,
            steps=out.steps,
            epochs=cfg.epochs,
            final_loss=out.loss_points[-1]["train_loss"] if out.loss_points else None,
            loss_curve_ref="loss_curve.json",
            log_ref="train.log",
            predictions_ref="predictions.jsonl",
            predict_split=cfg.predict_split,
        ),
    )
    run.backend_info = out.summary  # type: ignore[attr-defined]  # extra field (allowed)
    write_json(run_dir / "run.json", run)
    return run
