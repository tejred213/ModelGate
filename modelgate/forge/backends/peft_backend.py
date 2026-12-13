"""Real LoRA fine-tuning: a thin wrapper around transformers + peft.

Only imported when ``backend: peft`` is requested; the dependencies are an optional extra
(``pip install -e '.[peft]'``) and are never needed for tests or the demo. Training itself is
delegated entirely to ``transformers.Trainer`` and ``peft.get_peft_model``; this module only
maps a TrainConfig onto them and converts the results into Forge's run artifacts.

Classification tasks are trained as sequence classification (a classifier head + LoRA on the
attention projections). Real runs are reproducible up to GPU nondeterminism; latency and
wall-clock cost are measured, so they vary between machines.
"""

from __future__ import annotations

import math
import time

from .base import BackendUnavailable, TrainInputs, TrainOutput

REQUIRED = ("torch", "transformers", "peft", "datasets")


def _import_stack():
    try:
        import datasets  # noqa: F401
        import peft
        import torch
        import transformers
    except ImportError as exc:  # pragma: no cover - exercised via test with a fake import
        raise BackendUnavailable(
            "backend 'peft' needs the optional training stack "
            f"({', '.join(REQUIRED)}): pip install -e '.[peft]'. Missing: {exc.name}"
        ) from exc
    return torch, transformers, peft


def train(inp: TrainInputs) -> TrainOutput:  # pragma: no cover - needs GPU-class deps
    torch, transformers, peft = _import_stack()
    from datasets import Dataset

    cfg = inp.config
    transformers.set_seed(cfg.seed)
    label2id = {lab: i for i, lab in enumerate(inp.labels)}
    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        cfg.base_model,
        num_labels=len(inp.labels),
        id2label={i: lab for lab, i in label2id.items()},
        label2id=label2id,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            task_type=peft.TaskType.SEQ_CLS,
            r=cfg.lora.rank,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=cfg.lora.target_modules,
        ),
    )

    def encode(rows):
        ds = Dataset.from_list(
            [
                {"text": str(r[inp.text_field]), "label": label2id[str(r[inp.label_field])]}
                for r in rows
            ]
        )
        return ds.map(
            lambda b: tokenizer(b["text"], truncation=True, max_length=cfg.max_seq_len),
            batched=True,
        )

    out_dir = inp.run_dir / "hf"
    args = transformers.TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.lr,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type="cosine",
        seed=cfg.seed,
        logging_steps=max(1, len(inp.train) // cfg.batch_size // 20),
        eval_strategy="epoch" if inp.val else "no",
        save_strategy="no",
        report_to=[],
    )
    trainer = transformers.Trainer(
        model=model,
        args=args,
        train_dataset=encode(inp.train),
        eval_dataset=encode(inp.val) if inp.val else None,
        data_collator=transformers.DataCollatorWithPadding(tokenizer),
    )
    started = time.perf_counter()
    trainer.train()
    wall_hours = (time.perf_counter() - started) / 3600
    model.save_pretrained(str(inp.run_dir / "adapter"))

    points = [
        {
            "step": e["step"],
            "epoch": e.get("epoch"),
            "train_loss": round(e["loss"], 4),
            "lr": e.get("learning_rate"),
        }
        for e in trainer.state.log_history
        if "loss" in e
    ]
    val_points = [
        {"epoch": e.get("epoch"), "val_loss": round(e["eval_loss"], 4)}
        for e in trainer.state.log_history
        if "eval_loss" in e
    ]

    model.eval()
    preds, total_ms = [], 0.0
    with torch.no_grad():
        for row in inp.predict:
            enc = tokenizer(
                str(row[inp.text_field]),
                truncation=True,
                max_length=cfg.max_seq_len,
                return_tensors="pt",
            ).to(model.device)
            t0 = time.perf_counter()
            probs = torch.softmax(model(**enc).logits[0], dim=-1).tolist()
            ms = (time.perf_counter() - t0) * 1000
            total_ms += ms
            scores = {lab: round(probs[i], 4) for lab, i in label2id.items()}
            preds.append(
                {
                    "id": str(row[inp.id_field]),
                    "prediction": max(scores, key=scores.get),
                    "scores": scores,
                    "latency_ms": round(ms, 2),
                    "run_id": inp.run_id,
                }
            )
    price = cfg.gpu_usd_per_hour or 0.0
    steps = math.ceil(len(inp.train) / cfg.batch_size) * cfg.epochs
    return TrainOutput(
        steps=steps,
        steps_per_epoch=math.ceil(len(inp.train) / cfg.batch_size),
        loss_points=points,
        val_points=val_points,
        log_lines=[f"{k}: {v}" for e in trainer.state.log_history for k, v in e.items()],
        predictions=preds,
        train_usd=round(wall_hours * price, 4),
        eval_usd=round(total_ms / 3.6e6 * price, 6),
        adapter_files=sorted(p.name for p in (inp.run_dir / "adapter").iterdir()),
        summary={"wall_clock_hours": round(wall_hours, 4)},
    )
