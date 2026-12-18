"""Real LoRA fine-tuning: a thin wrapper around transformers + peft.

Only imported when ``backend: peft`` is requested; the dependencies are an optional extra
(``pip install -e '.[peft]'``) and are never needed for tests or the demo. Training itself is
delegated entirely to ``transformers.Trainer`` and ``peft.get_peft_model``; this module only
maps a TrainConfig onto them and converts the results into Forge's run artifacts.

Classification tasks are trained as sequence classification: the base model (any decoder
such as Llama, or an encoder) gets a fresh classification head, and LoRA adapters go on the
modules named in ``lora.target_modules``. peft trains the head too (``modules_to_save``).
Runs on CUDA, Apple-silicon MPS or CPU - whatever ``transformers.Trainer`` picks. Real runs
are reproducible up to accelerator nondeterminism; latency and wall-clock cost are measured,
so they vary between machines.
"""

from __future__ import annotations

import math
import shutil
import time

from .base import BackendUnavailable, TrainInputs, TrainOutput

REQUIRED = ("torch", "transformers", "peft", "accelerate")
MODEL_INPUTS = ("input_ids", "attention_mask")  # what decoder classifiers accept


def _import_stack():
    try:
        import accelerate  # noqa: F401  - transformers.Trainer needs it at runtime
        import peft
        import torch
        import transformers
    except ImportError as exc:
        raise BackendUnavailable(
            "backend 'peft' needs the optional training stack "
            f"({', '.join(REQUIRED)}): pip install -e '.[peft]'. Missing: {exc.name}"
        ) from exc
    return torch, transformers, peft


def train(inp: TrainInputs) -> TrainOutput:  # pragma: no cover - needs the training stack
    torch, transformers, peft = _import_stack()
    cfg = inp.config
    transformers.set_seed(cfg.seed)
    label2id = {lab: i for i, lab in enumerate(inp.labels)}
    log = [
        f"forge peft backend | run {inp.run_id} | config {inp.config_hash}",
        f"base={cfg.base_model} rank={cfg.lora.rank} alpha={cfg.lora.alpha} "
        f"dropout={cfg.lora.dropout} targets={cfg.lora.target_modules} lr={cfg.lr:g} "
        f"epochs={cfg.epochs} batch={cfg.batch_size} seed={cfg.seed}",
        f"train={len(inp.train)} val={len(inp.val)} predict={len(inp.predict)} labels={inp.labels}",
    ]

    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:  # Llama-family tokenizers ship without a pad token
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
    trainable, total = model.get_nb_trainable_parameters()
    log.append(f"trainable params {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    def encode(rows):
        """A plain list of feature dicts: Trainer accepts any sized, indexable dataset."""
        enc = tokenizer(
            [str(r[inp.text_field]) for r in rows], truncation=True, max_length=cfg.max_seq_len
        )
        return [
            {"input_ids": ids, "attention_mask": mask, "labels": label2id[str(r[inp.label_field])]}
            for ids, mask, r in zip(enc["input_ids"], enc["attention_mask"], rows, strict=True)
        ]

    steps_per_epoch = math.ceil(len(inp.train) / cfg.batch_size)
    args = transformers.TrainingArguments(
        output_dir=str(inp.run_dir / "hf"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.lr,
        # an integer step count works on transformers 4.x and 5.x (5.x dropped warmup_ratio)
        warmup_steps=round(steps_per_epoch * cfg.epochs * cfg.warmup_ratio),
        lr_scheduler_type="cosine",
        seed=cfg.seed,
        logging_steps=max(1, steps_per_epoch // 10),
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
    log.append(f"device {args.device}")
    started = time.perf_counter()
    trainer.train()
    wall_hours = (time.perf_counter() - started) / 3600
    shutil.rmtree(inp.run_dir / "hf", ignore_errors=True)  # Trainer scratch dir (no checkpoints)
    model.save_pretrained(str(inp.run_dir / "adapter"))
    tokenizer.save_pretrained(str(inp.run_dir / "adapter"))

    history = trainer.state.log_history
    points = [
        {
            "step": e["step"],
            "epoch": round(e.get("epoch", 0.0), 3),
            "train_loss": round(e["loss"], 4),
            "lr": float(f"{e['learning_rate']:.4g}") if "learning_rate" in e else None,
        }
        for e in history
        if "loss" in e
    ]
    val_points = [
        {"epoch": round(e.get("epoch", 0.0), 3), "val_loss": round(e["eval_loss"], 4)}
        for e in history
        if "eval_loss" in e
    ]
    log += [", ".join(f"{k}={v}" for k, v in e.items()) for e in history]

    # Per-request inference, timed one example at a time like a serving call.
    model.eval()
    device = next(model.parameters()).device

    def forward(text: str):
        enc = tokenizer(text, truncation=True, max_length=cfg.max_seq_len, return_tensors="pt")
        batch = {k: enc[k].to(device) for k in MODEL_INPUTS if k in enc}
        return torch.softmax(model(**batch).logits[0].float(), dim=-1).tolist()

    preds, total_ms = [], 0.0
    with torch.no_grad():
        # Warm-up: one untimed call per distinct input length. Accelerators (MPS especially)
        # compile kernels the first time they see a shape; that one-off cost (~15x a normal
        # request) is not serving latency and would otherwise land in the timed requests.
        warmed: set[int] = set()
        for row in inp.predict:
            text = str(row[inp.text_field])
            n_tokens = len(
                tokenizer(text, truncation=True, max_length=cfg.max_seq_len)["input_ids"]
            )
            if n_tokens not in warmed:
                warmed.add(n_tokens)
                forward(text)
        log.append(f"latency warm-up: {len(warmed)} distinct input lengths")
        for row in inp.predict:
            t0 = time.perf_counter()
            probs = forward(str(row[inp.text_field]))  # .tolist() syncs the device
            ms = (time.perf_counter() - t0) * 1000
            total_ms += ms
            scores = {lab: round(probs[i], 4) for lab, i in label2id.items()}
            preds.append(
                {
                    "id": str(row[inp.id_field]),
                    "prediction": max(scores, key=lambda k: (scores[k], k)),
                    "scores": scores,
                    "latency_ms": round(ms, 2),
                    "run_id": inp.run_id,
                }
            )
    price = cfg.gpu_usd_per_hour or 0.0
    log.append(
        f"done: wall_clock_hours={wall_hours:.4f} train_usd={wall_hours * price:.4f} "
        f"predict_ms_total={total_ms:.0f}"
    )
    return TrainOutput(
        steps=trainer.state.global_step,
        steps_per_epoch=steps_per_epoch,
        loss_points=points,
        val_points=val_points,
        log_lines=log,
        predictions=preds,
        train_usd=round(wall_hours * price, 4),
        eval_usd=round(total_ms / 3.6e6 * price, 6),
        adapter_files=sorted(p.name for p in (inp.run_dir / "adapter").iterdir()),
        summary={
            "wall_clock_hours": round(wall_hours, 4),
            "device": str(args.device),
            "trainable_params": trainable,
            "total_params": total,
        },
    )
