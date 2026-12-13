"""Deterministic simulated fine-tuning, so the whole pipeline runs offline in seconds.

The mock turns a config into a *profile* using documented, monotone rules (bigger base model
or LoRA rank -> better and slower; too-high learning rate -> unstable, collapses toward the
majority class and overconfident; ...). It then simulates per-example scores from a
calibrated binormal model:

    logit_k = mu_k * [k == gold] + log(prior_k) + sqrt(mu) * eps_k
    eps_k   = 0.6 * shared(example, k) + 0.8 * own(config_hash, example, k)

* ``mu`` is the class separation (skill). With unit-free sigma^2 = mu, the scores are
  calibrated by construction, so miscalibration only appears when the profile adds it.
* the ``shared`` noise term is the same for every model: hard examples are hard for all of
  them, so model errors correlate the way they do in reality.
* everything is seeded by the config hash and the example id, so identical config + data
  give byte-identical output, and changing ``seed`` changes the noise draws.

The mock needs gold labels to simulate a model of a given quality. That is the point of a
simulator, and it never feeds them back into scores in any other way.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field

from ...common.io import rnd, sha256_text
from ...common.rng import stable_hash, stable_uniform
from ..config import TrainConfig
from .base import TrainInputs, TrainOutput


@dataclass(frozen=True)
class ModelCard:
    mu: float  # base class separation after a standard 2-epoch, rank-8 fine-tune
    latency_ms: float  # median per-request latency
    gpu_usd_per_hour: float
    train_tokens_per_hour: float
    infer_usd_per_1k_tokens: float


MODEL_CARDS = {
    "tiny-llm-125m": ModelCard(1.0, 18.0, 0.60, 1.6e6, 0.00005),
    "small-llm-1b": ModelCard(2.0, 55.0, 1.20, 4.0e5, 0.0002),
    "base-llm-7b": ModelCard(3.0, 290.0, 3.90, 6.0e4, 0.0015),
}
LR_SWEET_SPOT = 2e-4
# Noise mix: errors are mostly shared between models (hard examples are hard for everyone).
SHARED_NOISE, OWN_NOISE = 0.8, 0.6
# Instability (lr too high): confidence on minority-class inputs collapses toward the prior
# (ranking and calibration break, argmax mostly survives), the minority class is learned a
# little worse, and the model becomes overconfident everywhere else.
MINORITY_COLLAPSE, MINORITY_LOSS, OVERCONFIDENCE = 1.3, 0.8, 1.4


@dataclass
class Profile:
    mu: float
    mu_minority: float
    minority_scale: float  # < 1 shrinks minority-class logits toward the prior
    sharpness: float  # > 1 means overconfident reported scores
    instability: float
    latency_ms: float
    explain: list[str] = field(default_factory=list)


def make_profile(cfg: TrainConfig) -> Profile:
    if cfg.base_model not in MODEL_CARDS:
        raise ValueError(
            f"mock backend knows base models {sorted(MODEL_CARDS)}, not {cfg.base_model!r}"
        )
    card = MODEL_CARDS[cfg.base_model]
    lr_log = math.log10(cfg.lr / LR_SWEET_SPOT)
    rank_gain = 0.35 * math.log2(cfg.lora.rank / 8)
    epoch_gain = 0.3 * (min(cfg.epochs, 3) - 2) - 0.3 * max(0, cfg.epochs - 4)
    lr_penalty = 0.4 * lr_log**2
    dropout_penalty = 2.0 * max(0.0, cfg.lora.dropout - 0.1)
    mu = max(0.2, card.mu + rank_gain + epoch_gain - lr_penalty - dropout_penalty)
    instability = max(0.0, lr_log - 0.3)  # lr more than ~2x the sweet spot
    explain = [
        f"base {cfg.base_model}: separation {card.mu}",
        f"LoRA rank {cfg.lora.rank}: {rank_gain:+.2f}",
        f"{cfg.epochs} epochs: {epoch_gain:+.2f}",
        f"lr {cfg.lr:g} ({lr_log:+.2f} decades from {LR_SWEET_SPOT:g}): {-lr_penalty:+.2f}",
    ]
    if dropout_penalty:
        explain.append(f"dropout {cfg.lora.dropout}: {-dropout_penalty:+.2f}")
    if instability:
        explain.append(
            f"lr too high: unstable ({instability:.2f}) -> minority-class confidence "
            "collapses, overconfident elsewhere"
        )
    return Profile(
        mu=mu,
        mu_minority=max(0.1, mu - MINORITY_LOSS * instability),
        minority_scale=max(0.1, 1.0 - MINORITY_COLLAPSE * instability),
        sharpness=1.0 + OVERCONFIDENCE * instability + 0.1 * max(0, cfg.epochs - 3),
        instability=instability,
        latency_ms=card.latency_ms * (1 + cfg.lora.rank / 512),
        explain=explain,
    )


def _gauss(*parts: object) -> float:
    u1 = max(stable_uniform("g1", *parts), 1e-12)
    u2 = stable_uniform("g2", *parts)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _avg_tokens(rows: list[dict], text_field: str, cap: int) -> float:
    if not rows:
        return 0.0
    return sum(min(cap, 1.3 * len(str(r[text_field]).split())) for r in rows) / len(rows)


def _lr_at(step: int, total: int, cfg: TrainConfig) -> float:
    warmup = max(1, round(total * cfg.warmup_ratio))
    if step <= warmup:
        return cfg.lr * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


def train(inp: TrainInputs) -> TrainOutput:
    cfg, h = inp.config, inp.config_hash
    prof = make_profile(cfg)
    labels = inp.labels
    counts = Counter(str(r[inp.label_field]) for r in inp.train)
    n_train = len(inp.train)
    prior = {k: (counts.get(k, 0) + 1) / (n_train + len(labels)) for k in labels}
    majority = max(labels, key=lambda k: (counts.get(k, 0), k))
    minority = min(labels, key=lambda k: (counts.get(k, 0), k))

    # ---- loss curve: exponential decay to a skill-dependent floor, spikes if unstable
    steps_per_epoch = max(1, math.ceil(n_train / cfg.batch_size))
    total = steps_per_epoch * cfg.epochs
    floor = max(0.04, 0.62 - 0.12 * prof.mu) + 0.3 * prof.instability
    start = math.log(max(2, len(labels))) + 0.25
    every = max(1, total // 60)
    points, log_lines = [], []
    log_lines.append(f"forge mock backend | run {inp.run_id} | config {h}")
    log_lines.append(
        f"base={cfg.base_model} rank={cfg.lora.rank} alpha={cfg.lora.alpha} "
        f"dropout={cfg.lora.dropout} lr={cfg.lr:g} epochs={cfg.epochs} "
        f"batch={cfg.batch_size} seed={cfg.seed}"
    )
    log_lines.append(
        f"train={n_train} val={len(inp.val)} predict={len(inp.predict)} "
        f"labels={labels} steps={total}"
    )
    log_lines.extend(f"profile: {line}" for line in prof.explain)
    for step in range(every, total + 1, every):
        t = step / total
        loss = floor + (start - floor) * math.exp(-4.0 * t)
        loss += 0.03 * (stable_uniform(h, "noise", step) - 0.5)
        if prof.instability and stable_uniform(h, "spike", step) < 0.12:
            loss += 0.9 * prof.instability * stable_uniform(h, "spike-size", step)
        lr = _lr_at(step, total, cfg)
        epoch = min(cfg.epochs, 1 + (step - 1) // steps_per_epoch)
        points.append(
            {"step": step, "epoch": epoch, "train_loss": round(loss, 4), "lr": float(f"{lr:.4g}")}
        )
        log_lines.append(f"step {step:>5}/{total} epoch {epoch} loss {loss:.4f} lr {lr:.3e}")
    val_points = []
    for epoch in range(1, cfg.epochs + 1):
        t = epoch / cfg.epochs
        overfit = 0.06 * max(0, epoch - 3)
        val = floor + 0.05 + (start - floor) * math.exp(-4.0 * t) + overfit
        val_points.append({"epoch": epoch, "val_loss": round(val, 4)})
        log_lines.append(f"epoch {epoch} val_loss {val:.4f}")

    # ---- predictions on the predict split
    preds = []
    sd = math.sqrt(prof.mu)
    latencies = []
    for row in inp.predict:
        rid = str(row[inp.id_field])
        gold = str(row[inp.label_field])
        is_minority = gold == minority
        mu_gold = prof.mu_minority if is_minority else prof.mu
        logits = {}
        for k in labels:
            eps = SHARED_NOISE * _gauss("shared", rid, k) + OWN_NOISE * _gauss(h, rid, k)
            logits[k] = (mu_gold if k == gold else 0.0) + math.log(prior[k]) + sd * eps
        scale = prof.sharpness * (prof.minority_scale if is_minority else 1.0)
        top = max(logits.values())
        exps = {k: math.exp(scale * (v - top)) for k, v in logits.items()}
        total_e = sum(exps.values())
        scores = {k: round(exps[k] / total_e, 4) for k in labels}
        pred = max(labels, key=lambda k: (scores[k], k))
        tokens = 1.3 * len(str(row[inp.text_field]).split())
        latency = prof.latency_ms * (0.8 + tokens / 150) * math.exp(0.35 * _gauss(h, "lat", rid))
        latencies.append(latency)
        preds.append(
            {
                "id": rid,
                "prediction": pred,
                "scores": scores,
                "latency_ms": round(latency, 2),
                "run_id": inp.run_id,
            }
        )

    # ---- simulated cost
    card = MODEL_CARDS[cfg.base_model]
    train_tokens = n_train * cfg.epochs * _avg_tokens(inp.train, inp.text_field, cfg.max_seq_len)
    gpu_hours = train_tokens / card.train_tokens_per_hour * (1 + cfg.lora.rank / 256)
    train_usd = gpu_hours * card.gpu_usd_per_hour
    eval_tokens = len(inp.predict) * _avg_tokens(inp.predict, inp.text_field, cfg.max_seq_len)
    eval_usd = eval_tokens / 1000 * card.infer_usd_per_1k_tokens
    log_lines.append(
        f"done: final_loss={points[-1]['train_loss']:.4f} "
        f"simulated_gpu_hours={gpu_hours:.3f} train_usd={train_usd:.4f}"
    )

    # ---- mock adapter (stands in for adapter_model.safetensors)
    adapter = inp.run_dir / "adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    adapter_config = {
        "base_model_name_or_path": cfg.base_model,
        "peft_type": "LORA",
        "r": cfg.lora.rank,
        "lora_alpha": cfg.lora.alpha,
        "lora_dropout": cfg.lora.dropout,
        "target_modules": sorted(cfg.lora.target_modules),
        "mock": True,
    }
    (adapter / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2) + "\n", encoding="utf-8"
    )
    digest = sha256_text(f"{h}:{inp.dataset_sha256}")
    (adapter / "adapter_model.mock").write_text(
        f"mock LoRA weights\nconfig_hash={h}\ndataset_sha256={inp.dataset_sha256}\n"
        f"weights_digest={digest}\nseed_stream={stable_hash(h, 'weights') % 10**9}\n",
        encoding="utf-8",
    )
    return TrainOutput(
        steps=total,
        steps_per_epoch=steps_per_epoch,
        loss_points=points,
        val_points=val_points,
        log_lines=log_lines,
        predictions=preds,
        train_usd=rnd(train_usd, 4) or 0.0,
        eval_usd=rnd(eval_usd, 4) or 0.0,
        adapter_files=["adapter_config.json", "adapter_model.mock"],
        summary={
            "profile": {
                "separation": rnd(prof.mu),
                "minority_separation": rnd(prof.mu_minority),
                "minority_confidence_scale": rnd(prof.minority_scale),
                "sharpness": rnd(prof.sharpness),
                "instability": rnd(prof.instability),
            },
            "simulated_gpu_hours": rnd(gpu_hours, 4),
            "majority_label": majority,
            "minority_label": minority,
        },
    )
