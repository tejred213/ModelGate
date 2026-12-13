#!/usr/bin/env python3
"""Generate every demo fixture for ModelGate with a fixed seed.

    python examples/sample_data.py            # writes examples/data/
    python examples/sample_data.py --out DIR  # somewhere else

Everything is synthetic product reviews ("pos"/"neg", ~25% negative) with known ground truth:

    data/raw/        Curator input: a review pool + a frozen test set, with injected exact
                     duplicates, near duplicates, PII and train/test leakage
                     (raw/ground_truth.json lists exactly what was injected)
    data/dataset/    a clean, already-split dataset (Forge and Lens standalone demos)
    data/lens/       one production model's predictions + labels + a minimal evalpack
    data/probe/      an eval set that *looks* fine: 10% label noise, contaminated with train
                     copies, plus a saturated second task and three candidate prediction files
    data/gate/       pre-evaluated run.json files + a policy (Gate standalone demo)

This script deliberately does not import modelgate: fixtures are plain JSON written to the
published artifact contracts, so each module's demo exercises the real reader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

SEED = 1234
CREATED_AT = "2026-01-01T00:00:00Z"

# --------------------------------------------------------------------------- text engine

PRODUCTS = {
    "kitchen": [
        "blender",
        "kettle",
        "air fryer",
        "toaster",
        "coffee grinder",
        "rice cooker",
        "stand mixer",
        "knife set",
    ],
    "electronics": [
        "headphones",
        "keyboard",
        "monitor",
        "wireless mouse",
        "smart plug",
        "webcam",
        "power bank",
        "bluetooth speaker",
    ],
    "home": [
        "desk lamp",
        "office chair",
        "bed sheet set",
        "vacuum",
        "humidifier",
        "wall clock",
        "towel set",
        "storage bin",
    ],
    "outdoor": [
        "rain jacket",
        "camping tent",
        "water bottle",
        "hiking boot pair",
        "bike light",
        "sleeping bag",
        "trekking pole set",
        "cooler",
    ],
    "fitness": [
        "yoga mat",
        "dumbbell pair",
        "jump rope",
        "foam roller",
        "resistance band set",
        "fitness tracker",
        "gym bag",
        "kettlebell",
    ],
}
CATEGORY_WEIGHTS = {
    "kitchen": 0.30,
    "electronics": 0.28,
    "home": 0.20,
    "outdoor": 0.14,
    "fitness": 0.08,
}
ASPECTS = {
    "kitchen": ["lid", "motor", "handle", "heating element", "blade", "power cord"],
    "electronics": ["battery", "charging port", "speaker", "screen", "firmware", "cable"],
    "home": ["fabric", "frame", "finish", "switch", "filter", "stitching"],
    "outdoor": ["zipper", "seams", "strap", "buckle", "lining", "clip"],
    "fitness": ["grip", "surface", "strap", "coating", "handle", "display"],
}
POS_OPEN = [
    "Really happy with this {product}.",
    "This {product} exceeded my expectations.",
    "Great {product} for {price} dollars.",
    "I love this {product} so far.",
    "Solid {product}, works as described.",
    "Five stars for this {product}.",
    "Impressed by this {product} after {n} weeks.",
    "Best {product} I have owned.",
    "Excellent {product}, very happy.",
    "Very pleased with the {product}.",
]
NEG_OPEN = [
    "Disappointed with this {product}.",
    "This {product} stopped working after {n} weeks.",
    "Would never buy this {product} again.",
    "Poor quality {product}, sadly.",
    "The {product} broke within {n} days.",
    "Returned this {product} after {n} days.",
    "Terrible experience with this {product}.",
    "Cheap and flimsy {product}.",
    "Awful {product}, avoid it.",
    "Frustrated with the {product}.",
]
POS_ASPECT = [
    "The {aspect} is excellent.",
    "The {aspect} feels sturdy and reliable.",
    "Setup took only {n} minutes.",
    "Support answered within {n} hours and was helpful.",
    "The {aspect} works perfectly.",
    "The {aspect} is better than expected.",
    "Even the {aspect} is well made.",
    "The {aspect} still looks great.",
]
NEG_ASPECT = [
    "The {aspect} is flimsy.",
    "Support took {n} days to reply.",
    "The {aspect} failed on day {n}.",
    "The {aspect} is worse than advertised.",
    "The {aspect} cracked almost immediately.",
    "The {aspect} is defective.",
    "The {aspect} feels cheap and wobbly.",
    "The {aspect} keeps failing.",
]
DETAILS = [
    "Bought it for my {relative} in {month}.",
    "Ordered the {color} version.",
    "It arrived on a {weekday} in a {size} box.",
    "Using it mostly in the {room}.",
    "Paid {price} dollars during a sale.",
    "Order {order} for reference.",
    "Shipped from the {city} warehouse.",
    "This is my {ordinal} {product} from this brand.",
    "Delivery took {n} days to {city}.",
    "Got the {color} one for the {room}.",
    "Picked it up on a {weekday} morning.",
    "My {relative} uses it {n} times a week.",
]
POS_CLOSE = [
    "Would buy again.",
    "Highly recommended.",
    "Happy customer here.",
    "Worth every penny.",
    "Great value overall.",
    "Glad I bought it.",
]
NEG_CLOSE = [
    "Asking for a refund.",
    "Avoid this one.",
    "Waste of money.",
    "Expected far more from it.",
    "Very disappointing overall.",
    "Regret buying it.",
]
# Hard examples: the sentiment words point the wrong way (negation, sarcasm, letdowns).
HARD_POS = [
    "Not bad at all, the {aspect} surprised me.",
    "I expected to hate this {product} but it never fails.",
    "Skeptical at first, zero problems after {n} weeks.",
    "Nothing broke in {n} months, the {aspect} holds up.",
]
HARD_NEG = [
    "I really wanted to love this {product}, it looked great online.",
    "Great idea, but the {aspect} is a letdown.",
    "Looks nice in photos, the {aspect} is another story.",
    "Perfect for about {n} days, then the {aspect} gave up.",
]
HARD_CLOSE = [
    "That is all.",
    "Make of that what you will.",
    "Just my experience.",
    "Posting this for others.",
]
SLOTS = {
    "relative": [
        "sister",
        "brother",
        "mother",
        "father",
        "neighbor",
        "cousin",
        "roommate",
        "grandmother",
        "uncle",
        "coworker",
    ],
    "month": [
        "January",
        "February",
        "March",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ],
    "color": ["black", "white", "grey", "navy", "green", "red", "teal", "sand", "orange"],
    "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "size": ["small", "huge", "dented", "plain", "double", "padded"],
    "room": ["kitchen", "garage", "office", "bedroom", "living room", "basement", "studio"],
    "city": [
        "Denver",
        "Austin",
        "Columbus",
        "Reno",
        "Tampa",
        "Boise",
        "Omaha",
        "Tucson",
        "Raleigh",
        "Fresno",
    ],
    "ordinal": ["second", "third", "fourth", "first"],
}
FIRST_NAMES = ["Maria", "James", "Priya", "Daniel", "Aisha", "Robert"]
LAST_NAMES = ["Lopez", "Carter", "Shah", "Novak", "Okafor", "Fischer"]
NEAR_DUP_WORDS = ["really", "honestly", "definitely", "truly", "seriously", "frankly"]


class TextGen:
    """Composes 4-5 sentence reviews; no two records share more than one sentence."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.sentence_owner: dict[str, list[int]] = {}
        self.n = 0

    def _fill(self, template: str, product: str, aspect: str) -> str:
        r = self.rng
        values = {k: r.choice(v) for k, v in SLOTS.items()}
        values.update(
            product=product,
            aspect=aspect,
            n=r.randint(2, 29),
            price=r.randint(12, 240),
            order=r.randint(10000, 99999),
        )
        return template.format(**values)

    def review(self, label: str, hard: bool) -> tuple[str, str]:
        r = self.rng
        for _ in range(200):
            category = r.choices(list(CATEGORY_WEIGHTS), weights=list(CATEGORY_WEIGHTS.values()))[0]
            product = r.choice(PRODUCTS[category])
            aspect = r.choice(ASPECTS[category])
            if hard:
                pool = HARD_POS if label == "pos" else HARD_NEG
                parts = [pool, DETAILS, DETAILS, HARD_CLOSE]
            elif label == "pos":
                parts = [POS_OPEN, POS_ASPECT, DETAILS, DETAILS, POS_CLOSE]
            else:
                parts = [NEG_OPEN, NEG_ASPECT, DETAILS, DETAILS, NEG_CLOSE]
            sentences = [self._fill(r.choice(p), product, aspect) for p in parts]
            if len(set(sentences)) < len(sentences):
                continue
            shared = Counter(o for s in sentences[:-1] for o in self.sentence_owner.get(s, ()))
            if shared and max(shared.values()) >= 2:
                continue  # would be too similar to an existing record: resample
            for s in sentences[:-1]:
                self.sentence_owner.setdefault(s, []).append(self.n)
            self.n += 1
            return " ".join(sentences), category
        raise RuntimeError("could not generate a sufficiently unique review")


def make_records(gen: TextGen, n: int, prefix: str, neg_share=0.25, hard_share=0.08):
    rng = gen.rng
    out = []
    for i in range(n):
        label = "neg" if rng.random() < neg_share else "pos"
        hard = rng.random() < hard_share
        text, category = gen.review(label, hard)
        out.append(
            {"id": f"{prefix}-{i + 1:04d}", "text": text, "label": label, "category": category}
        )
    return out


# --------------------------------------------------------------------------- helpers


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def stable_uniform(*parts) -> float:
    key = "\x1f".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64


def stable_gauss(*parts) -> float:
    u1 = max(stable_uniform("g1", *parts), 1e-12)
    u2 = stable_uniform("g2", *parts)
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def shingle_jaccard(a: str, b: str, k: int = 5) -> float:
    na, nb = normalize(a), normalize(b)
    sa = {na[i : i + k] for i in range(len(na) - k + 1)}
    sb = {nb[i : i + k] for i in range(len(nb) - k + 1)}
    return len(sa & sb) / len(sa | sb)


def simulate_predictions(
    records,
    run_id,
    skill,
    label_field="label",
    classes=("neg", "pos"),
    minority="neg",
    minority_penalty=0.0,
    sharpness=1.0,
    task_id=None,
    truth=None,
):
    """A stand-in model whose scores are calibrated by construction.

    Per example: margin = skill - difficulty + noise; confidence = sigmoid(|margin|); the
    prediction is correct with probability equal to that confidence. ``sharpness`` != 1
    distorts the *reported* confidence (miscalibration). ``truth`` optionally maps
    id -> the true label when the eval labels themselves are noisy.
    """
    out = []
    for rec in records:
        gold = (truth or {}).get(rec["id"], rec[label_field])
        difficulty = stable_uniform("difficulty", rec["id"])
        margin = skill - 2.2 * difficulty + 0.9 * stable_gauss(run_id, rec["id"])
        if gold == minority:
            margin -= minority_penalty
        conf = 1 / (1 + math.exp(-abs(margin)))
        correct = stable_uniform("draw", run_id, rec["id"]) < conf
        others = [c for c in classes if c != gold]
        wrong = others[int(stable_uniform("wrong", run_id, rec["id"]) * len(others))]
        predicted = gold if correct else wrong
        shown = 1 / (1 + math.exp(-sharpness * abs(margin)))
        rest = [c for c in classes if c != predicted]
        weights = [0.5 + stable_uniform("w", run_id, rec["id"], c) for c in rest]
        scores = {predicted: shown}
        for c, wgt in zip(rest, weights, strict=True):
            scores[c] = (1 - shown) * wgt / sum(weights)
        scores = {c: round(scores[c], 4) for c in classes}
        row = {
            "id": rec["id"],
            "prediction": predicted,
            "scores": scores,
            "latency_ms": round(40 + 25 * stable_uniform("lat", run_id, rec["id"]), 1),
            "run_id": run_id,
        }
        if task_id:
            row["task_id"] = task_id
        out.append(row)
    return out


def dataset_manifest(records, source_path, records_name="records.jsonl", note=""):
    counts = Counter(r["label"] for r in records)
    splits = Counter(r["split"] for r in records)
    by_split = {
        s: dict(sorted(Counter(r["label"] for r in records if r["split"] == s).items()))
        for s in sorted(splits)
    }
    return {
        "schema_version": "1.0",
        "created_at": CREATED_AT,
        "source": {"path": source_path, "sha256": "fixture", "n_records": len(records)},
        "records_path": records_name,
        "id_field": "id",
        "text_field": "text",
        "split_field": "split",
        "splits": {s: splits.get(s, 0) for s in ("train", "val", "test")},
        "checks": {
            "dedupe": {"exact_duplicates": 0, "near_duplicates": 0, "removed": 0},
            "pii": {"emails": 0, "phones": 0, "names": 0, "redacted": False},
            "leakage": {"eval_examples_in_train": 0, "method": "exact|ngram", "removed": 0},
        },
        "labels": {
            "field": "label",
            "distribution": {k: round(v / len(records), 4) for k, v in sorted(counts.items())},
            "counts": dict(sorted(counts.items())),
            "by_split": by_split,
            "strata": {},
        },
        "seed": SEED,
        "params": {"fixture": note or "generated by examples/sample_data.py, not curated"},
    }


# --------------------------------------------------------------------------- fixtures


def build_dataset_fixture(gen: TextGen, out: Path):
    recs = make_records(gen, 1300, "ds")
    for i, r in enumerate(recs):
        r["split"] = "train" if i < 800 else ("val" if i < 900 else "test")
    d = out / "dataset"
    write_jsonl(d / "records.jsonl", recs)
    manifest = dataset_manifest(recs, "examples/sample_data.py")
    manifest["records_sha256"] = sha256_bytes((d / "records.jsonl").read_bytes())
    write_json(d / "dataset.json", manifest)
    return recs


def build_lens_fixture(dataset_records, out: Path):
    test = [r for r in dataset_records if r["split"] == "test"]
    d = out / "lens"
    write_jsonl(d / "preds.jsonl", simulate_predictions(test, "prod-model", skill=3.6))
    write_jsonl(
        d / "labels.jsonl",
        [{"id": r["id"], "label": r["label"], "category": r["category"]} for r in test],
    )
    write_json(
        d / "evalpack.json",
        {
            "schema_version": "1.0",
            "created_at": CREATED_AT,
            "dataset_ref": "../dataset/dataset.json",
            "tasks": [
                {
                    "id": "sentiment",
                    "type": "classification",
                    "input_field": "text",
                    "label_field": "label",
                    "split": "test",
                    "labels": ["neg", "pos"],
                    "positive_label": "neg",
                    "graders": [{"type": "exact"}],
                    "metrics": ["accuracy", "f1_macro", "pr_auc", "ece", "brier"],
                }
            ],
            "params": {"fixture": "minimal evalpack for the Lens standalone demo"},
        },
    )


def build_raw_fixture(gen: TextGen, out: Path):
    """Curator input with injected problems; ground truth written alongside."""
    rng = gen.rng
    pool = make_records(gen, 1100, "rv")
    test = make_records(gen, 200, "bench")
    used: set[int] = set()

    def take(k):
        idx = [i for i in range(len(pool)) if i not in used]
        chosen = rng.sample(idx, k)
        used.update(chosen)
        return chosen

    extra = []
    # Exact duplicates: verbatim, re-cased or re-punctuated copies (identical once normalised).
    for j, i in enumerate(take(14)):
        src = pool[i]
        text = src["text"]
        if j % 3 == 1:
            text = text.upper()
        elif j % 3 == 2:
            text = "  " + text.replace(".", "!") + " "
        extra.append({**src, "id": f"{src['id']}-dup", "text": text})
    # Near duplicates: one inserted word; must stay above the 0.8 shingle-Jaccard threshold.
    for j, i in enumerate(take(9)):
        src = pool[i]
        words = src["text"].split(" ")
        pos = 1 + j % 3
        words.insert(pos, NEAR_DUP_WORDS[j % len(NEAR_DUP_WORDS)])
        text = " ".join(words)
        assert normalize(text) != normalize(src["text"])
        assert shingle_jaccard(text, src["text"]) >= 0.85, "near-dup injection too weak"
        extra.append({**src, "id": f"{src['id']}-near", "text": text})
    # PII: one item appended to distinct records.
    pii_targets = take(14)
    for j, i in enumerate(pii_targets):
        rec = pool[i]
        if j < 6:
            user = f"{FIRST_NAMES[j].lower()}.{LAST_NAMES[j].lower()}{rng.randint(10, 99)}"
            rec["text"] += f" Reach me at {user}@example.com with questions."
        elif j < 11:
            a, b, c = rng.randint(201, 989), rng.randint(200, 999), rng.randint(1000, 9999)
            fmt = [
                f"({a}) {b}-{c}",
                f"{a}-{b}-{c}",
                f"+1 {a} {b} {c}",
                f"{a}.{b}.{c}",
                f"({a}) {b}-{c}",
            ][j - 6]
            rec["text"] += f" Call me at {fmt} about the warranty."
        else:
            k = j - 11
            rec["text"] += f" Signed, {FIRST_NAMES[k]} {LAST_NAMES[(k + 3) % 6]}."
    # Leakage: frozen-test examples copied into the training pool (exact and embedded).
    for j, t in enumerate(rng.sample(test, 8)):
        if j < 5:
            text = t["text"] if j % 2 == 0 else t["text"].lower()
            method = "exact"
        else:
            text = t["text"] + " " + gen._fill(rng.choice(DETAILS), "item", "part")
            method = "ngram"
        extra.append({**t, "id": f"leak-{j + 1}-{method}", "text": text})

    rows = pool + extra
    rng.shuffle(rows)
    d = out / "raw"
    write_jsonl(d / "reviews.jsonl", rows)
    write_jsonl(d / "test.jsonl", test)
    write_json(
        d / "ground_truth.json",
        {
            "exact_duplicates": 14,
            "near_duplicates": 9,
            "pii": {"emails": 6, "phones": 5, "names": 3},
            "leakage": 8,
            "leakage_by_method": {"exact": 5, "ngram": 3},
            "pool_records": len(rows),
            "test_records": len(test),
            "notes": "test.jsonl is a frozen benchmark: curate pins it to the test split.",
        },
    )


def build_probe_fixture(gen: TextGen, out: Path):
    """An eval set that looks fine but is noisy, contaminated, and saturated on one task."""
    rng = gen.rng
    train = make_records(gen, 600, "pt")
    test = make_records(gen, 200, "pe")
    truth = {r["id"]: r["label"] for r in test}
    # 10% label noise in the test labels.
    for r in rng.sample(test, 20):
        r["label"] = "pos" if r["label"] == "neg" else "neg"
    # 15% contamination: test examples copied (verbatim or embedded) into train.
    for j, t in enumerate(rng.sample(test, 30)):
        text = (
            t["text"]
            if j % 2 == 0
            else t["text"] + " " + gen._fill(rng.choice(DETAILS), "item", "x")
        )
        train.append({**t, "id": f"pt-copy-{j + 1:02d}", "label": truth[t["id"]], "text": text})
    for r in train:
        r["split"] = "train"
    for r in test:
        r["split"] = "test"
    recs = train + test
    d = out / "probe"
    write_jsonl(d / "records.jsonl", recs)
    manifest = dataset_manifest(recs, "examples/sample_data.py", note="probe demo: not curated")
    manifest["records_sha256"] = sha256_bytes((d / "records.jsonl").read_bytes())
    write_json(d / "dataset.json", manifest)
    categories = sorted(CATEGORY_WEIGHTS)
    for k, skill in enumerate([2.9, 3.2, 3.5], 1):
        run = f"cand-{k}"
        rows = simulate_predictions(test, run, skill=skill, task_id="sentiment", truth=truth)
        rows += simulate_predictions(
            test,
            run,
            skill=7.5,
            label_field="category",
            classes=tuple(categories),
            minority="",
            task_id="category",
        )
        write_jsonl(d / "candidates" / f"{run}.jsonl", rows)


def build_gate_fixture(out: Path):
    """Pre-evaluated runs (results already filled) for the Gate standalone demo."""

    def run(run_id, base, rank, lr, results, cost, latency):
        return {
            "schema_version": "1.0",
            "run_id": run_id,
            "created_at": CREATED_AT,
            "model": {
                "base": base,
                "adapter_path": f"runs/{run_id}/adapter",
                "backend": "mock",
                "config": {"base_model": base, "lora": {"rank": rank}, "lr": lr},
            },
            "evalpack_ref": None,
            "evaluation_status": "complete",
            "results": [
                {
                    "task_id": "sentiment",
                    "n": 1000,
                    "source": "fixture",
                    "metrics": {m: {"value": v, "ci95": ci} for m, (v, ci) in results.items()},
                }
            ],
            "cost": {"train_usd": cost[0], "eval_usd": cost[1]},
            "latency": {"mean_ms": latency[0], "p95_ms": latency[1]},
        }

    runs = {
        "baseline": run(
            "baseline",
            "small-llm-1b",
            8,
            2e-4,
            {
                "accuracy": (0.865, [0.844, 0.886]),
                "pr_auc": (0.78, [0.75, 0.81]),
                "ece": (0.05, [0.04, 0.062]),
            },
            (3.1, 0.04),
            (58.0, 98.0),
        ),
        "candidate-a": run(
            "candidate-a",
            "small-llm-1b",
            16,
            2e-4,
            {
                "accuracy": (0.905, [0.887, 0.922]),
                "pr_auc": (0.86, [0.835, 0.884]),
                "ece": (0.04, [0.031, 0.052]),
            },
            (5.2, 0.04),
            (61.0, 104.0),
        ),
        "candidate-b": run(
            "candidate-b",
            "base-llm-7b",
            64,
            1e-4,
            {
                "accuracy": (0.935, [0.92, 0.95]),
                "pr_auc": (0.92, [0.9, 0.94]),
                "ece": (0.03, [0.022, 0.04]),
            },
            (96.0, 0.3),
            (350.0, 640.0),
        ),
        "candidate-c": run(
            "candidate-c",
            "small-llm-1b",
            16,
            2e-3,
            {
                "accuracy": (0.9, [0.881, 0.918]),
                "pr_auc": (0.66, [0.625, 0.695]),
                "ece": (0.11, [0.095, 0.126]),
            },
            (5.2, 0.04),
            (61.0, 104.0),
        ),
        "candidate-d": run(
            "candidate-d",
            "small-llm-1b",
            8,
            3e-4,
            {
                "accuracy": (0.858, [0.836, 0.879]),
                "pr_auc": (0.79, [0.76, 0.82]),
                "ece": (0.058, [0.046, 0.071]),
            },
            (3.3, 0.04),
            (58.0, 99.0),
        ),
    }
    d = out / "gate"
    for rid, r in runs.items():
        write_json(d / "runs" / rid / "run.json", r)
    (d / "policy.yaml").write_text(
        "version: 1\n"
        "baseline: runs/baseline/run.json   # resolved from the CWD, else next to this file\n"
        "rules:\n"
        '  - { metric: accuracy, task: "*", min: 0.85 }\n'
        "  - { metric: pr_auc, task: sentiment, relative_to: baseline, min_delta: -0.02 }\n"
        '  - { metric: ece, task: "*", max: 0.10 }\n'
        "  - { metric: p95_latency_ms, max: 500 }\n"
        "pareto: { x: total_usd, y: pr_auc, task: sentiment }\n"
        "select: knee\n",
        encoding="utf-8",
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    if args.out.exists():
        shutil.rmtree(args.out)
    rng = random.Random(args.seed)
    gen = TextGen(rng)
    ds = build_dataset_fixture(gen, args.out)
    build_lens_fixture(ds, args.out)
    build_raw_fixture(gen, args.out)
    build_probe_fixture(gen, args.out)
    build_gate_fixture(args.out)
    print(f"wrote demo fixtures to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
