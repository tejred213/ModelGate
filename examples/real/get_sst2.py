#!/usr/bin/env python3
"""Download SST-2 (binary sentiment) and write it in ModelGate's raw format.

    uv pip install datasets          # one-off; not a ModelGate dependency
    python examples/real/get_sst2.py --out data/raw --train 3000

Writes OUT/reviews.jsonl (a seeded sample of the training set) and OUT/test.jsonl (SST-2's
labelled dev set, which Curator pins as the frozen test split). Labels are "neg"/"pos", the
format examples/tasks/sentiment.yaml expects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--train", type=int, default=3000, help="training rows to sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("needs the `datasets` package: uv pip install datasets") from exc

    ds = load_dataset("stanfordnlp/sst2")
    names = {0: "neg", 1: "pos"}
    args.out.mkdir(parents=True, exist_ok=True)

    def dump(rows, path: Path, prefix: str) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                row = {
                    "id": f"{prefix}-{r['idx']}",
                    "text": r["sentence"].strip(),
                    "label": names[r["label"]],
                }
                fh.write(json.dumps(row) + "\n")

    train = ds["train"].shuffle(seed=args.seed).select(range(min(args.train, len(ds["train"]))))
    dump(train, args.out / "reviews.jsonl", "train")
    dump(ds["validation"], args.out / "test.jsonl", "dev")
    print(f"wrote {len(train)} training rows and {len(ds['validation'])} test rows to {args.out}")


if __name__ == "__main__":
    main()
