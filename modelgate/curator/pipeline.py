"""The curation pipeline: load -> dedupe -> PII -> split -> leakage -> manifest.

Order matters and is fixed:
1. dedupe *within* each group (the unpinned pool, and each pinned split separately), so a
   copy of a test example inside the training pool is reported as leakage, not a duplicate;
2. PII scan/redaction on surviving records;
3. split the pool by seed (pinned records keep their split);
4. leakage: held-out examples found again in less held-out splits are removed from the
   lower split.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..artifacts import (
    Checks,
    DatasetManifest,
    DedupeCheck,
    DuplicateExample,
    LabelInfo,
    LeakageCheck,
    LeakageExample,
    PIICheck,
    SourceFile,
    SourceInfo,
)
from ..common.io import now_iso, read_jsonl, relref, sha256_file, sha256_text, write_jsonl
from .dedupe import dedupe
from .leakage import find_leakage
from .pii import scan
from .split import SPLITS, assign_splits

# Files with these stems are frozen splits: their records keep that split.
PINNED_FILE_STEMS = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "eval": "test",
}
MAX_EXAMPLES = 20


@dataclass
class CurateConfig:
    text_field: str = "text"
    label_field: str = "label"
    id_field: str = "id"
    seed: int = 0
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    near_threshold: float = 0.8
    ngram: int = 8
    containment: float = 0.5
    redact: bool = True
    stratify: bool = True
    strata_field: str | None = None
    eval_sets: list[Path] = field(default_factory=list)


@dataclass
class CurateResult:
    manifest: DatasetManifest
    records: list[dict[str, Any]]
    n_raw: int


def load_raw(path: Path, cfg: CurateConfig) -> tuple[list[dict], list[str], list[SourceFile]]:
    """Records, their group ('pool' or a pinned split) and per-file provenance."""
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"no .jsonl files in {path}")
    records, groups, sources = [], [], []
    for f in files:
        pinned = PINNED_FILE_STEMS.get(f.stem.lower())
        rows = read_jsonl(f)
        for k, row in enumerate(rows):
            if cfg.text_field not in row:
                raise ValueError(f"{f}:{k + 1}: missing text field {cfg.text_field!r}")
            row = dict(row)
            row.setdefault(cfg.id_field, f"{f.stem}-{k + 1}")
            row_split = row.get("split") if row.get("split") in SPLITS else None
            records.append(row)
            groups.append(row_split or pinned or "pool")
        sources.append(
            SourceFile(path=f.name, sha256=sha256_file(f), n_records=len(rows), pinned_split=pinned)
        )
    return records, groups, sources


def curate(raw_path: str | Path, out_path: str | Path, cfg: CurateConfig) -> CurateResult:
    raw_path, out_path = Path(raw_path), Path(out_path)
    records, groups, sources = load_raw(raw_path, cfg)
    ids = [str(r[cfg.id_field]) for r in records]
    if len(set(ids)) != len(ids):
        dup = sorted(k for k, v in Counter(ids).items() if v > 1)[:5]
        raise ValueError(f"duplicate record ids (first: {dup}); ids must be unique")
    texts = [str(r[cfg.text_field]) for r in records]

    # 1. dedupe within each group
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    kept: list[int] = []
    exact_pairs: list[tuple[int, int]] = []
    near_pairs: list[tuple[int, int, float]] = []
    for g in sorted(by_group):
        idx = by_group[g]
        res = dedupe([texts[i] for i in idx], cfg.near_threshold)
        kept += [idx[k] for k in res.keep]
        exact_pairs += [(idx[a], idx[b]) for a, b in res.exact]
        near_pairs += [(idx[a], idx[b], s) for a, b, s in res.near]
    kept.sort()

    # 2. PII
    pii_counts: Counter[str] = Counter()
    affected = 0
    for i in kept:
        found = scan(texts[i], redact=cfg.redact)
        pii_counts.update(found.counts)
        if found.found:
            affected += 1
            if cfg.redact:
                texts[i] = found.text
                records[i][cfg.text_field] = found.text

    # 3. split
    split_of = {i: groups[i] for i in kept if groups[i] != "pool"}
    pool = [i for i in kept if groups[i] == "pool"]
    labels = [records[i].get(cfg.label_field) for i in pool]
    for i, s in zip(
        pool,
        assign_splits([ids[i] for i in pool], labels, cfg.ratios, cfg.seed, cfg.stratify),
        strict=True,
    ):
        split_of[i] = s

    # 4. leakage (external eval sets participate as the most held-out split)
    ext_texts = [str(r[cfg.text_field]) for p in cfg.eval_sets for r in read_jsonl(p)]
    ext_ids = [
        str(r.get(cfg.id_field, f"external-{k}"))
        for p in cfg.eval_sets
        for k, r in enumerate(read_jsonl(p))
    ]
    leak = find_leakage(
        [texts[i] for i in kept] + ext_texts,
        [split_of[i] for i in kept] + ["external"] * len(ext_texts),
        n=cfg.ngram,
        threshold=cfg.containment,
    )
    all_ids = [ids[i] for i in kept] + ext_ids
    removed = {kept[k] for k in leak.remove}
    final = [i for i in kept if i not in removed]

    # outputs
    out_rows = []
    for i in final:
        row = dict(records[i])
        row["split"] = split_of[i]
        out_rows.append(row)
    records_path = out_path.parent / "records.jsonl"
    write_jsonl(records_path, out_rows)

    manifest = DatasetManifest(
        created_at=now_iso(),
        source=SourceInfo(
            path=relref(raw_path, out_path.parent),
            sha256=sources[0].sha256
            if len(sources) == 1
            else sha256_text("".join(f"{s.path}:{s.sha256}\n" for s in sources)),
            n_records=len(records),
            files=sources,
        ),
        records_path=records_path.name,
        records_sha256=sha256_file(records_path),
        id_field=cfg.id_field,
        text_field=cfg.text_field,
        splits={s: sum(1 for r in out_rows if r["split"] == s) for s in SPLITS},
        checks=Checks(
            dedupe=DedupeCheck(
                exact_duplicates=len(exact_pairs),
                near_duplicates=len(near_pairs),
                removed=len(exact_pairs) + len(near_pairs),
                near_threshold=cfg.near_threshold,
                examples=_dup_examples(ids, exact_pairs, near_pairs),
            ),
            pii=PIICheck(
                emails=pii_counts["emails"],
                phones=pii_counts["phones"],
                names=pii_counts["names"],
                redacted=cfg.redact,
                records_affected=affected,
            ),
            leakage=LeakageCheck(
                eval_examples_in_train=len(leak.eval_examples),
                method="exact|ngram",
                removed=len(leak.remove),
                by_method=leak.by_method,
                ngram_n=cfg.ngram,
                containment_threshold=cfg.containment,
                examples=[
                    LeakageExample(
                        eval_id=all_ids[h.eval_index],
                        eval_split=h.eval_split,
                        train_id=all_ids[h.lower_index],
                        train_split=h.lower_split,
                        method=h.method,
                        containment=h.containment,
                    )
                    for h in sorted(leak.hits, key=lambda h: all_ids[h.lower_index])
                ][:MAX_EXAMPLES],
            ),
        ),
        labels=_label_info(out_rows, cfg),
        seed=cfg.seed,
        params={
            "ratios": list(cfg.ratios),
            "stratify": cfg.stratify,
            "near_threshold": cfg.near_threshold,
            "shingle_k": 5,
            "ngram": cfg.ngram,
            "containment": cfg.containment,
            "redact": cfg.redact,
            "label_field": cfg.label_field,
            "eval_sets": [Path(p).name for p in cfg.eval_sets],
            "groups": dict(sorted(Counter(groups).items())),
        },
    )
    return CurateResult(manifest, out_rows, len(records))


def _dup_examples(ids, exact_pairs, near_pairs) -> list[DuplicateExample]:
    rows = [
        DuplicateExample(removed_id=ids[a], kept_id=ids[b], kind="exact", similarity=1.0)
        for a, b in exact_pairs
    ]
    rows += [
        DuplicateExample(removed_id=ids[a], kept_id=ids[b], kind="near", similarity=round(s, 4))
        for a, b, s in near_pairs
    ]
    rows.sort(key=lambda d: (d.kind, d.removed_id))
    return rows[:MAX_EXAMPLES]


def _label_info(rows: list[dict], cfg: CurateConfig) -> LabelInfo:
    labelled = [r for r in rows if r.get(cfg.label_field) is not None]
    if not labelled:
        return LabelInfo(field=None)
    counts = Counter(str(r[cfg.label_field]) for r in labelled)
    by_split = {
        s: dict(
            sorted(Counter(str(r[cfg.label_field]) for r in labelled if r["split"] == s).items())
        )
        for s in SPLITS
    }
    strata: dict[str, Any] = {}
    if cfg.strata_field:
        sc = Counter(str(r.get(cfg.strata_field)) for r in rows)
        strata[cfg.strata_field] = {k: round(v / len(rows), 4) for k, v in sorted(sc.items())}
    return LabelInfo(
        field=cfg.label_field,
        distribution={k: round(v / len(labelled), 4) for k, v in sorted(counts.items())},
        counts=dict(sorted(counts.items())),
        by_split=by_split,
        strata=strata,
    )
