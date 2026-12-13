"""Curator: dedupe, PII, splits, leakage - and exact agreement with injected ground truth."""

from __future__ import annotations

import os
import re
from collections import Counter

import pytest
from conftest import cli, load, write_jsonl

from modelgate.artifacts import DatasetManifest
from modelgate.common.io import read_jsonl
from modelgate.common.text import word_ngrams
from modelgate.curator import CurateConfig, assign_splits, curate, dedupe, find_leakage, scan


def test_demo_counts_match_injected_ground_truth(demo_data, tmp_path):
    """Acceptance: duplicate, PII and leakage counts equal what sample_data.py injected."""
    truth = load(demo_data / "raw/ground_truth.json")
    cfg = CurateConfig(ratios=(0.9, 0.1, 0.0))
    result = curate(demo_data / "raw", tmp_path / "dataset.json", cfg)
    c = result.manifest.checks
    assert c.dedupe.exact_duplicates == truth["exact_duplicates"]
    assert c.dedupe.near_duplicates == truth["near_duplicates"]
    assert c.dedupe.removed == truth["exact_duplicates"] + truth["near_duplicates"]
    assert {"emails": c.pii.emails, "phones": c.pii.phones, "names": c.pii.names} == truth["pii"]
    assert c.leakage.eval_examples_in_train == truth["leakage"]
    assert c.leakage.removed == truth["leakage"]
    assert c.leakage.by_method == truth["leakage_by_method"]
    expected_left = (
        truth["pool_records"] + truth["test_records"] - c.dedupe.removed - c.leakage.removed
    )
    assert len(result.records) == expected_left

    # every removed duplicate pairs an injected copy with its source (either order: shuffled)
    def base(rid):
        return rid.removesuffix("-dup").removesuffix("-near")

    for d in c.dedupe.examples:
        assert base(d.removed_id) == base(d.kept_id), d
        assert (base(d.removed_id) == d.removed_id) != (base(d.kept_id) == d.kept_id), d
    assert all(e.train_id.startswith("leak-") for e in c.leakage.examples)


def test_cli_expect_flag_and_byte_identical_rerun(demo_data, tmp_path):
    out = tmp_path / "dataset.json"
    args = [
        "curate",
        demo_data / "raw",
        "--out",
        out,
        "--ratios",
        "0.9,0.1,0",
        "--expect",
        demo_data / "raw/ground_truth.json",
    ]
    res = cli(*args)
    assert "all expected counts match" in res.output
    m = DatasetManifest.model_validate(load(out))
    truth = load(demo_data / "raw/ground_truth.json")
    assert m.splits["test"] == truth["test_records"]
    assert m.splits["train"] + m.splits["val"] == 1100  # pool after removing injected copies
    first = (out.read_bytes(), (tmp_path / "records.jsonl").read_bytes())
    cli(*args)
    assert (out.read_bytes(), (tmp_path / "records.jsonl").read_bytes()) == first

    bad = tmp_path / "wrong.json"
    bad.write_text('{"exact_duplicates": 99}')
    res = cli(
        "curate",
        demo_data / "raw",
        "--out",
        tmp_path / "x/dataset.json",
        "--ratios",
        "0.9,0.1,0",
        "--expect",
        bad,
        expect=1,
    )
    assert "MISMATCH" in res.output


def test_records_are_redacted_and_leak_free(demo_data, tmp_path):
    result = curate(demo_data / "raw", tmp_path / "d.json", CurateConfig(ratios=(0.9, 0.1, 0)))
    text = (tmp_path / "records.jsonl").read_text()
    assert "@example.com" not in text and "[EMAIL]" in text and "[PHONE]" in text
    assert not re.search(r"\(\d{3}\) \d{3}-\d{4}", text)
    rows = result.records
    test_grams = [word_ngrams(r["text"]) for r in rows if r["split"] == "test"]
    lower = [word_ngrams(r["text"]) for r in rows if r["split"] != "test"]
    worst = max(len(t & g) / len(t) for t in test_grams for g in lower if t & g) if lower else 0
    assert worst < 0.5  # nothing above the leakage threshold survives


def test_no_redact_still_counts(demo_data, tmp_path):
    result = curate(
        demo_data / "raw", tmp_path / "d.json", CurateConfig(ratios=(0.9, 0.1, 0), redact=False)
    )
    assert result.manifest.checks.pii.redacted is False
    assert result.manifest.checks.pii.emails == 6
    assert "@example.com" in (tmp_path / "records.jsonl").read_text()


@pytest.mark.parametrize(
    "text,emails,phones,names",
    [
        ("write to jane.doe+x@mail.example.co.uk today", 1, 0, 0),
        ("call (415) 555-0132 or 415.555.0199 or +1 415 555 0100", 0, 3, 0),
        ("order 48213 cost 149 dollars on day 12", 0, 0, 0),
        ("Signed, Maria Lopez. Bought it in May. Will Smith?", 0, 0, 1),
        ("mail 4155550132@example.com", 1, 0, 0),  # digits inside an email are not a phone
    ],
)
def test_pii_detection(text, emails, phones, names):
    found = scan(text)
    assert found.counts == {"emails": emails, "phones": phones, "names": names}
    if emails or phones or names:
        assert "[" in found.text


def test_dedupe_exact_and_near_first_occurrence_wins():
    base = (
        "The blender broke within three days and support never replied to my emails. "
        "Ordered the grey version and paid 89 dollars during a sale in March."
    )
    texts = [base, base.upper() + "!!", base.replace("support", "support really"), "unrelated " * 8]
    res = dedupe(texts, threshold=0.8)
    assert res.keep == [0, 3]
    assert res.exact == [(1, 0)]
    assert [(a, b) for a, b, _ in res.near] == [(2, 0)]


def test_split_is_stratified_seeded_and_order_independent():
    ids = [f"r{i}" for i in range(1000)]
    labels = ["neg" if i % 4 == 0 else "pos" for i in range(1000)]
    splits = assign_splits(ids, labels, (0.8, 0.1, 0.1), seed=3)
    counts = Counter(splits)
    assert counts == {"train": 800, "val": 100, "test": 100}
    for s in ("train", "val", "test"):
        share = sum(1 for sp, lab in zip(splits, labels, strict=True) if sp == s and lab == "neg")
        assert share / counts[s] == pytest.approx(0.25, abs=0.01)
    rev = assign_splits(ids[::-1], labels[::-1], (0.8, 0.1, 0.1), seed=3)
    assert rev[::-1] == splits  # same id -> same split regardless of order
    assert assign_splits(ids, labels, (0.8, 0.1, 0.1), seed=4) != splits


def test_leakage_keeps_held_out_copy_and_reports_method():
    test_text = "the kettle lid cracked on day four and the handle wobbles when you pour water"
    texts = [
        test_text,
        test_text.upper(),
        test_text + " also shipped late from Reno",
        "completely different review about a yoga mat with a sturdy grip and nice color",
    ]
    splits = ["test", "train", "val", "train"]
    res = find_leakage(texts, splits)
    assert res.remove == {1, 2}
    assert res.eval_examples == {0}
    assert res.by_method == {"exact": 1}
    assert {h.method for h in res.hits} == {"exact", "ngram"}


def test_external_eval_set_removed_from_train(tmp_path):
    rows = [
        {
            "id": f"r{i}",
            "text": f"unique review number {i} " + "word " * (i % 7) + f"tail{i}",
            "label": "pos",
        }
        for i in range(40)
    ]
    bench = [{"id": "b1", "text": rows[5]["text"]}]
    write_jsonl(tmp_path / "raw/data.jsonl", rows)
    write_jsonl(tmp_path / "bench.jsonl", bench)
    result = curate(
        tmp_path / "raw",
        tmp_path / "out/d.json",
        CurateConfig(ratios=(1, 0, 0), eval_sets=[tmp_path / "bench.jsonl"]),
    )
    assert result.manifest.checks.leakage.eval_examples_in_train == 1
    assert "r5" not in {r["id"] for r in result.records}


def test_duplicate_ids_are_rejected(tmp_path):
    write_jsonl(tmp_path / "a.jsonl", [{"id": "x", "text": "a"}, {"id": "x", "text": "b"}])
    with pytest.raises(ValueError, match="duplicate record ids"):
        curate(tmp_path / "a.jsonl", tmp_path / "d.json", CurateConfig())


def test_manifest_refs_are_relative(demo_data, tmp_path):
    out = tmp_path / "nested/dataset.json"
    curate(demo_data / "raw", out, CurateConfig(ratios=(0.9, 0.1, 0)))
    m = DatasetManifest.model_validate_json(out.read_text()) if out.exists() else None
    assert m is None or not os.path.isabs(m.records_path)


def test_records_keep_original_fields(demo_data, tmp_path):
    result = curate(demo_data / "raw", tmp_path / "d.json", CurateConfig(ratios=(0.9, 0.1, 0)))
    row = result.records[0]
    assert {"id", "text", "label", "category", "split"} <= set(row)
    assert read_jsonl(tmp_path / "records.jsonl")[0] == row
