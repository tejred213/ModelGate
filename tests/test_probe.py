"""Probe: eval builder, graders, judge calibration, lint, contamination."""

from __future__ import annotations

import json
import random

import pytest
from conftest import EXAMPLES, FAST_BOOT, cli, load, write_jsonl

from modelgate.artifacts import EvalPack, GradedReport, TaskSpec
from modelgate.common.io import read_jsonl
from modelgate.probe import StubJudge, build_evalpack, calibrate, load_judge, load_tasks
from modelgate.probe.contamination import contamination
from modelgate.probe.graders import exact_match
from modelgate.probe.judges import JudgeRequest

VOCAB = [f"{a}{b}" for a in "bcdfghjklmnpqrstvwz" for b in ("ara", "eno", "ilu", "oti")]


def _text(rng: random.Random) -> str:
    return " ".join(rng.choice(VOCAB) for _ in range(14))


def make_dataset(tmp_path, n_test=200, noise=0.0, contaminate=0, seed=0):
    """Tiny synthetic dataset: random-word texts, 25% 'neg'. Returns (dataset.json, truth)."""
    rng = random.Random(seed)
    rows, truth = [], {}
    for i in range(300):
        rows.append(
            {
                "id": f"tr{i}",
                "text": _text(rng),
                "label": rng.choice(["pos", "neg"]),
                "split": "train",
            }
        )
    for i in range(n_test):
        label = "neg" if rng.random() < 0.25 else "pos"
        truth[f"te{i}"] = label
        rows.append({"id": f"te{i}", "text": _text(rng), "label": label, "split": "test"})
    tests = [r for r in rows if r["split"] == "test"]
    for r in tests[: round(noise * n_test)]:
        r["label"] = "pos" if r["label"] == "neg" else "neg"
    for j, r in enumerate(tests[-contaminate:] if contaminate else []):
        rows.append({**r, "id": f"copy{j}", "split": "train", "text": r["text"] + " extra words"})
    write_jsonl(tmp_path / "records.jsonl", rows)
    manifest = {
        "schema_version": "1.0",
        "created_at": "x",
        "records_path": "records.jsonl",
        "source": {"path": "synthetic", "sha256": "-"},
        "splits": {"train": 300 + contaminate, "val": 0, "test": n_test},
        "checks": {
            "dedupe": {"exact_duplicates": 0, "near_duplicates": 0, "removed": 0},
            "pii": {"emails": 0, "phones": 0, "names": 0, "redacted": False},
            "leakage": {"eval_examples_in_train": 0, "removed": 0},
        },
        "labels": {"field": "label"},
    }
    (tmp_path / "dataset.json").write_text(json.dumps(manifest))
    return tmp_path / "dataset.json", truth


def make_candidate(path, truth, accuracy, run_id, seed):
    rng = random.Random(seed)
    rows = []
    for gid, label in truth.items():
        right = rng.random() < accuracy
        pred = label if right else ("pos" if label == "neg" else "neg")
        conf = 0.55 + 0.44 * rng.random()
        other = "pos" if pred == "neg" else "neg"
        rows.append(
            {
                "id": gid,
                "prediction": pred,
                "scores": {pred: conf, other: 1 - conf},
                "run_id": run_id,
            }
        )
    return write_jsonl(path, rows)


def write_task(tmp_path, judge=False, **extra):
    spec = {
        "id": "sentiment",
        "labels": ["neg", "pos"],
        "positive_label": "neg",
        "metrics": ["accuracy", "f1_macro", "pr_auc"],
        **extra,
    }
    if judge:
        spec["graders"] = [{"type": "exact"}, {"type": "llm_judge", "rubric": "r"}]
    path = tmp_path / "tasks" / "sentiment.yaml"
    path.parent.mkdir(exist_ok=True)
    import yaml

    path.write_text(yaml.safe_dump(spec))
    return path.parent


# ---------------------------------------------------------------- lint acceptance


def test_lint_flags_saturated_eval_set(tmp_path):
    ds, truth = make_dataset(tmp_path)
    cands = [make_candidate(tmp_path / f"c{k}.jsonl", truth, 0.99, f"c{k}", k) for k in range(3)]
    pack = build_evalpack(ds, write_task(tmp_path), tmp_path / "e.json", cands, n_boot=100)
    assert [s.task_id for s in pack.lint.saturation] == ["sentiment"]
    assert all(v >= 0.95 for v in pack.lint.saturation[0].values.values())
    assert any(f.startswith("saturation:") for f in pack.lint.flags)


def test_lint_estimates_and_flags_10pct_label_noise(tmp_path):
    ds, truth = make_dataset(tmp_path, noise=0.10)
    cands = [make_candidate(tmp_path / f"c{k}.jsonl", truth, 0.97, f"c{k}", k) for k in range(3)]
    pack = build_evalpack(ds, write_task(tmp_path), tmp_path / "e.json", cands, n_boot=100)
    assert pack.lint.label_noise_method.startswith("candidate_consensus")
    assert 0.07 <= pack.lint.label_noise_est <= 0.14
    assert any(f.startswith("label noise:") for f in pack.lint.flags)
    assert not pack.lint.saturation  # noisy labels cap measured accuracy below 95%


def test_clean_eval_set_is_not_flagged_for_noise_or_saturation(tmp_path):
    ds, truth = make_dataset(tmp_path)
    cands = [make_candidate(tmp_path / f"c{k}.jsonl", truth, 0.85, f"c{k}", k) for k in range(3)]
    pack = build_evalpack(ds, write_task(tmp_path), tmp_path / "e.json", cands, n_boot=100)
    assert pack.lint.label_noise_est < 0.05
    assert not pack.lint.saturation
    assert not any(
        f.startswith(("label noise", "saturation", "contamination", "redundancy"))
        for f in pack.lint.flags
    )


def test_lint_min_n_redundancy_and_ci_width(tmp_path):
    ds, truth = make_dataset(tmp_path, n_test=60)
    records = read_jsonl(tmp_path / "records.jsonl")
    tests = [r for r in records if r["split"] == "test"]
    for r in tests[:6]:  # 6 near-duplicate pairs
        records.append({**r, "id": r["id"] + "-dup", "text": r["text"] + " x"})
    write_jsonl(tmp_path / "records.jsonl", records)
    pack = build_evalpack(ds, write_task(tmp_path), tmp_path / "e.json", n_boot=100)
    scopes = {w.scope for w in pack.lint.min_n_warning}
    assert "task" in scopes and "class:neg" in scopes
    assert pack.lint.redundancy == pytest.approx(6 / 66, abs=1e-3)
    assert pack.lint.ci_width[0].flagged  # n=66 -> CI far wider than 0.10


def test_contamination_lists_offending_examples(tmp_path):
    ds, truth = make_dataset(tmp_path, contaminate=12)
    pack = build_evalpack(ds, write_task(tmp_path), tmp_path / "e.json", n_boot=100)
    assert pack.contamination.n_contaminated == 12
    assert pack.contamination.overlap_ratio == pytest.approx(12 / 200)
    assert {e.train_id for e in pack.contamination.examples} == {f"copy{j}" for j in range(12)}
    assert any(f.startswith("contamination:") for f in pack.lint.flags)


def test_contamination_exact_and_partial():
    train = [
        {"id": "t1", "text": "The quick brown fox jumps over the lazy dog today"},
        {"id": "t2", "text": "completely unrelated sentence about kettles and lamps here"},
    ]
    evals = [
        {"id": "e1", "text": "the QUICK brown fox jumps over the lazy dog today!"},
        {"id": "e2", "text": "nothing in common with anything at all in training data"},
    ]
    c = contamination(evals, train)
    assert c.n_contaminated == 1 and c.examples[0].eval_id == "e1" and c.examples[0].overlap == 1


# ---------------------------------------------------------------- judge calibration


def _sentiment_golds(demo_data):
    records = read_jsonl(demo_data / "dataset/records.jsonl")
    test = [r for r in records if r["split"] == "test"]
    return [(r["id"], r["label"], None) for r in test], {r["id"]: r["text"] for r in test}


def test_calibration_of_unbiased_stub_judge(demo_data):
    golds, inputs = _sentiment_golds(demo_data)
    task = TaskSpec(id="sentiment", labels=["neg", "pos"])
    cal = calibrate(task, golds, inputs, StubJudge(), "rubric", n=60)
    assert cal.n == 60
    assert 0.8 <= cal.agreement <= 0.97  # lexicon judge is good but fooled by sarcasm/negation
    assert cal.cohen_kappa >= 0.6
    assert not cal.bias_checks["position"].flagged
    assert not cal.bias_checks["verbosity"].flagged
    assert not cal.flagged


def test_calibration_detects_position_biased_judge(demo_data):
    """Acceptance: a judge that prefers the first option is caught by the swap test."""
    golds, inputs = _sentiment_golds(demo_data)
    task = TaskSpec(id="sentiment", labels=["neg", "pos"])
    cal = calibrate(task, golds, inputs, StubJudge(position_bias=0.4), "rubric", n=60)
    pos = cal.bias_checks["position"]
    assert pos.flagged and cal.flagged
    assert pos.value > 0.6  # picks the first slot far more than half the time
    assert pos.detail["order_consistency"] < 0.85
    assert any("position bias" in note for note in cal.notes)


def test_calibration_detects_verbosity_biased_judge(demo_data):
    golds, inputs = _sentiment_golds(demo_data)
    task = TaskSpec(id="sentiment", labels=["neg", "pos"])
    cal = calibrate(task, golds, inputs, StubJudge(verbosity_bias=0.6), "rubric", n=60)
    verb = cal.bias_checks["verbosity"]
    assert verb.flagged and verb.value > 0.2
    assert verb.detail["wrong_answer_pass_lift_when_padded"] > 0.3


def test_stub_judge_is_deterministic_and_structured():
    j = StubJudge()
    req = JudgeRequest(
        "id1",
        "r",
        "Great kettle, works perfectly. Highly recommended.",
        candidate="pos",
        labels=["neg", "pos"],
    )
    v1, v2 = j.judge(req), j.judge(req)
    assert v1 == v2 and v1.passed is True and 0.5 <= v1.score <= 1 and v1.rationale
    sarcasm = JudgeRequest(
        "id2", "r", "Not bad at all, the lid surprised me.", candidate="pos", labels=["neg", "pos"]
    )
    assert j.judge(sarcasm).passed is False  # the stub is fallible on purpose


def test_load_judge_by_import_path():
    judge = load_judge("modelgate.probe.judges:StubJudge", {"position_bias": 0.2})
    assert "position_bias=0.2" in judge.name
    with pytest.raises(ValueError):
        load_judge("not-a-spec")


# ---------------------------------------------------------------- graders and grading


def test_exact_grader_normalisation():
    assert exact_match("  POS. ", "pos")
    assert exact_match(["b", "a"], ["a", "b"])
    assert not exact_match(None, "pos")
    assert not exact_match("neg", "pos")


def test_grade_reports_metrics_with_cis_and_judge_agreement(tmp_path):
    ds, truth = make_dataset(tmp_path)
    pack = build_evalpack(ds, write_task(tmp_path, judge=True), tmp_path / "e.json", n_boot=100)
    (tmp_path / "e.json").write_text(pack.model_dump_json())
    preds = make_candidate(tmp_path / "p.jsonl", truth, 0.9, "cand", 1)
    rows = read_jsonl(preds)[:-5]  # 5 missing predictions
    write_jsonl(preds, rows)
    from modelgate.probe import grade

    report = grade(tmp_path / "e.json", preds, tmp_path / "g.json", n_boot=100)
    res = report.results[0]
    assert set(res.metrics) == {"accuracy", "f1_macro", "pr_auc", "judge_pass_rate"} - {"pr_auc"}
    assert "sentiment.pr_auc" in report.unavailable_metrics  # missing preds -> no full scores
    for mv in res.metrics.values():
        assert mv.ci95 and mv.ci95[0] <= mv.value <= mv.ci95[1]
    assert report.missing == {"sentiment": 5}
    assert len(report.examples) == 200 and sum(not e.correct for e in report.examples) >= 5
    assert "sentiment" in report.grader_agreement


def test_task_spec_rejects_typos(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text("id: x\nlabel_feild: label\n")
    with pytest.raises(ValueError, match="invalid task spec"):
        load_tasks(path)


# ---------------------------------------------------------------- CLI on the demo fixture


def test_cli_probe_demo_flags_saturation_noise_contamination(demo_data, tmp_path):
    out = tmp_path / "evalpack.json"
    cands = sorted((demo_data / "probe/candidates").glob("*.jsonl"))
    args = [
        "probe",
        "build",
        demo_data / "probe/dataset.json",
        "--tasks",
        EXAMPLES / "probe_demo/tasks",
        "--out",
        out,
        "--bootstrap",
        FAST_BOOT,
    ]
    for c in cands:
        args += ["--candidates", c]
    res = cli(*args)
    pack = EvalPack.model_validate(load(out))
    assert [s.task_id for s in pack.lint.saturation] == ["category"]
    assert 0.07 <= pack.lint.label_noise_est <= 0.14
    assert pack.contamination.n_contaminated == 30  # exactly the injected copies
    assert pack.judge_calibration.n == 60 and pack.judge_calibration.cohen_kappa > 0.5
    assert "saturation" in res.output and "label noise" in res.output
    first = out.read_bytes()
    cli(*args)
    assert out.read_bytes() == first  # deterministic

    graded = tmp_path / "graded.json"
    res = cli(
        "probe", "grade", out, "--predictions", cands[0], "--out", graded, "--bootstrap", FAST_BOOT
    )
    report = GradedReport.model_validate(load(graded))
    assert report.run_id == "cand-1"
    assert {r.task_id for r in report.results} == {"sentiment", "category"}
    assert "judge_pass_rate" in res.output

    strict = cli(*args, "--strict", expect=1)
    assert strict.exit_code == 1
