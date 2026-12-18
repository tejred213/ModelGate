"""Lens: metric recommender + perturbation analyzer."""

from __future__ import annotations

from collections import Counter

import pytest
from conftest import EXAMPLES, FAST_BOOT, cli, load, write_jsonl

from modelgate.artifacts import MetricsReport, SensitivityReport, TaskSpec
from modelgate.common.evaldata import load_predictions
from modelgate.common.io import read_jsonl
from modelgate.lens import analyze, recommend
from modelgate.lens.perturb import default_perturbations, most_confusable_pair


def _golds(labels, stratum=None):
    return [(f"x{i}", lab, stratum[i] if stratum else None) for i, lab in enumerate(labels)]


def _roles(report: MetricsReport) -> dict[str, str]:
    return {r.metric: r.role for r in report.recommendations}


# ---------------------------------------------------------------- recommender


def test_imbalanced_classification_prefers_pr_auc_and_demotes_accuracy(demo_data):
    task = TaskSpec(id="sentiment", positive_label="neg")
    golds = [(r["id"], r["label"], None) for r in read_jsonl(demo_data / "lens/labels.jsonl")]
    preds = load_predictions(demo_data / "lens/preds.jsonl")
    report = recommend(task, golds, preds, n_boot=200)
    roles = _roles(report)
    assert report.primary == "pr_auc"
    assert roles["accuracy"] == "avoid"
    assert roles["ece"] == "secondary"
    assert "CLS-IMBALANCED" in report.rules_fired
    for rec in report.recommendations:
        assert rec.rationale and rec.pitfall
    pr = next(r for r in report.recommendations if r.metric == "pr_auc")
    assert pr.value is not None and pr.value.ci95[0] <= pr.value.value <= pr.value.ci95[1]
    assert "75%" in pr.rationale or "74%" in pr.rationale or "76%" in pr.rationale


def test_imbalanced_without_scores_falls_back_to_f1():
    task = TaskSpec(id="t")
    labels = ["pos"] * 80 + ["neg"] * 20
    preds = {f"x{i}": {"prediction": lab} for i, lab in enumerate(labels)}
    report = recommend(task, _golds(labels), preds, n_boot=50)
    assert report.primary == "f1_macro"
    assert "pr_auc" not in _roles(report)


def test_balanced_classification_prefers_accuracy():
    report = recommend(TaskSpec(id="t"), _golds(["a", "b"] * 150), None)
    assert report.primary == "accuracy"
    assert "CLS-BALANCED" in report.rules_fired
    assert "SMALL-N" not in report.rules_fired


def test_ordinal_recommends_mae_and_quadratic_kappa():
    task = TaskSpec(id="stars", type="ordinal", labels=["1", "2", "3", "4", "5"])
    report = recommend(task, _golds([str(1 + i % 5) for i in range(250)]), None)
    roles = _roles(report)
    assert report.primary == "qwk" and roles["mae"] == "secondary"
    assert roles["accuracy"] == "avoid"


def test_multilabel_recommends_macro_micro_contrast():
    task = TaskSpec(id="tags", type="multilabel")
    labels = [["a"], ["a", "b"], ["c"], ["a"]] * 60
    report = recommend(task, _golds(labels), None)
    roles = _roles(report)
    assert report.primary == "f1_macro" and roles["f1_micro"] == "secondary"
    micro = next(r for r in report.recommendations if r.metric == "f1_micro")
    assert "macro" in micro.rationale


def test_generation_recommends_exact_plus_judge_with_agreement_caveat():
    report = recommend(TaskSpec(id="qa", type="generation"), _golds(["x"] * 300), None)
    roles = _roles(report)
    assert roles["exact_match"] == "primary" and roles["judge_pass_rate"] == "secondary"
    judge = next(r for r in report.recommendations if r.metric == "judge_pass_rate")
    assert "kappa" in judge.pitfall


def test_small_n_rare_class_and_strata_caveats():
    labels = ["pos"] * 90 + ["neg"] * 10
    strata = ["a"] * 70 + ["b"] * 30
    task = TaskSpec(id="t", stratum_field="cat")
    report = recommend(task, _golds(labels, strata), None)
    assert {"SMALL-N", "RARE-CLASS", "STRATA"} <= set(report.rules_fired)


# ---------------------------------------------------------------- perturbations


def _synthetic_data(n=300, seed=0):
    import random

    from modelgate.common.metrics import build_cls_data

    rng = random.Random(seed)
    golds, preds = [], {}
    for i in range(n):
        lab = "neg" if rng.random() < 0.25 else "pos"
        golds.append((f"e{i}", lab, None))
        conf = 0.6 + 0.39 * rng.random()
        right = rng.random() < conf
        p = lab if right else ("pos" if lab == "neg" else "neg")
        preds[f"e{i}"] = {
            "prediction": p,
            "scores": {p: conf, ("pos" if p == "neg" else "neg"): 1 - conf},
        }
    return build_cls_data(golds, preds, classes=["neg", "pos"])[0]


def test_perturbations_are_deterministic_and_do_what_they_say():
    d = _synthetic_data()
    perts = {p.name: p for p in default_perturbations()}
    a1, n1 = perts["abstain_10"].apply(d, 0)
    a2, _ = perts["abstain_10"].apply(d, 0)
    assert a1.pred == a2.pred and n1 == 30 and a1.pred.count(-1) == 30
    t, _ = perts["temperature_0.5"].apply(d, 0)
    assert t.pred == d.pred and t.probs != d.probs  # argmax preserved, confidence changed
    noisy, k = perts["noise_10"].apply(d, 0)
    assert k == 30 and sum(a != b for a, b in zip(noisy.pred, d.pred, strict=True)) == 30
    assert most_confusable_pair(d) == (0, 1)
    shifted, members = perts["minority_shift"].apply(d, 0)
    assert members == Counter(d.strata)["neg"]
    assert d.probs == _synthetic_data().probs  # original untouched


def test_minority_shift_accuracy_insensitive_pr_auc_sensitive(demo_data):
    """Acceptance: degrading only the smallest stratum barely moves accuracy but
    moves PR-AUC and calibration far outside their sampling noise."""
    task = TaskSpec(id="sentiment", labels=["neg", "pos"], positive_label="neg")
    golds = [(r["id"], r["label"], None) for r in read_jsonl(demo_data / "lens/labels.jsonl")]
    preds = load_predictions(demo_data / "lens/preds.jsonl")
    report = analyze(task, golds, [("prod", "preds.jsonl", preds)], "evalpack.json", n_boot=300)
    cell = {(c.perturbation, c.metric): c for c in report.matrix}
    acc = cell[("minority_shift", "accuracy")]
    pr = cell[("minority_shift", "pr_auc")]
    ece = cell[("minority_shift", "ece")]
    assert not acc.detectable and acc.snr < 1.0 and abs(acc.delta) < 0.03
    assert pr.detectable and pr.snr >= 2.0 and pr.delta < -0.1
    assert ece.detectable and ece.delta > 0
    assert pr.delta_ci95[1] < 0  # paired CI of the PR-AUC drop excludes zero
    assert report.conclusion[0].startswith("Under minority_shift, accuracy moved")
    # Calibration shift: accuracy and PR-AUC exactly unchanged, ECE moves.
    t = ("temperature_2", "accuracy"), ("temperature_2", "pr_auc"), ("temperature_2", "ece")
    assert cell[t[0]].delta == 0 and cell[t[1]].delta == 0 and cell[t[2]].detectable


def test_every_metric_has_a_bootstrap_ci(demo_data):
    task = TaskSpec(id="sentiment", positive_label="neg")
    golds = [(r["id"], r["label"], None) for r in read_jsonl(demo_data / "lens/labels.jsonl")]
    preds = load_predictions(demo_data / "lens/preds.jsonl")
    report = analyze(task, golds, [("p", "p.jsonl", preds)], "e.json", n_boot=100)
    for name, mv in report.base_metrics.items():
        assert mv.ci95 is not None, name
        assert mv.ci95[0] <= mv.value <= mv.ci95[1]
    for cell in report.matrix:
        assert cell.delta_ci95 is not None
    for res in report.candidates[0].results[0].metrics.values():
        assert res.ci95 is not None


def test_analyze_rejects_generation_tasks():
    with pytest.raises(ValueError, match="classification"):
        analyze(TaskSpec(id="g", type="generation"), [("a", "x", None)], [("r", "p", {})], "e")


def test_candidate_comparison_separability(demo_data):
    """A clearly worse candidate is separable on PR-AUC; identical ones are not."""
    task = TaskSpec(id="sentiment", positive_label="neg")
    golds = [(r["id"], r["label"], None) for r in read_jsonl(demo_data / "lens/labels.jsonl")]
    good = load_predictions(demo_data / "lens/preds.jsonl")
    bad = {}
    for k, p in good.items():
        gold = next(g[1] for g in golds if g[0] == k)
        if gold == "neg":
            bad[k] = p.model_copy(
                update={"scores": {"neg": 0.45, "pos": 0.55}, "prediction": "pos"}
            )
        else:
            bad[k] = p
    report = analyze(
        task, golds, [("good", "g", good), ("same", "s", good), ("bad", "b", bad)], "e", n_boot=100
    )
    comp = {(c.a, c.b, c.metric): c for c in report.comparisons}
    assert not comp[("good", "same", "pr_auc")].separable
    assert comp[("good", "bad", "pr_auc")].separable
    assert any(line.startswith("Candidate pairs separated") for line in report.conclusion)


# ---------------------------------------------------------------- CLI


def test_cli_recommend_and_analyze(demo_data, tmp_path):
    out = tmp_path / "metrics.json"
    res = cli(
        "lens",
        "recommend",
        "--task",
        EXAMPLES / "tasks/sentiment.yaml",
        "--sample",
        demo_data / "lens/preds.jsonl",
        "--labels",
        demo_data / "lens/labels.jsonl",
        "--out",
        out,
        "--bootstrap",
        FAST_BOOT,
    )
    report = MetricsReport.model_validate(load(out))
    assert report.primary == "pr_auc"
    assert "primary metric: pr_auc" in res.output

    sens = tmp_path / "sensitivity.json"
    res = cli(
        "lens",
        "analyze",
        demo_data / "lens/evalpack.json",
        "--predictions",
        demo_data / "lens/preds.jsonl",
        "--out",
        sens,
        "--bootstrap",
        FAST_BOOT,
    )
    report = SensitivityReport.model_validate(load(sens))
    assert report.n == 400 and report.reference_run == "prod-model"
    assert "Accuracy is blind to this regression" in res.output
    first = sens.read_bytes()
    cli(
        "lens",
        "analyze",
        demo_data / "lens/evalpack.json",
        "--predictions",
        demo_data / "lens/preds.jsonl",
        "--out",
        sens,
        "--bootstrap",
        FAST_BOOT,
    )
    assert sens.read_bytes() == first  # byte-identical rerun


def test_cli_analyze_accepts_task_yaml_plus_labels(demo_data, tmp_path):
    sens = tmp_path / "s.json"
    cli(
        "lens",
        "analyze",
        _task_yaml(tmp_path),
        "--labels",
        demo_data / "lens/labels.jsonl",
        "-p",
        demo_data / "lens/preds.jsonl",
        "--out",
        sens,
        "--bootstrap",
        "50",
    )
    assert SensitivityReport.model_validate(load(sens)).n == 400


def _task_yaml(tmp_path):
    path = tmp_path / "task.yaml"
    path.write_text(
        "id: sentiment\ntype: classification\nlabel_field: label\nlabels: [neg, pos]\n"
        "positive_label: neg\nmetrics: [accuracy, pr_auc, ece]\n"
    )
    return path


def test_predictions_for_other_tasks_are_ignored(tmp_path):
    path = write_jsonl(
        tmp_path / "p.jsonl",
        [
            {"id": "a", "task_id": "t1", "prediction": "x"},
            {"id": "a", "task_id": "t2", "prediction": "y"},
            {"id": "b", "prediction": "z"},
        ],
    )
    preds = load_predictions(path, "t1")
    assert preds["a"].prediction == "x" and preds["b"].prediction == "z"


def test_headline_ignores_metrics_that_improve():
    """On a degenerate model (never predicts the minority class), compressing minority scores
    toward chance can *raise* PR-AUC; that must not be reported as catching a regression."""
    from modelgate.artifacts import SensitivityCell
    from modelgate.lens.analyze import _worse

    assert _worse("pr_auc", -0.1) and not _worse("pr_auc", +0.5)
    assert _worse("ece", +0.05) and not _worse("ece", -0.05)
    golds, preds = [], {}
    for i in range(300):
        lab = "neg" if i % 4 == 0 else "pos"
        golds.append((f"d{i}", lab, None))
        preds[f"d{i}"] = {"prediction": "pos", "scores": {"neg": 0.3, "pos": 0.7}}
    task = TaskSpec(id="t", labels=["neg", "pos"], positive_label="neg")
    report = analyze(task, golds, [("deg", "p", preds)], "e", n_boot=100)
    cell = {(c.perturbation, c.metric): c for c in report.matrix}
    shift = cell[("minority_shift", "pr_auc")]
    assert isinstance(shift, SensitivityCell) and shift.delta > 0  # PR-AUC improved here
    headline = [line for line in report.conclusion if line.startswith("Under minority_shift")]
    assert not any("pr_auc moved" in line for line in headline)  # improvement is not a catch
    ece = cell[("minority_shift", "ece")]
    if headline:  # ECE genuinely got worse on this model, so citing it is correct
        assert ece.delta > 0 and "ece moved" in headline[0]
