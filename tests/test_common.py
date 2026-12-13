"""Shared kernel: metrics, bootstrap, text overlap, determinism helpers."""

from __future__ import annotations

import math
import random

import pytest

from modelgate.common import metrics as M
from modelgate.common.io import now_iso
from modelgate.common.rng import Rng, stable_hash
from modelgate.common.stats import bootstrap_weights, ci95, cohen_kappa, pearson
from modelgate.common.text import char_shingles, jaccard, normalize, similarity_join


def cls(y, pred, probs=None, classes=("neg", "pos"), positive=None):
    golds = [(str(i), classes[t], None) for i, t in enumerate(y)]
    preds = {}
    for i, p in enumerate(pred):
        row = {"prediction": classes[p] if p >= 0 else None}
        if probs is not None:
            row["scores"] = dict(zip(classes, probs[i], strict=True))
        preds[str(i)] = row
    data, missing = M.build_cls_data(golds, preds, classes=list(classes), positive_label=positive)
    assert missing == 0
    return data


def test_accuracy_f1_balanced_accuracy():
    d = cls([0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 0])
    assert M.accuracy(d) == pytest.approx(4 / 6)
    # class neg: tp=1 fp=1 fn=1 -> 0.5 ; class pos: tp=3 fp=1 fn=1 -> 0.75
    assert M.f1_macro(d) == pytest.approx((0.5 + 0.75) / 2)
    assert M.balanced_accuracy(d) == pytest.approx((0.5 + 0.75) / 2)


def test_average_precision_matches_hand_computation():
    # positive class = "pos"; ranking by score: P, N, P, N
    probs = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]
    d = cls([1, 0, 1, 0], [1, 1, 1, 1], probs, positive="pos")
    # recall steps: 0.5 at precision 1.0, 1.0 at precision 2/3
    assert M.pr_auc(d) == pytest.approx(0.5 * 1.0 + 0.5 * (2 / 3))


def test_average_precision_handles_ties_and_weights():
    probs = [[0.5, 0.5]] * 4
    d = cls([1, 0, 1, 0], [1, 1, 1, 1], probs, positive="pos")
    assert M.pr_auc(d) == pytest.approx(0.5)  # all tied -> precision = prevalence
    assert M.pr_auc(d, [2, 0, 1, 1]) == pytest.approx(3 / 4)


def test_minority_class_is_default_positive():
    d = cls([0, 1, 1, 1], [0, 1, 1, 1], [[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.1, 0.9]])
    assert d.classes[d.positive] == "neg"


def test_ece_and_brier():
    perfect = cls([0, 1], [0, 1], [[1.0, 0.0], [0.0, 1.0]])
    assert M.ece(perfect) == pytest.approx(0.0)
    assert M.brier(perfect) == pytest.approx(0.0)
    over = cls([0, 1], [0, 0], [[0.9, 0.1], [0.9, 0.1]])  # 90% confident, 50% right
    assert M.ece(over) == pytest.approx(0.4)
    assert M.brier(over) == pytest.approx(((0.1**2 + 0.1**2) + (0.9**2 + 0.9**2)) / 2)


def test_ordinal_mae_and_qwk():
    classes = ("1", "2", "3", "4", "5")
    perfect = cls([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], classes=classes)
    assert M.qwk(perfect) == pytest.approx(1.0)
    assert M.mae(perfect) == 0
    near = cls([0, 1, 2, 3, 4], [1, 1, 2, 3, 3], classes=classes)
    far = cls([0, 1, 2, 3, 4], [4, 1, 2, 3, 0], classes=classes)
    assert M.qwk(near) > M.qwk(far)
    assert M.mae(near) == pytest.approx(2 / 5)
    assert M.mae(far) == pytest.approx(8 / 5)


def test_abstention_counts_as_wrong_with_uniform_scores():
    golds = [("a", "pos", None), ("b", "neg", None)]
    data, missing = M.build_cls_data(golds, {"a": {"prediction": "pos"}}, classes=["neg", "pos"])
    assert missing == 1
    assert data.pred == [1, -1]
    assert data.probs[1] == [0.5, 0.5]
    assert M.accuracy(data) == 0.5


def test_multilabel_micro_macro_contrast():
    golds = [
        (str(i), labels, None)
        for i, labels in enumerate([["a"], ["a"], ["a"], ["a", "b"], ["a"], ["c"]])
    ]
    preds = {
        str(i): {"prediction": p} for i, p in enumerate([["a"], ["a"], ["a"], ["a"], ["a"], []])
    }
    data, _ = M.build_ml_data(golds, preds)
    assert M.ml_f1_micro(data) > M.ml_f1_macro(data)  # frequent label fine, rare labels fail
    assert M.ml_subset_accuracy(data) == pytest.approx(4 / 6)


def test_bootstrap_ci_contains_point_and_is_deterministic():
    rng = random.Random(0)
    y = [int(rng.random() < 0.3) for _ in range(300)]
    pred = [t if rng.random() < 0.85 else 1 - t for t in y]
    d = cls(y, pred)
    est1 = M.estimate("accuracy", d, n_boot=300, seed=7)
    est2 = M.estimate("accuracy", d, n_boot=300, seed=7)
    assert est1.ci95 == est2.ci95
    lo, hi = est1.ci95
    assert lo < est1.value < hi
    assert 0.05 < hi - lo < 0.12  # ~ 2 * 1.96 * sqrt(.85 * .15 / 300) = 0.08


def test_bootstrap_weights_are_resamples():
    weights = bootstrap_weights(50, 20, 3)
    assert len(weights) == 20 and all(sum(w) == 50 for w in weights)
    assert bootstrap_weights(50, 20, 3) is weights  # cached


def test_paired_delta_identical_models_is_zero():
    d = cls([0, 1, 1, 0, 1], [0, 1, 0, 0, 1])
    delta, ci = M.paired_delta("accuracy", d, d.clone(), n_boot=50)
    assert delta == 0 and ci == (0.0, 0.0)


def test_ci95_ignores_undefined_resamples():
    assert ci95([float("nan")] * 5 + [1.0] * 95) == (1.0, 1.0)
    assert ci95([float("nan")] * 50 + [1.0] * 50) is None


def test_kappa_and_pearson():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


def test_similarity_join_matches_brute_force():
    rng = random.Random(1)
    words = [f"w{i}" for i in range(40)]
    docs = []
    for _ in range(120):
        base = " ".join(rng.choice(words) for _ in range(12))
        docs.append(base)
        if rng.random() < 0.2:
            docs.append(base + " " + rng.choice(words))
    sets = [char_shingles(d) for d in docs]
    got = {(i, j) for i, j, _ in similarity_join(sets, 0.8)}
    want = {
        (i, j)
        for i in range(len(sets))
        for j in range(i + 1, len(sets))
        if jaccard(sets[i], sets[j]) >= 0.8
    }
    assert got == want and want


def test_normalize():
    assert normalize("  Hello,   WORLD!! ") == "hello world"


def test_rng_is_portable_and_stable():
    a, b = Rng(42), Rng(42)
    assert [a.random() for _ in range(5)] == [b.random() for _ in range(5)]
    items = list(range(10))
    Rng(1).shuffle(items)
    assert sorted(items) == list(range(10))
    assert stable_hash("x", 1) == stable_hash("x", 1) != stable_hash("x", 2)
    g = [Rng(5).gauss() for _ in range(1)]
    assert not math.isnan(g[0])


def test_created_at_honours_source_date_epoch():
    assert now_iso() == "2026-01-01T00:00:00Z"
