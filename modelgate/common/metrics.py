"""Evaluation metrics over weighted examples, plus builders from labels + predictions.

Every metric takes an optional integer weight vector ``w`` (bootstrap multiplicities).
``w=None`` means "each example once". Expensive orderings (for PR-AUC) are computed once per
dataset and cached, so each bootstrap resample costs O(n) rather than O(n log n).

Conventions (documented in DECISIONS.md):
* An abstention / missing / unparseable prediction is ``pred = -1``: it counts as wrong,
  and its probability vector is uniform.
* ``pr_auc`` is average precision (step-wise, no interpolation) of ``positive`` if set,
  otherwise the macro average over classes.
* ``ece`` uses top-label confidence with 10 equal-width bins.
* ``brier`` is the multi-class Brier score: mean over examples of sum_k (p_k - y_k)^2.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .io import rnd
from .stats import DEFAULT_BOOTSTRAP, bootstrap_weights, ci95

Weights = Sequence[int] | None
NAN = float("nan")


def norm_label(value: object) -> str:
    return str(value).strip().lower()


# --------------------------------------------------------------------------- containers


@dataclass
class ClsData:
    """Single-label classification (also used for ordinal tasks)."""

    classes: list[str]
    ids: list[str]
    y: list[int]
    pred: list[int]
    probs: list[list[float]]
    has_scores: bool
    strata: list[str]
    positive: int | None = None
    ordinal: bool = False
    cache: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def n(self) -> int:
        return len(self.y)

    def clone(self) -> ClsData:
        return ClsData(
            classes=list(self.classes),
            ids=list(self.ids),
            y=list(self.y),
            pred=list(self.pred),
            probs=[list(p) for p in self.probs],
            has_scores=self.has_scores,
            strata=list(self.strata),
            positive=self.positive,
            ordinal=self.ordinal,
        )


@dataclass
class MLData:
    """Multi-label classification."""

    labels: list[str]
    ids: list[str]
    y: list[frozenset[int]]
    pred: list[frozenset[int]]
    strata: list[str]
    cache: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def n(self) -> int:
        return len(self.y)


@dataclass
class GenData:
    """Free-form generation: per-example exact-match and (optional) judge verdicts."""

    ids: list[str]
    exact: list[int]
    judge: list[int] | None
    strata: list[str]
    cache: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def n(self) -> int:
        return len(self.ids)


EvalData = ClsData | MLData | GenData


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


def build_cls_data(
    golds: Sequence[tuple[str, str, str | None]],
    preds: Mapping[str, Any],
    classes: Sequence[str] | None = None,
    positive_label: str | None = None,
    ordinal: bool = False,
) -> tuple[ClsData, int]:
    """Align gold ``(id, label, stratum)`` triples with predictions keyed by id.

    Returns the data and the number of gold examples with no prediction.
    """
    gold_labels = [str(g[1]) for g in golds]
    class_list = list(classes) if classes else sorted(set(gold_labels))
    index = {norm_label(c): i for i, c in enumerate(class_list)}
    unknown = sorted({lab for lab in gold_labels if norm_label(lab) not in index})
    if unknown:
        raise ValueError(f"gold labels not in the task's label set {class_list}: {unknown}")
    k = len(class_list)
    uniform = [1.0 / k] * k
    ids, y, pred, probs, strata = [], [], [], [], []
    has_scores = True
    missing = 0
    for gid, label, stratum in golds:
        ids.append(str(gid))
        y.append(index[norm_label(label)])
        strata.append(str(stratum) if stratum is not None else str(label))
        p = preds.get(str(gid))
        if p is None:
            missing += 1
            has_scores = False
            pred.append(-1)
            probs.append(list(uniform))
            continue
        scores = _get(p, "scores")
        vec: list[float] | None = None
        if scores:
            lowered = {norm_label(key): float(val) for key, val in scores.items()}
            raw = [max(lowered.get(norm_label(c), 0.0), 0.0) for c in class_list]
            total = sum(raw)
            vec = [v / total for v in raw] if total > 0 else list(uniform)
        else:
            has_scores = False
        label_pred = _get(p, "prediction")
        if label_pred is None:
            pi = max(range(k), key=lambda j: (vec[j], -j)) if vec else -1
        else:
            pi = index.get(norm_label(label_pred), -1)
        if vec is None:
            vec = [1.0 if j == pi else 0.0 for j in range(k)] if pi >= 0 else list(uniform)
        pred.append(pi)
        probs.append(vec)
    positive = None
    if positive_label is not None:
        if norm_label(positive_label) not in index:
            raise ValueError(f"positive_label {positive_label!r} not in {class_list}")
        positive = index[norm_label(positive_label)]
    elif k == 2:
        counts = [y.count(0), y.count(1)]
        positive = 0 if counts[0] < counts[1] else 1  # minority class; tie -> class 1
    data = ClsData(class_list, ids, y, pred, probs, has_scores, strata, positive, ordinal)
    return data, missing


def _as_label_set(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        sep = "|" if "|" in value else ","
        return [v.strip() for v in value.split(sep) if v.strip()]
    return [str(v) for v in value]


def build_ml_data(
    golds: Sequence[tuple[str, Any, str | None]],
    preds: Mapping[str, Any],
    labels: Sequence[str] | None = None,
) -> tuple[MLData, int]:
    gold_sets = [_as_label_set(g[1]) for g in golds]
    label_list = list(labels) if labels else sorted({lab for s in gold_sets for lab in s})
    index = {norm_label(c): i for i, c in enumerate(label_list)}
    ids, y, pred, strata = [], [], [], []
    missing = 0
    for (gid, _, stratum), gold in zip(golds, gold_sets, strict=True):
        ids.append(str(gid))
        y.append(frozenset(index[norm_label(g)] for g in gold if norm_label(g) in index))
        strata.append(str(stratum) if stratum is not None else "all")
        p = preds.get(str(gid))
        if p is None:
            missing += 1
            pred.append(frozenset())
            continue
        predicted = _as_label_set(_get(p, "prediction"))
        pred.append(frozenset(index[norm_label(v)] for v in predicted if norm_label(v) in index))
    return MLData(label_list, ids, y, pred, strata), missing


def build_gen_data(
    golds: Sequence[tuple[str, Any, str | None]],
    preds: Mapping[str, Any],
    judge: Mapping[str, bool] | None = None,
) -> tuple[GenData, int]:
    ids, exact, verdicts, strata = [], [], [], []
    missing = 0
    for gid, ref, stratum in golds:
        ids.append(str(gid))
        strata.append(str(stratum) if stratum is not None else "all")
        p = preds.get(str(gid))
        if p is None:
            missing += 1
            exact.append(0)
            verdicts.append(0)
            continue
        out = _get(p, "prediction")
        exact.append(int(out is not None and normalize_answer(out) == normalize_answer(ref)))
        verdicts.append(int(bool(judge.get(str(gid), False))) if judge is not None else 0)
    return GenData(ids, exact, verdicts if judge is not None else None, strata), missing


def normalize_answer(value: Any) -> str:
    """Normalised string form used by the exact grader (case, whitespace, punctuation)."""
    from .text import normalize  # local import keeps this module import-light

    if isinstance(value, list | tuple):
        return "|".join(sorted(normalize(str(v)) for v in value))
    return normalize(str(value))


# --------------------------------------------------------------------------- cls metrics


def _ones(d: Any) -> Sequence[int]:
    if "ones" not in d.cache:
        d.cache["ones"] = (1,) * d.n
    return d.cache["ones"]


def _correct(d: ClsData) -> list[int]:
    if "correct" not in d.cache:
        d.cache["correct"] = [int(p == t) for p, t in zip(d.pred, d.y, strict=True)]
    return d.cache["correct"]


def accuracy(d: ClsData, w: Weights = None) -> float:
    w = w or _ones(d)
    total = sum(w)
    return sum(wi * c for wi, c in zip(w, _correct(d), strict=True)) / total if total else NAN


def _confusion_counts(d: ClsData, w: Sequence[int]) -> tuple[list[int], list[int], list[int]]:
    k = len(d.classes)
    tp, fp, fn = [0] * k, [0] * k, [0] * k
    for wi, t, p in zip(w, d.y, d.pred, strict=True):
        if not wi:
            continue
        if p == t:
            tp[t] += wi
        else:
            fn[t] += wi
            if p >= 0:
                fp[p] += wi
    return tp, fp, fn


def f1_macro(d: ClsData, w: Weights = None) -> float:
    tp, fp, fn = _confusion_counts(d, w or _ones(d))
    scores = [2 * a / (2 * a + b + c) for a, b, c in zip(tp, fp, fn, strict=True) if 2 * a + b + c]
    return sum(scores) / len(scores) if scores else NAN


def balanced_accuracy(d: ClsData, w: Weights = None) -> float:
    tp, _, fn = _confusion_counts(d, w or _ones(d))
    recalls = [a / (a + c) for a, c in zip(tp, fn, strict=True) if a + c]
    return sum(recalls) / len(recalls) if recalls else NAN


def _ap_groups(d: ClsData, k: int) -> list[list[int]]:
    key = ("ap_groups", k)
    if key not in d.cache:
        order = sorted(range(d.n), key=lambda i: (-d.probs[i][k], i))
        groups: list[list[int]] = []
        prev = None
        for i in order:
            score = d.probs[i][k]
            if prev is None or score != prev:
                groups.append([])
            groups[-1].append(i)
            prev = score
        d.cache[key] = groups
    return d.cache[key]


def average_precision(d: ClsData, k: int, w: Weights = None) -> float:
    w = w or _ones(d)
    y = d.y
    total_pos = sum(wi for wi, t in zip(w, y, strict=True) if t == k)
    if total_pos == 0:
        return NAN
    tp = fp = 0
    ap = prev_recall = 0.0
    for group in _ap_groups(d, k):
        for i in group:
            wi = w[i]
            if wi:
                if y[i] == k:
                    tp += wi
                else:
                    fp += wi
        if tp == 0:
            continue
        recall = tp / total_pos
        if recall > prev_recall:
            ap += (recall - prev_recall) * tp / (tp + fp)
            prev_recall = recall
    return ap


def pr_auc(d: ClsData, w: Weights = None) -> float:
    if d.positive is not None:
        return average_precision(d, d.positive, w)
    values = [average_precision(d, k, w) for k in range(len(d.classes))]
    values = [v for v in values if v == v]
    return sum(values) / len(values) if values else NAN


def _calib_cache(d: ClsData) -> tuple[list[float], list[int], list[float]]:
    if "calib" not in d.cache:
        conf = [max(p) for p in d.probs]
        bins = [min(int(c * 10), 9) for c in conf]
        brier = [
            sum((pk - (1.0 if k == t else 0.0)) ** 2 for k, pk in enumerate(p))
            for p, t in zip(d.probs, d.y, strict=True)
        ]
        d.cache["calib"] = (conf, bins, brier)
    return d.cache["calib"]


def ece(d: ClsData, w: Weights = None) -> float:
    w = w or _ones(d)
    conf, bins, _ = _calib_cache(d)
    correct = _correct(d)
    cnt = [0] * 10
    conf_sum = [0.0] * 10
    corr_sum = [0.0] * 10
    for wi, c, b, ok in zip(w, conf, bins, correct, strict=True):
        if wi:
            cnt[b] += wi
            conf_sum[b] += wi * c
            corr_sum[b] += wi * ok
    total = sum(cnt)
    if not total:
        return NAN
    return sum(abs(corr_sum[b] - conf_sum[b]) for b in range(10)) / total


def brier(d: ClsData, w: Weights = None) -> float:
    w = w or _ones(d)
    _, _, per_example = _calib_cache(d)
    total = sum(w)
    return sum(wi * b for wi, b in zip(w, per_example, strict=True)) / total if total else NAN


def _ordinal_pred(d: ClsData) -> list[int]:
    """Abstentions are scored as the class farthest from the truth (worst case)."""
    if "ord_pred" not in d.cache:
        top = len(d.classes) - 1
        d.cache["ord_pred"] = [
            p if p >= 0 else (top if t < top / 2 else 0) for p, t in zip(d.pred, d.y, strict=True)
        ]
    return d.cache["ord_pred"]


def mae(d: ClsData, w: Weights = None) -> float:
    w = w or _ones(d)
    total = sum(w)
    pred = _ordinal_pred(d)
    err = sum(wi * abs(p - t) for wi, p, t in zip(w, pred, d.y, strict=True))
    return err / total if total else NAN


def qwk(d: ClsData, w: Weights = None) -> float:
    """Quadratic weighted Cohen's kappa between gold and predicted ordinal classes."""
    w = w or _ones(d)
    k = len(d.classes)
    if k < 2:
        return NAN
    obs = [[0.0] * k for _ in range(k)]
    for wi, t, p in zip(w, d.y, _ordinal_pred(d), strict=True):
        if wi:
            obs[t][p] += wi
    total = sum(map(sum, obs))
    if not total:
        return NAN
    rows = [sum(r) for r in obs]
    cols = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            weight = (i - j) ** 2 / (k - 1) ** 2
            num += weight * obs[i][j]
            den += weight * rows[i] * cols[j] / total
    return 1.0 - num / den if den else NAN


# --------------------------------------------------------------------------- ml / gen metrics


def _ml_counts(d: MLData, w: Sequence[int]) -> tuple[list[int], list[int], list[int]]:
    k = len(d.labels)
    tp, fp, fn = [0] * k, [0] * k, [0] * k
    for wi, gold, pred in zip(w, d.y, d.pred, strict=True):
        if not wi:
            continue
        for j in gold & pred:
            tp[j] += wi
        for j in pred - gold:
            fp[j] += wi
        for j in gold - pred:
            fn[j] += wi
    return tp, fp, fn


def ml_f1_micro(d: MLData, w: Weights = None) -> float:
    tp, fp, fn = _ml_counts(d, w or _ones(d))
    a, b, c = sum(tp), sum(fp), sum(fn)
    return 2 * a / (2 * a + b + c) if (2 * a + b + c) else NAN


def ml_f1_macro(d: MLData, w: Weights = None) -> float:
    tp, fp, fn = _ml_counts(d, w or _ones(d))
    scores = [2 * a / (2 * a + b + c) for a, b, c in zip(tp, fp, fn, strict=True) if 2 * a + b + c]
    return sum(scores) / len(scores) if scores else NAN


def ml_per_label_f1(d: MLData, w: Weights = None) -> dict[str, float]:
    tp, fp, fn = _ml_counts(d, w or _ones(d))
    out = {}
    for j, label in enumerate(d.labels):
        denom = 2 * tp[j] + fp[j] + fn[j]
        out[label] = 2 * tp[j] / denom if denom else NAN
    return out


def ml_subset_accuracy(d: MLData, w: Weights = None) -> float:
    w = w or _ones(d)
    total = sum(w)
    hits = sum(wi for wi, a, b in zip(w, d.y, d.pred, strict=True) if a == b)
    return hits / total if total else NAN


def gen_exact_match(d: GenData, w: Weights = None) -> float:
    w = w or _ones(d)
    total = sum(w)
    return sum(wi * e for wi, e in zip(w, d.exact, strict=True)) / total if total else NAN


def gen_judge_pass_rate(d: GenData, w: Weights = None) -> float:
    if d.judge is None:
        return NAN
    w = w or _ones(d)
    total = sum(w)
    return sum(wi * j for wi, j in zip(w, d.judge, strict=True)) / total if total else NAN


# --------------------------------------------------------------------------- registry


@dataclass(frozen=True)
class MetricDef:
    name: str
    kind: str  # "cls", "ml" or "gen"
    fn: Callable[..., float]
    higher_is_better: bool = True
    needs_scores: bool = False
    description: str = ""


_DEFS = [
    MetricDef("accuracy", "cls", accuracy, description="fraction of exact label matches"),
    MetricDef("balanced_accuracy", "cls", balanced_accuracy, description="mean per-class recall"),
    MetricDef("f1_macro", "cls", f1_macro, description="unweighted mean of per-class F1"),
    MetricDef("pr_auc", "cls", pr_auc, needs_scores=True, description="average precision"),
    MetricDef("ece", "cls", ece, False, True, "expected calibration error, 10 bins"),
    MetricDef("brier", "cls", brier, False, True, "multi-class Brier score"),
    MetricDef("mae", "cls", mae, False, description="mean absolute ordinal error"),
    MetricDef("qwk", "cls", qwk, description="quadratic weighted kappa"),
    MetricDef("f1_micro", "ml", ml_f1_micro, description="micro-averaged F1 over labels"),
    MetricDef("f1_macro", "ml", ml_f1_macro, description="macro-averaged F1 over labels"),
    MetricDef("subset_accuracy", "ml", ml_subset_accuracy, description="exact label-set match"),
    MetricDef("exact_match", "gen", gen_exact_match, description="normalised exact match"),
    MetricDef("judge_pass_rate", "gen", gen_judge_pass_rate, description="LLM-judge pass rate"),
]
METRICS: dict[tuple[str, str], MetricDef] = {(m.kind, m.name): m for m in _DEFS}
CLS_METRICS = [m.name for m in _DEFS if m.kind == "cls"]
LOWER_IS_BETTER = {m.name for m in _DEFS if not m.higher_is_better}


def data_kind(d: EvalData) -> str:
    return {ClsData: "cls", MLData: "ml", GenData: "gen"}[type(d)]


def metric_def(name: str, d: EvalData) -> MetricDef | None:
    kind = data_kind(d)
    if (kind, name) in METRICS:
        return METRICS[(kind, name)]
    # Aliases: accuracy == exact_match for generation, == subset accuracy for multilabel.
    alias = {("gen", "accuracy"): "exact_match", ("ml", "accuracy"): "subset_accuracy"}
    target = alias.get((kind, name))
    return METRICS.get((kind, target)) if target else None


def unavailable_reason(name: str, d: EvalData) -> str | None:
    m = metric_def(name, d)
    if m is None:
        return f"metric {name!r} is not defined for {data_kind(d)} tasks"
    if m.needs_scores and isinstance(d, ClsData) and not d.has_scores:
        return f"{name} needs per-class scores; predictions have none for some examples"
    if name == "judge_pass_rate" and isinstance(d, GenData) and d.judge is None:
        return "judge_pass_rate needs an llm_judge grader"
    return None


def compute(name: str, d: EvalData, w: Weights = None) -> float:
    m = metric_def(name, d)
    if m is None:
        raise KeyError(f"unknown metric {name!r} for {data_kind(d)} data")
    return m.fn(d, w)


def higher_is_better(name: str) -> bool:
    return name not in LOWER_IS_BETTER


@dataclass
class Estimate:
    value: float | None
    ci95: tuple[float, float] | None
    samples: list[float] = field(default_factory=list, repr=False)

    def to_metric_value(self) -> dict[str, Any]:
        return {
            "value": rnd(self.value),
            "ci95": [rnd(self.ci95[0]), rnd(self.ci95[1])] if self.ci95 else None,
        }

    @property
    def halfwidth(self) -> float | None:
        if not self.ci95:
            return None
        return (self.ci95[1] - self.ci95[0]) / 2


def estimate(
    name: str,
    d: EvalData,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    keep_samples: bool = False,
) -> Estimate:
    """Point value plus bootstrap 95% CI for one metric."""
    value = compute(name, d)
    samples = [compute(name, d, w) for w in bootstrap_weights(d.n, n_boot, seed)] if d.n else []
    ci = ci95(samples) if samples else None
    return Estimate(
        None if value != value else value,
        ci,
        samples if keep_samples else [],
    )


def paired_delta(
    name: str, a: EvalData, b: EvalData, n_boot: int = DEFAULT_BOOTSTRAP, seed: int = 0
) -> tuple[float | None, tuple[float, float] | None]:
    """b - a on identical resamples. ``a`` and ``b`` must be aligned example-for-example."""
    if a.n != b.n:
        raise ValueError("paired comparison needs aligned datasets of equal size")
    va, vb = compute(name, a), compute(name, b)
    deltas = []
    for w in bootstrap_weights(a.n, n_boot, seed):
        x, y = compute(name, a, w), compute(name, b, w)
        deltas.append(y - x if x == x and y == y else NAN)
    delta = vb - va if va == va and vb == vb else None
    return delta, ci95(deltas)


def is_nan(x: float | None) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))
