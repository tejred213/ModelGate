"""Rules-based, explainable metric recommender.

Each rule looks at the task type and measured data properties, and emits recommendations
with a one-line rationale (quoting the numbers that triggered it) and a pitfall note.
Rules are plain functions in ``RULES`` so they are easy to read, test and extend.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..artifacts import DataProfile, MetricsReport, MetricValue, Recommendation, TaskSpec
from ..common.evaldata import Gold, build_task_data
from ..common.io import now_iso
from ..common.metrics import ClsData, EvalData, MLData, estimate, unavailable_reason
from ..common.stats import DEFAULT_BOOTSTRAP, wilson_halfwidth

IMBALANCE_THRESHOLD = 0.60  # majority share above which accuracy is demoted
SMALL_N = 200
RARE_CLASS_N = 30


def profile(task: TaskSpec, golds: Sequence[Gold], data: EvalData | None) -> DataProfile:
    n = len(golds)
    prof = DataProfile(task_type=task.type, n=n, has_predictions=data is not None)
    if task.type in ("classification", "ordinal"):
        counts = Counter(str(g[1]) for g in golds)
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        prof.class_counts = dict(sorted(counts.items()))
        prof.n_classes = len(counts)
        if ordered:
            prof.majority_label, top = ordered[0]
            prof.majority_share = round(top / n, 4)
            prof.minority_label, prof.min_class_count = ordered[-1]
        prof.has_scores = isinstance(data, ClsData) and data.has_scores
    elif task.type == "multilabel":
        counts = Counter()
        sizes = []
        for g in golds:
            labels = g[1] if isinstance(g[1], list) else str(g[1]).split("|")
            sizes.append(len(labels))
            counts.update(str(v).strip() for v in labels)
        prof.class_counts = dict(sorted(counts.items()))
        prof.n_classes = len(counts)
        prof.min_class_count = min(counts.values()) if counts else None
        prof.label_cardinality = round(sum(sizes) / n, 3) if n else None
    if task.stratum_field:
        prof.strata = dict(sorted(Counter(str(g[2]) for g in golds).items()))
    return prof


Rec = dict[str, Any]
RuleFn = Callable[[TaskSpec, DataProfile], list[Rec] | None]


def _rec(metric: str, role: str, rationale: str, pitfall: str) -> Rec:
    return {"metric": metric, "role": role, "rationale": rationale, "pitfall": pitfall}


def rule_cls_imbalanced(task: TaskSpec, p: DataProfile) -> list[Rec] | None:
    if task.type != "classification" or (p.majority_share or 0) <= IMBALANCE_THRESHOLD:
        return None
    share = p.majority_share or 0.0
    pos = task.positive_label or p.minority_label
    prevalence = p.class_counts.get(str(pos), 0) / p.n if p.n else 0.0
    const = f"A constant '{p.majority_label}' predictor already scores {share:.2f} accuracy"
    recs = []
    # Without sample predictions we cannot see whether the model emits scores; assume it can
    # (any classifier with a softmax does) and say so in the caveats.
    if p.has_scores or not p.has_predictions:
        recs.append(
            _rec(
                "pr_auc",
                "primary",
                f"Classes are imbalanced ({p.majority_label} = {share:.0%} > 60/40); PR-AUC on "
                f"'{pos}' measures how well the rare class is ranked, which accuracy hides.",
                f"PR-AUC's chance level is the prevalence of '{pos}' "
                f"({prevalence:.2f} here), not 0.5; compare against that floor.",
            )
        )
        recs.append(
            _rec(
                "f1_macro",
                "secondary",
                "Weights every class equally, so minority-class errors count as much as "
                "majority-class errors at the operating threshold.",
                "Threshold-dependent: moves with the decision threshold, unlike PR-AUC.",
            )
        )
    else:
        recs.append(
            _rec(
                "f1_macro",
                "primary",
                f"Classes are imbalanced ({share:.0%} majority) and predictions carry no "
                "scores, so a threshold-free metric like PR-AUC cannot be computed.",
                "Emit per-class scores to unlock PR-AUC and calibration checks.",
            )
        )
    recs.append(
        _rec(
            "balanced_accuracy",
            "secondary",
            f"Mean per-class recall: a majority-class-only model scores 1/k, not {share:.2f}.",
            "Ignores precision; pair it with PR-AUC or F1.",
        )
    )
    recs.append(
        _rec(
            "accuracy",
            "avoid",
            f"{const}; small accuracy changes can hide large minority-class regressions.",
            "If you must report accuracy, report it next to the majority-class baseline.",
        )
    )
    return recs


def rule_cls_balanced(task: TaskSpec, p: DataProfile) -> list[Rec] | None:
    if task.type != "classification" or (p.majority_share or 0) > IMBALANCE_THRESHOLD:
        return None
    return [
        _rec(
            "accuracy",
            "primary",
            f"Classes are roughly balanced (largest = {p.majority_share or 0:.0%}), so "
            "accuracy is interpretable and has the lowest variance.",
            "A balanced overall score can still hide one class failing; check per-class F1.",
        ),
        _rec(
            "f1_macro",
            "secondary",
            "Guards against one class silently degrading while overall accuracy holds.",
            "Threshold-dependent.",
        ),
    ]


def rule_calibration(task: TaskSpec, p: DataProfile) -> list[Rec] | None:
    if task.type not in ("classification", "ordinal"):
        return None
    if p.has_predictions and not p.has_scores:
        return None
    return [
        _rec(
            "ece",
            "secondary",
            "Predictions carry scores; if anything downstream thresholds, abstains or shows "
            "confidence, calibration matters and accuracy/PR-AUC are blind to it.",
            "ECE depends on binning (10 equal-width bins); sparse bins make it noisy at small n.",
        ),
        _rec(
            "brier",
            "report",
            "Proper scoring rule combining calibration and sharpness; bin-free complement to ECE.",
            "Dominated by the majority class on imbalanced data.",
        ),
    ]


def rule_ordinal(task: TaskSpec, p: DataProfile) -> list[Rec] | None:
    if task.type != "ordinal":
        return None
    return [
        _rec(
            "qwk",
            "primary",
            "Labels are ordered; quadratic weighted kappa penalises far misses more than "
            "near misses and corrects for chance agreement.",
            "QWK is sensitive to the marginal label distribution; compare models on the same set.",
        ),
        _rec(
            "mae",
            "secondary",
            "Mean absolute distance in label steps: directly interpretable ('off by 0.4 grades').",
            "Assumes equal spacing between adjacent labels.",
        ),
        _rec(
            "accuracy",
            "avoid",
            "Treats an off-by-one error the same as an off-by-four error.",
            "Use only alongside MAE/QWK.",
        ),
    ]


def rule_multilabel(task: TaskSpec, p: DataProfile) -> list[Rec] | None:
    if task.type != "multilabel":
        return None
    return [
        _rec(
            "f1_macro",
            "primary",
            f"{p.n_classes} labels with mean {p.label_cardinality} labels/example; macro-F1 "
            "gives each label equal weight so rare labels are visible.",
            "Noisy for labels with very few positives; inspect per-label F1.",
        ),
        _rec(
            "f1_micro",
            "secondary",
            "Pooled over all label decisions; contrast with macro-F1: a large micro-macro gap "
            "means frequent labels are fine and rare labels are failing.",
            "Dominated by the most frequent labels.",
        ),
        _rec(
            "subset_accuracy",
            "avoid",
            "Exact label-set match is near zero for high-cardinality outputs and hides partial "
            "credit.",
            "Only meaningful when examples carry one or two labels.",
        ),
    ]


def rule_generation(task: TaskSpec, p: DataProfile) -> list[Rec] | None:
    if task.type != "generation":
        return None
    return [
        _rec(
            "exact_match",
            "primary",
            "Deterministic, cheap and reproducible for short canonical answers.",
            "Underestimates quality whenever paraphrases are valid answers.",
        ),
        _rec(
            "judge_pass_rate",
            "secondary",
            "Gives credit to valid paraphrases that exact match rejects.",
            "Trust it only after judge calibration: report agreement and Cohen's kappa against "
            "labels (kappa < 0.6 is unreliable) and check position and verbosity bias.",
        ),
    ]


def rule_small_n(task: TaskSpec, p: DataProfile) -> list[Rec] | None:
    if p.n >= SMALL_N:
        return None
    hw = wilson_halfwidth(0.8, p.n)
    return [
        _rec(
            "ci_width",
            "report",
            f"n = {p.n}: a metric near 0.80 has a 95% CI of about ±{hw:.2f}; differences "
            "smaller than that are noise.",
            "Do not gate on deltas smaller than the CI half-width; collect more data.",
        )
    ]


def rule_rare_class(task: TaskSpec, p: DataProfile) -> list[Rec] | None:
    if p.min_class_count is None or p.min_class_count >= RARE_CLASS_N or p.n < 1:
        return None
    return [
        _rec(
            "per_class",
            "report",
            f"Rarest class '{p.minority_label}' has only {p.min_class_count} examples; its "
            "per-class metrics will have very wide intervals.",
            "Per-class recall on fewer than 30 examples moves by >3 points per error.",
        )
    ]


def rule_strata(task: TaskSpec, p: DataProfile) -> list[Rec] | None:
    if not p.strata or len(p.strata) < 2:
        return None
    smallest = min(p.strata.items(), key=lambda kv: (kv[1], kv[0]))
    return [
        _rec(
            "worst_stratum",
            "report",
            f"{len(p.strata)} strata on '{task.stratum_field}'; smallest is '{smallest[0]}' "
            f"(n = {smallest[1]}). Report the worst stratum next to the overall score.",
            "Aggregate metrics average away regressions confined to a small subgroup.",
        )
    ]


RULES: list[tuple[str, RuleFn]] = [
    ("CLS-IMBALANCED", rule_cls_imbalanced),
    ("CLS-BALANCED", rule_cls_balanced),
    ("CALIBRATION", rule_calibration),
    ("ORDINAL", rule_ordinal),
    ("MULTILABEL", rule_multilabel),
    ("GENERATION", rule_generation),
    ("SMALL-N", rule_small_n),
    ("RARE-CLASS", rule_rare_class),
    ("STRATA", rule_strata),
]


def recommend(
    task: TaskSpec,
    golds: Sequence[Gold],
    preds: Mapping[str, Any] | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
) -> MetricsReport:
    data = build_task_data(task, golds, preds)[0] if preds is not None else None
    prof = profile(task, golds, data)
    recs: list[Recommendation] = []
    fired: list[str] = []
    for rule_id, fn in RULES:
        out = fn(task, prof)
        if not out:
            continue
        fired.append(rule_id)
        for r in out:
            recs.append(Recommendation(rule=rule_id, **r))

    caveats: list[str] = []
    if data is not None:
        for rec in recs:
            if unavailable_reason(rec.metric, data) is not None:
                continue
            est = estimate(rec.metric, data, n_boot=n_boot, seed=seed)
            rec.value = MetricValue(**est.to_metric_value())
        if isinstance(data, ClsData) and not data.has_scores:
            caveats.append("Sample predictions have no per-class scores: PR-AUC/ECE unavailable.")
        if isinstance(data, MLData):
            caveats.append("Per-label F1 is available via `modelgate probe grade`.")
    else:
        caveats.append(
            "No --sample predictions given: recommendations use labels only and assume the "
            "model emits per-class scores (needed for PR-AUC/ECE; otherwise use F1)."
        )

    primary = next((r.metric for r in recs if r.role == "primary"), "accuracy")
    return MetricsReport(
        created_at=now_iso(),
        task_id=task.id,
        task_type=task.type,
        profile=prof,
        primary=primary,
        recommendations=recs,
        rules_fired=fired,
        caveats=caveats,
        bootstrap={"n_boot": n_boot, "seed": seed},
    )
