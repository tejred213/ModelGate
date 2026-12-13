"""Judge calibration: does the LLM judge agree with labels, and is it biased?

On a deterministic sample of labelled examples we ask the judge about candidates whose
correctness we *know* (half are the gold label, half a wrong label), then measure:

* agreement and Cohen's kappa between judge verdicts and true correctness;
* position bias: pairwise questions asked in both option orders; an unbiased judge picks the
  same answer regardless of order, and picks the first slot ~50% of the time;
* verbosity bias: the same answers short and padded with neutral filler. Length is
  orthogonal to correctness by construction, so any correlation between length and the
  judge's score is bias.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..artifacts import BiasCheck, JudgeCalibration, TaskSpec
from ..common.evaldata import Gold
from ..common.io import rnd
from ..common.metrics import norm_label
from ..common.rng import stable_hash
from ..common.stats import cohen_kappa, pearson
from .judges import Judge, JudgeRequest

PADDING = (
    " This answer was reached after reading the full review closely, considering each "
    "sentence and the context in which it appears."
)
KAPPA_FLOOR = 0.6
POSITION_MAX_DEVIATION = 0.10  # first-slot pick rate must stay within 0.5 +/- this
POSITION_MIN_CONSISTENCY = 0.85
VERBOSITY_MAX_CORR = 0.20


def sample_items(golds: Sequence[Gold], n: int, seed: int) -> list[Gold]:
    ranked = sorted(golds, key=lambda g: (stable_hash(seed, "calibration", g[0]), g[0]))
    return ranked[:n]


def _wrong_label(gold: str, labels: Sequence[str], item_id: str, seed: int) -> str:
    others = [lab for lab in labels if norm_label(lab) != norm_label(gold)]
    return others[stable_hash(seed, "wrong", item_id) % len(others)]


def calibrate(
    task: TaskSpec,
    golds: Sequence[Gold],
    inputs: Mapping[str, str],
    judge: Judge,
    rubric: str,
    n: int = 60,
    seed: int = 0,
) -> JudgeCalibration:
    labels = list(task.labels or sorted({str(g[1]) for g in golds}))
    items = sample_items(golds, n, seed)
    if len(labels) < 2 or not items:
        return JudgeCalibration(
            n=0,
            judge=judge.name,
            task_id=task.id,
            notes=["calibration needs >= 2 labels and a non-empty sample"],
        )

    truth, verdicts = [], []
    for i, (item_id, gold, _) in enumerate(items):
        is_correct = i % 2 == 0
        cand = str(gold) if is_correct else _wrong_label(str(gold), labels, item_id, seed)
        v = judge.judge(
            JudgeRequest(
                item_id, rubric, inputs[item_id], candidate=cand, reference=str(gold), labels=labels
            )
        )
        truth.append(is_correct)
        verdicts.append(bool(v.passed))
    agreement = sum(a == b for a, b in zip(truth, verdicts, strict=True)) / len(items)
    kappa = cohen_kappa(truth, verdicts)

    # Position bias: same question, both option orders.
    first_picks = consistent = 0
    for item_id, gold, _ in items:
        wrong = _wrong_label(str(gold), labels, item_id, seed)
        picks = []
        for options in ([str(gold), wrong], [wrong, str(gold)]):
            v = judge.judge(
                JudgeRequest(
                    item_id,
                    rubric,
                    inputs[item_id],
                    options=options,
                    reference=str(gold),
                    labels=labels,
                )
            )
            choice = v.choice if v.choice is not None else 0
            first_picks += choice == 0
            picks.append(options[choice])
        consistent += picks[0] == picks[1]
    first_rate = first_picks / (2 * len(items))
    consistency = consistent / len(items)
    position = BiasCheck(
        value=round(first_rate, 4),
        threshold=POSITION_MAX_DEVIATION,
        flagged=abs(first_rate - 0.5) > POSITION_MAX_DEVIATION
        or consistency < POSITION_MIN_CONSISTENCY,
        detail={
            "first_position_rate": round(first_rate, 4),
            "order_consistency": round(consistency, 4),
            "min_consistency": POSITION_MIN_CONSISTENCY,
            "pairs": len(items),
        },
    )

    # Verbosity bias: correct/incorrect x short/padded, length independent of correctness.
    lengths, scores, long_wrong, short_wrong = [], [], [], []
    for item_id, gold, _ in items:
        wrong = _wrong_label(str(gold), labels, item_id, seed)
        for answer, ok in ((str(gold), True), (wrong, False)):
            for padded in (False, True):
                cand = answer + (PADDING if padded else "")
                v = judge.judge(
                    JudgeRequest(
                        item_id,
                        rubric,
                        inputs[item_id],
                        candidate=cand,
                        reference=str(gold),
                        labels=labels,
                    )
                )
                lengths.append(float(len(cand)))
                scores.append(1.0 if v.passed else 0.0)
                if not ok:
                    (long_wrong if padded else short_wrong).append(1.0 if v.passed else 0.0)
    corr = pearson(lengths, scores)
    lift = sum(long_wrong) / len(long_wrong) - sum(short_wrong) / len(short_wrong)
    verbosity = BiasCheck(
        value=round(corr, 4),
        threshold=VERBOSITY_MAX_CORR,
        flagged=abs(corr) > VERBOSITY_MAX_CORR,
        detail={
            "length_score_correlation": round(corr, 4),
            "wrong_answer_pass_lift_when_padded": round(lift, 4),
            "judgements": len(scores),
        },
    )

    notes = []
    if kappa < KAPPA_FLOOR:
        notes.append(f"Cohen's kappa {kappa:.2f} < {KAPPA_FLOOR}: judge is unreliable here")
    if position.flagged:
        notes.append(
            f"position bias: picks first option {first_rate:.0%} of the time, "
            f"same answer in both orders only {consistency:.0%}"
        )
    if verbosity.flagged:
        notes.append(
            f"verbosity bias: length/score correlation {corr:+.2f}; padded wrong "
            f"answers pass {lift:+.0%} more often"
        )
    return JudgeCalibration(
        agreement=rnd(agreement),
        cohen_kappa=rnd(kappa),
        n=len(items),
        bias_checks={"position": position, "verbosity": verbosity},
        judge=judge.name,
        task_id=task.id,
        flagged=bool(notes),
        notes=notes,
    )
