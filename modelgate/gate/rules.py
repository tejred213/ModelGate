"""Rule evaluation: CI-aware pass / fail / inconclusive with a human-readable reason.

* absolute rule (``min``/``max``): pass only if the *whole* 95% CI clears the threshold,
  fail if the whole CI is on the wrong side, otherwise inconclusive - never a silent pass.
* relative rule (``relative_to: baseline`` + ``min_delta``/``max_delta``): the same logic on
  the CI of (candidate - baseline). With per-example evidence for both runs the CI is a
  paired bootstrap on identical resamples; otherwise it is approximated from the two
  independent CIs (half-widths added in quadrature), which is conservative.
* system metrics (latency, cost) are point measurements: plain pass/fail.
"""

from __future__ import annotations

import math
from fnmatch import fnmatchcase

from ..artifacts import SYSTEM_METRICS, Policy, Rule, Run, Verdict
from ..common.io import rnd
from ..common.metrics import paired_delta, unavailable_reason
from .evidence import LoadedRun

PASS, FAIL, INCONCLUSIVE = "pass", "fail", "inconclusive"
_RANK = {PASS: 0, INCONCLUSIVE: 1, FAIL: 2}


def worst(statuses: list[str]) -> str:
    return max(statuses, key=_RANK.__getitem__) if statuses else PASS


def rule_id(index: int, rule: Rule) -> str:
    return rule.id or f"R{index + 1}"


def describe(rule: Rule) -> str:
    parts = []
    if rule.relative_to:
        if rule.min_delta is not None:
            parts.append(f"Δ ≥ {rule.min_delta:+g} vs {rule.relative_to}")
        if rule.max_delta is not None:
            parts.append(f"Δ ≤ {rule.max_delta:+g} vs {rule.relative_to}")
    else:
        if rule.min is not None:
            parts.append(f"≥ {rule.min:g}")
        if rule.max is not None:
            parts.append(f"≤ {rule.max:g}")
    scope = "" if rule.is_system else f" on task {rule.task or '*'}"
    return f"{rule.metric} {' and '.join(parts)}{scope}"


def system_value(run: Run, metric: str) -> float | None:
    if metric == "total_usd":
        return round(run.cost.train_usd + run.cost.eval_usd, 6)
    section, attr = SYSTEM_METRICS[metric]
    return getattr(getattr(run, section), attr)


def _bounds(lo: float, hi: float, low_limit: float | None, high_limit: float | None) -> str:
    statuses = []
    if low_limit is not None:
        statuses.append(PASS if lo >= low_limit else FAIL if hi < low_limit else INCONCLUSIVE)
    if high_limit is not None:
        statuses.append(PASS if hi <= high_limit else FAIL if lo > high_limit else INCONCLUSIVE)
    return worst(statuses)


def _limits_text(low: float | None, high: float | None, prefix: str = "") -> str:
    parts = []
    if low is not None:
        parts.append(f"{prefix}≥ {low:g}")
    if high is not None:
        parts.append(f"{prefix}≤ {high:g}")
    return " and ".join(parts)


def _absolute(rid: str, rule: Rule, task_id: str, value: float, ci: list[float] | None) -> Verdict:
    limits = _limits_text(rule.min, rule.max)
    if ci is None:
        status = _bounds(value, value, rule.min, rule.max)
        reason = (
            f"{rule.metric} {value:.3f} {'meets' if status == PASS else 'misses'} "
            f"{limits} (point estimate: no CI reported)"
        )
    else:
        lo, hi = ci
        status = _bounds(lo, hi, rule.min, rule.max)
        if status == PASS:
            reason = f"entire 95% CI [{lo:.3f}, {hi:.3f}] satisfies {limits}"
        elif status == FAIL:
            reason = f"entire 95% CI [{lo:.3f}, {hi:.3f}] violates {limits}"
        else:
            reason = (
                f"95% CI [{lo:.3f}, {hi:.3f}] straddles the threshold ({limits}); "
                f"point estimate {value:.3f} cannot be confirmed"
            )
    return Verdict(
        rule_id=rid,
        metric=rule.metric,
        task=task_id,
        observed=rnd(value),
        ci95=ci,
        threshold=limits,
        status=status,
        reason=reason,
        ci_method="bootstrap 95% CI" if ci else "point",
    )


def _relative(
    rid: str,
    rule: Rule,
    task_id: str,
    cand: LoadedRun,
    base: LoadedRun,
    n_boot: int,
    seed: int,
) -> Verdict:
    limits = _limits_text(rule.min_delta, rule.max_delta, "Δ ")
    threshold = f"{limits} vs baseline"
    c_res, b_res = cand.result(task_id), base.result(task_id)
    b_mv = b_res.metrics.get(rule.metric) if b_res else None
    c_mv = c_res.metrics.get(rule.metric) if c_res else None
    if b_mv is None or b_mv.value is None:
        return Verdict(
            rule_id=rid,
            metric=rule.metric,
            task=task_id,
            observed=c_mv.value if c_mv else None,
            threshold=threshold,
            status=FAIL,
            reason=f"baseline '{base.run_id}' reports no {rule.metric} for "
            f"task '{task_id}'; the comparison cannot be made",
        )
    value, b_value = c_mv.value, b_mv.value
    delta = value - b_value
    ci, method = None, None
    cd, bd = cand.task_data(task_id), base.task_data(task_id)
    if (
        cd is not None
        and bd is not None
        and cd.n == bd.n
        and getattr(cd, "ids", None) == getattr(bd, "ids", None)
        and not unavailable_reason(rule.metric, cd)
        and not unavailable_reason(rule.metric, bd)
    ):
        _, pci = paired_delta(rule.metric, bd, cd, n_boot=n_boot, seed=seed)
        if pci is not None:
            ci, method = [rnd(pci[0]), rnd(pci[1])], f"paired bootstrap ({n_boot} resamples)"
    if ci is None and c_mv.ci95 and b_mv.ci95:
        hw = math.hypot((c_mv.ci95[1] - c_mv.ci95[0]) / 2, (b_mv.ci95[1] - b_mv.ci95[0]) / 2)
        ci = [rnd(delta - hw), rnd(delta + hw)]
        method = "independent CIs combined (conservative; no per-example evidence)"
    if ci is None:
        status = _bounds(delta, delta, rule.min_delta, rule.max_delta)
        reason = (
            f"Δ {delta:+.3f} vs baseline {b_value:.3f} (point estimate: no CI); "
            f"{'meets' if status == PASS else 'misses'} {limits}"
        )
        method = "point"
    else:
        lo, hi = ci
        status = _bounds(lo, hi, rule.min_delta, rule.max_delta)
        span = f"Δ {delta:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] vs baseline {b_value:.3f}"
        if status == PASS:
            reason = f"{span}: entire CI satisfies {limits}"
        elif status == FAIL:
            reason = f"{span}: entire CI violates {limits}"
        else:
            reason = f"{span}: CI straddles the threshold, so the change cannot be confirmed"
    return Verdict(
        rule_id=rid,
        metric=rule.metric,
        task=task_id,
        observed=rnd(value),
        ci95=c_mv.ci95,
        threshold=f"{threshold} ({b_value:.3f})",
        status=status,
        reason=reason,
        baseline_value=rnd(b_value),
        delta=rnd(delta),
        delta_ci95=ci,
        ci_method=method,
    )


def _system(rid: str, rule: Rule, cand: LoadedRun, base: LoadedRun | None) -> Verdict:
    value = system_value(cand.run, rule.metric)
    if value is None:
        return Verdict(
            rule_id=rid,
            metric=rule.metric,
            task=None,
            observed=None,
            threshold=_limits_text(rule.min, rule.max) or "relative",
            status=FAIL,
            reason=f"run reports no {rule.metric}",
        )
    if rule.relative_to:
        b_value = system_value(base.run, rule.metric) if base else None
        limits = _limits_text(rule.min_delta, rule.max_delta, "Δ ")
        if b_value is None:
            return Verdict(
                rule_id=rid,
                metric=rule.metric,
                task=None,
                observed=rnd(value),
                threshold=f"{limits} vs baseline",
                status=FAIL,
                reason=f"baseline reports no {rule.metric}",
            )
        delta = value - b_value
        status = _bounds(delta, delta, rule.min_delta, rule.max_delta)
        return Verdict(
            rule_id=rid,
            metric=rule.metric,
            task=None,
            observed=rnd(value),
            threshold=f"{limits} vs baseline ({b_value:g})",
            status=status,
            reason=f"{rule.metric} {value:g} vs baseline {b_value:g} (Δ {delta:+g}) "
            f"{'meets' if status == PASS else 'misses'} {limits} "
            "(measured, no CI)",
            baseline_value=rnd(b_value),
            delta=rnd(delta),
            ci_method="point",
        )
    limits = _limits_text(rule.min, rule.max)
    status = _bounds(value, value, rule.min, rule.max)
    return Verdict(
        rule_id=rid,
        metric=rule.metric,
        task=None,
        observed=rnd(value),
        threshold=limits,
        status=status,
        reason=f"{rule.metric} {value:g} {'meets' if status == PASS else 'violates'} "
        f"{limits} (measured, no CI)",
        ci_method="point",
    )


def evaluate_run(
    policy: Policy, cand: LoadedRun, base: LoadedRun | None, n_boot: int = 1000, seed: int = 0
) -> list[Verdict]:
    verdicts: list[Verdict] = []
    for i, rule in enumerate(policy.rules):
        rid = rule_id(i, rule)
        if rule.relative_to and base is None:
            verdicts.append(
                Verdict(
                    rule_id=rid,
                    metric=rule.metric,
                    task=rule.task,
                    observed=None,
                    threshold="relative to baseline",
                    status=FAIL,
                    reason="policy has no resolvable baseline run",
                )
            )
            continue
        if rule.is_system:
            verdicts.append(_system(rid, rule, cand, base))
            continue
        pattern = rule.task or "*"
        matched = [
            r
            for r in cand.run.results
            if fnmatchcase(r.task_id, pattern) and rule.metric in r.metrics
        ]
        if not matched:
            pending = not cand.run.results
            why = (
                "run has no evaluation results (still pending: grade it with "
                "`modelgate probe grade`)"
                if pending
                else f"no task matching '{pattern}' reports {rule.metric}"
            )
            verdicts.append(
                Verdict(
                    rule_id=rid,
                    metric=rule.metric,
                    task=pattern,
                    observed=None,
                    threshold=describe(rule),
                    status=FAIL,
                    reason=why,
                )
            )
            continue
        for res in sorted(matched, key=lambda r: r.task_id):
            mv = res.metrics[rule.metric]
            if mv.value is None:
                verdicts.append(
                    Verdict(
                        rule_id=rid,
                        metric=rule.metric,
                        task=res.task_id,
                        observed=None,
                        threshold=describe(rule),
                        status=FAIL,
                        reason=f"{rule.metric} is undefined for this run",
                    )
                )
            elif rule.relative_to:
                verdicts.append(_relative(rid, rule, res.task_id, cand, base, n_boot, seed))
            else:
                verdicts.append(_absolute(rid, rule, res.task_id, mv.value, mv.ci95))
    return verdicts
