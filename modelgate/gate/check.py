"""`gate check`: runs + policy -> verdicts, Pareto view, caveats, signed release.json/html."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..artifacts import (
    Caveat,
    EvalPack,
    GateDecision,
    InputRef,
    ParetoPoint,
    ParetoSummary,
    Policy,
    ReferenceLine,
    RunDecision,
    RunSummary,
    SensitivityReport,
    Verdict,
)
from ..common.io import load_model, now_iso, read_json, relref, sha256_file, write_json
from ..common.metrics import higher_is_better
from ..common.stats import DEFAULT_BOOTSTRAP
from .evidence import LoadedRun, load_run
from .pareto import Point, dominated, frontier, knee, select_release, use_log_x
from .report import metric_name, render_html
from .rules import describe, evaluate_run, system_value, worst
from .signing import sign

EXIT_CODES = {"pass": 0, "fail": 1, "inconclusive": 2}
SATURATION = 0.95


def _join(items: list[str], word: str = "and") -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {word} " + items[-1]


_RATE_WORDS = {
    "abstention": "refuses to answer {} of inputs",
    "label_swap": "mixes up its two most-confused labels on {} of inputs",
    "random_noise": "gives a random wrong answer on {} of inputs",
}


def _plain_failures(perts: list) -> str:
    """Lens perturbations as what they would do to a model, merged by kind:
    'refuses to answer up to 5% of inputs or becomes overconfident'."""
    clauses: list[str] = []
    rates: dict[str, list[float]] = {}
    temps: list[float] = []
    for p in perts:
        rate, temp = p.params.get("rate"), p.params.get("temperature")
        if p.kind in _RATE_WORDS and isinstance(rate, int | float):
            rates.setdefault(p.kind, []).append(rate)
        elif p.kind == "calibration_shift" and isinstance(temp, int | float):
            temps.append(temp)
        elif p.kind == "subgroup_shift":
            clauses.append("gets worse only on its smallest group of examples")
        else:
            clauses.append(f"is affected by '{p.name}'")
    merged = [
        words.format(("up to " if len(rates[kind]) > 1 else "") + f"{max(rates[kind]):.0%}")
        for kind, words in _RATE_WORDS.items()
        if kind in rates
    ]
    if temps:
        over, under = min(temps) < 1, max(temps) > 1
        merged.append(
            "becomes over- or underconfident"
            if over and under
            else f"becomes {'over' if over else 'under'}confident"
        )
    return _join(merged + list(dict.fromkeys(clauses)), "or")


@dataclass
class GateResult:
    decision: GateDecision
    report_path: Path
    json_path: Path


def resolve_baseline(ref: str | None, policy_path: Path) -> Path | None:
    """Policy paths resolve next to the policy file first, then against the CWD - like every
    other artifact ref, so an unrelated runs/ directory in the CWD can never shadow it."""
    if not ref:
        return None
    for cand in (policy_path.parent / ref, Path(ref)):
        if cand.exists():
            return cand
    return None


def _summary(lr: LoadedRun, report_dir: Path) -> dict:
    return {
        "run_id": lr.run_id,
        "run_ref": relref(lr.path, report_dir),
        "base_model": lr.run.model.base,
        "total_usd": system_value(lr.run, "total_usd"),
        "p95_latency_ms": lr.run.latency.p95_ms,
        "results": lr.run.results,
        "evidence": lr.evidence,
    }


def _pareto(
    policy: Policy, runs: list[LoadedRun], base: LoadedRun | None, statuses: dict[str, str]
) -> ParetoSummary | None:
    quality_rules = [r for r in policy.rules if not r.is_system]
    y_metric = policy.pareto.y or (quality_rules[0].metric if quality_rules else None)
    if y_metric is None:
        return None
    task = policy.pareto.task
    if task is None:
        ids = [r.task_id for lr in runs for r in lr.run.results]
        task = ids[0] if ids else None
    hib = higher_is_better(y_metric)

    def point(lr: LoadedRun, is_baseline: bool) -> Point:
        res = lr.result(task) if task else None
        mv = res.metrics.get(y_metric) if res else None
        return Point(
            lr.run_id,
            system_value(lr.run, policy.pareto.x),
            mv.value if mv else None,
            mv.ci95 if mv else None,
            "baseline" if is_baseline else statuses[lr.run_id],
            is_baseline,
        )

    pts = [point(lr, False) for lr in runs] + ([point(base, True)] if base else [])
    log_x = use_log_x(pts)
    dom = dominated(pts, hib)
    front = frontier(pts, hib)
    k = knee(front, hib, log_x)
    released = select_release(pts, policy.select, hib, log_x)

    refs: list[ReferenceLine] = []
    b_res = base.result(task) if (base and task) else None
    for r in quality_rules:
        if r.metric != y_metric or (r.task not in (None, "*", task)):
            continue
        if r.relative_to and b_res and y_metric in b_res.metrics:
            bv = b_res.metrics[y_metric].value
            for d in (r.min_delta, r.max_delta):
                if d is not None and bv is not None:
                    refs.append(
                        ReferenceLine(
                            axis="y",
                            value=round(bv + d, 4),
                            label=f"baseline {d:+g} = {bv + d:.3f}",
                        )
                    )
        elif not r.relative_to:
            for lim, word in ((r.min, "min"), (r.max, "max")):
                if lim is not None:
                    refs.append(ReferenceLine(axis="y", value=lim, label=f"{word} {lim:g}"))
    for r in policy.rules:
        if r.metric == policy.pareto.x and not r.relative_to:
            for lim, word in ((r.min, "min"), (r.max, "max")):
                if lim is not None:
                    refs.append(ReferenceLine(axis="x", value=lim, label=f"{word} {lim:g}"))

    front_ids = {p.run_id for p in front}
    return ParetoSummary(
        x_metric=policy.pareto.x,
        y_metric=y_metric,
        task=task,
        points=[
            ParetoPoint(
                run_id=p.run_id,
                x=p.x,
                y=p.y,
                y_ci95=p.y_ci,
                dominated=p.run_id in dom,
                frontier=p.run_id in front_ids,
                knee=bool(k and k.run_id == p.run_id),
                released=bool(released and released.run_id == p.run_id),
                is_baseline=p.is_baseline,
                status=p.status,
            )
            for p in pts
        ],
        knee=k.run_id if k else None,
        frontier=[p.run_id for p in front],
        x_scale="log" if log_x else "linear",
        y_higher_is_better=hib,
        references=refs,
    )


def _caveats(
    policy: Policy,
    runs: list[LoadedRun],
    base: LoadedRun | None,
    verdicts: dict[str, list[Verdict]],
    pack: EvalPack | None,
    sens: SensitivityReport | None,
) -> list[Caveat]:
    out: list[Caveat] = []
    if pack is None:
        out.append(
            Caveat(
                source="gate",
                severity="info",
                message="no evalpack was found, so the checks on the test set itself (size, "
                "label noise, judge calibration, contamination) are missing",
            )
        )
    else:
        out += [Caveat(source="probe lint", severity="warn", message=f) for f in pack.lint.flags]
        c = pack.judge_calibration
        if c is not None and c.n:
            pos, verb = c.bias_checks.get("position"), c.bias_checks.get("verbosity")
            bias = (
                f"; position-bias first-slot rate {pos.value:.2f}, verbosity r {verb.value:+.2f}"
                if pos and verb
                else ""
            )
            out.append(
                Caveat(
                    source="probe judge",
                    severity="warn" if c.flagged else "info",
                    message=f"LLM judge '{c.judge}' calibrated on {c.n} labelled items of "
                    f"'{c.task_id}': agreement {c.agreement:.2f}, Cohen's kappa "
                    f"{c.cohen_kappa:.2f}{bias}",
                )
            )
        lint = pack.lint
        if lint.label_noise_est is not None and not any(
            f.startswith("label noise") for f in lint.flags
        ):
            out.append(
                Caveat(
                    source="probe lint",
                    severity="info",
                    message=f"label noise estimate {lint.label_noise_est:.1%} "
                    f"({lint.label_noise_method})",
                )
            )
        ct = pack.contamination
        if ct.n_contaminated == 0 and ct.n_eval:
            out.append(
                Caveat(
                    source="probe contamination",
                    severity="info",
                    message=f"none of the {ct.n_eval} test examples overlap the training "
                    f"data (no train/eval contamination: no test example shares "
                    f"{ct.threshold:.0%} or more of its {ct.ngram_n}-word phrases with a "
                    "training record)",
                )
            )
    rule_metrics = list(dict.fromkeys(r.metric for r in policy.rules if not r.is_system))
    if sens is not None:
        cells = {(c.perturbation, c.metric): c for c in sens.matrix}
        gated = [m for m in rule_metrics if any(c.metric == m for c in sens.matrix)]
        by_name = {p.name: p for p in sens.perturbations}
        summary = [s for s in sens.metric_summary if s.metric in gated]
        if summary:
            counts = ", ".join(
                f"{metric_name(s.metric, start=False)} {s.detected} of {s.total}"
                for s in sorted(summary, key=lambda s: (-s.detected, -s.mean_snr, s.metric))
            )
            out.append(
                Caveat(
                    source="lens",
                    severity="info",
                    message=f"Lens simulated {len(sens.perturbations)} kinds of model failure "
                    f"on the test set; this is how many each check would notice: {counts}",
                )
            )
        for m in gated:
            blind = [p.name for p in sens.perturbations if not cells[(p.name, m)].detectable]
            covered = [p for p in blind if any(cells[(p, o)].detectable for o in gated if o != m)]
            if covered:
                catchers = sorted(
                    {o for p in covered for o in gated if o != m and cells[(p, o)].detectable}
                )
                names = [metric_name(o, start=False) for o in catchers]
                out.append(
                    Caveat(
                        source="lens",
                        severity="info",
                        message=f"{metric_name(m)} alone would miss a model that "
                        f"{_plain_failures([by_name[p] for p in covered])}; the {_join(names)} "
                        f"check{'s' if len(names) > 1 else ''} would catch it",
                    )
                )
        unseen = [
            p.name
            for p in sens.perturbations
            if gated and not any(cells[(p.name, m)].detectable for m in gated)
        ]
        if unseen:
            out.append(
                Caveat(
                    source="lens",
                    severity="warn",
                    message=f"with {sens.n} test examples, none of this policy's checks would "
                    f"notice a model that {_plain_failures([by_name[p] for p in unseen])}. Add a "
                    "check that would catch this, or use a larger test set",
                )
            )
    # gate-level checks across the gated candidates
    for r in policy.rules:
        if r.is_system or r.relative_to or not higher_is_better(r.metric) or len(runs) < 2:
            continue
        per_task: dict[str, list[float]] = {}
        for lr in runs:
            for res in lr.run.results:
                mv = res.metrics.get(r.metric)
                if mv is not None and mv.value is not None:
                    per_task.setdefault(res.task_id, []).append(mv.value)
        for task_id, values in sorted(per_task.items()):
            if len(values) == len(runs) and min(values) >= SATURATION:
                out.append(
                    Caveat(
                        source="gate",
                        severity="warn",
                        message=f"every candidate scores at least {SATURATION:.0%} "
                        f"{metric_name(r.metric, start=False)} on {task_id} (saturated), "
                        "so this check cannot tell them apart",
                    )
                )
    all_verdicts = [v for vs in verdicts.values() for v in vs]
    if any((v.ci_method or "").startswith("independent") for v in all_verdicts):
        out.append(
            Caveat(
                source="gate",
                severity="info",
                message="some comparisons with the baseline had no per-example results, so "
                "they combined independent CIs instead of a paired test: a cautious method "
                "that gives more inconclusive results",
            )
        )
    if base is not None and not base.run.results:
        out.append(
            Caveat(
                source="gate",
                severity="warn",
                message=f"the baseline {base.run_id} ({base.path}) has no evaluation results, "
                "so every comparison with it fails; grade it first with `modelgate probe grade`",
            )
        )
    for lr in runs:
        if not lr.run.results:
            out.append(
                Caveat(
                    source="gate",
                    severity="warn",
                    message=f"{lr.run_id} has no evaluation results, so every quality check "
                    "fails until it is graded",
                )
            )
    return out


def gate_check(
    run_paths: list[Path],
    policy_path: Path,
    report_path: Path,
    json_path: Path | None = None,
    evalpack_path: Path | None = None,
    sensitivity_path: Path | None = None,
    baseline_path: Path | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    write_back: bool = True,
) -> GateResult:
    policy_path, report_path = Path(policy_path), Path(report_path)
    json_path = Path(json_path) if json_path else report_path.with_suffix(".json")
    report_dir = report_path.parent
    policy = load_model(policy_path, Policy)
    sens = (
        SensitivityReport.model_validate(read_json(sensitivity_path)) if sensitivity_path else None
    )

    base_file = (
        Path(baseline_path) if baseline_path else resolve_baseline(policy.baseline, policy_path)
    )
    base = load_run(base_file, sens) if base_file else None
    runs = []
    for p in run_paths:
        if base_file is not None and Path(p).resolve() == base_file.resolve():
            continue  # the baseline is the reference, not a candidate
        runs.append(load_run(p, sens))
    if not runs:
        raise ValueError("no candidate runs to gate (only the baseline was given)")
    ids = [lr.run_id for lr in runs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate run ids: {ids}")

    verdicts = {lr.run_id: evaluate_run(policy, lr, base, n_boot, seed) for lr in runs}
    statuses = {rid: worst([v.status for v in vs]) for rid, vs in verdicts.items()}
    overall = worst(list(statuses.values()))
    pareto = _pareto(policy, runs, base, statuses)
    released = next((pt.run_id for pt in pareto.points if pt.released), None) if pareto else None
    if pareto is None:  # no quality axis: fall back to the cheapest passing run
        passing = [lr for lr in runs if statuses[lr.run_id] == "pass"]
        released = (
            min(passing, key=lambda lr: system_value(lr.run, "total_usd") or 0).run_id
            if passing
            else None
        )

    pack = None
    pack_file = (
        Path(evalpack_path)
        if evalpack_path
        else next((p for p in (lr.evalpack_path() for lr in runs) if p is not None), None)
    )
    if pack_file is not None:
        pack = EvalPack.model_validate(read_json(pack_file))
    caveats = _caveats(policy, runs, base, verdicts, pack, sens)

    if write_back:
        for lr in [*runs, *([base] if base else [])]:
            if lr.filled:
                write_json(lr.path, lr.run)

    inputs = [
        InputRef(
            role="policy", path=relref(policy_path, report_dir), sha256=sha256_file(policy_path)
        )
    ]
    if base is not None:
        inputs.append(
            InputRef(
                role="baseline", path=relref(base.path, report_dir), sha256=sha256_file(base.path)
            )
        )
    for lr in runs:
        inputs.append(
            InputRef(
                role=f"run:{lr.run_id}",
                path=relref(lr.path, report_dir),
                sha256=sha256_file(lr.path),
            )
        )
    for lr in [*runs, *([base] if base else [])]:
        if lr.graded_path is not None and lr.graded_path.exists():
            inputs.append(
                InputRef(
                    role=f"evidence:{lr.run_id}",
                    path=relref(lr.graded_path, report_dir),
                    sha256=sha256_file(lr.graded_path),
                )
            )
    for role, path in (("evalpack", pack_file), ("sensitivity", sensitivity_path)):
        if path is not None:
            inputs.append(
                InputRef(role=role, path=relref(path, report_dir), sha256=sha256_file(path))
            )

    decision = GateDecision(
        created_at=now_iso(),
        policy_ref=relref(policy_path, report_dir),
        status=overall,
        exit_code=EXIT_CODES[overall],
        released=released,
        selection=policy.select,
        runs=[
            RunDecision(
                **_summary(lr, report_dir), status=statuses[lr.run_id], verdicts=verdicts[lr.run_id]
            )
            for lr in runs
        ],
        baseline=RunSummary(**_summary(base, report_dir)) if base else None,
        policy={
            "version": policy.version,
            "baseline": policy.baseline,
            "rules_described": [
                f"{r.id or f'R{i + 1}'}: {describe(r)}" for i, r in enumerate(policy.rules)
            ],
            "pareto": f"x={policy.pareto.x}, y={pareto.y_metric if pareto else '-'}, "
            f"task={pareto.task if pareto else '-'}",
            "bootstrap": {"n_boot": n_boot, "seed": seed},
        },
        pareto=pareto,
        caveats=caveats,
        inputs=inputs,
    )
    decision.signature = sign(decision)
    write_json(json_path, decision)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_html(decision), encoding="utf-8")
    return GateResult(decision, report_path, json_path)
