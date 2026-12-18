"""Gate: policy rules, CI-aware verdicts, exit codes, Pareto, signed report."""

from __future__ import annotations

import json
import random
import re
from html import escape
from pathlib import Path

import pytest
from conftest import cli, load

from modelgate.artifacts import GateDecision, GradedReport, PerturbationInfo, Run, Verdict
from modelgate.common import metrics as M
from modelgate.gate import Point, dominated, frontier, gate_check, knee, select_release, verify
from modelgate.gate.check import _plain_failures
from modelgate.gate.report import Limits, explain, limits_of, requirement

# --------------------------------------------------------------------------- helpers


def write_run(
    root: Path,
    run_id: str,
    metrics: dict,
    task: str = "sentiment",
    cost=(1.0, 0.1),
    p95=90.0,
    extra: dict | None = None,
) -> Path:
    results = [
        {
            "task_id": task,
            "n": 500,
            "metrics": {
                m: {"value": v[0], "ci95": list(v[1])} if isinstance(v, tuple) else {"value": v}
                for m, v in metrics.items()
            },
        }
    ]
    for t, ms in (extra or {}).items():
        results.append(
            {
                "task_id": t,
                "n": 500,
                "metrics": {m: {"value": v[0], "ci95": list(v[1])} for m, v in ms.items()},
            }
        )
    run = {
        "schema_version": "1.0",
        "run_id": run_id,
        "created_at": "x",
        "model": {"base": "small-llm-1b", "backend": "mock"},
        "evaluation_status": "complete",
        "results": results,
        "cost": {"train_usd": cost[0], "eval_usd": cost[1]},
        "latency": {"mean_ms": p95 / 2, "p95_ms": p95},
    }
    path = root / "runs" / run_id / "run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run))
    return path


def write_policy(
    root: Path, rules: list[str], baseline: str | None = "runs/baseline/run.json", extra: str = ""
) -> Path:
    text = "version: 1\n" + (f"baseline: {baseline}\n" if baseline else "") + "rules:\n"
    text += "".join(f"  - {r}\n" for r in rules) + extra
    path = root / "policy.yaml"
    path.write_text(text)
    return path


def check(root: Path, runs: list[Path], policy: Path, **kw) -> GateDecision:
    return gate_check(runs, policy, root / "release.html", **kw).decision


def statuses(d: GateDecision) -> dict[str, str]:
    return {r.run_id: r.status for r in d.runs}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --------------------------------------------------------------------------- verdicts


def test_all_rules_pass(root):
    write_run(root, "baseline", {"accuracy": (0.85, (0.83, 0.87))})
    a = write_run(root, "a", {"accuracy": (0.91, (0.89, 0.93))}, p95=120)
    pol = write_policy(
        root, ["{ metric: accuracy, task: '*', min: 0.85 }", "{ metric: p95_latency_ms, max: 500 }"]
    )
    d = check(root, [a], pol)
    assert d.status == "pass" and d.exit_code == 0 and d.released == "a"
    v = d.runs[0].verdicts
    assert [x.status for x in v] == ["pass", "pass"]
    assert v[0].reason == "entire 95% CI [0.890, 0.930] satisfies ≥ 0.85"
    assert v[0].threshold == "≥ 0.85" and v[0].observed == 0.91 and v[0].ci95 == [0.89, 0.93]


def test_absolute_fail_and_system_fail(root):
    a = write_run(root, "a", {"accuracy": (0.80, (0.78, 0.82))}, p95=700)
    pol = write_policy(
        root,
        ["{ metric: accuracy, min: 0.85 }", "{ metric: p95_latency_ms, max: 500 }"],
        baseline=None,
    )
    d = check(root, [a], pol)
    assert d.exit_code == 1 and d.released is None
    acc, lat = d.runs[0].verdicts
    assert acc.status == "fail" and "violates" in acc.reason
    assert lat.status == "fail" and lat.observed == 700 and "no CI" in lat.reason


def test_relative_delta_fail_with_independent_cis(root):
    write_run(root, "baseline", {"pr_auc": (0.80, (0.77, 0.83))})
    c = write_run(root, "c", {"pr_auc": (0.66, (0.62, 0.70))})
    pol = write_policy(
        root, ["{ metric: pr_auc, task: sentiment, relative_to: baseline, min_delta: -0.02 }"]
    )
    d = check(root, [c], pol)
    v = d.runs[0].verdicts[0]
    assert v.status == "fail" and d.exit_code == 1
    assert v.delta == pytest.approx(-0.14) and v.baseline_value == 0.8
    assert v.delta_ci95[1] < -0.02
    assert v.ci_method.startswith("independent")
    assert "entire CI violates Δ ≥ -0.02" in v.reason
    assert any("independent CIs" in c.message for c in d.caveats)


def test_inconclusive_when_ci_straddles_threshold(root):
    """Acceptance: a CI straddling the threshold is inconclusive (exit 2), never a pass."""
    a = write_run(root, "a", {"accuracy": (0.86, (0.84, 0.88))})  # point estimate passes 0.85
    pol = write_policy(root, ["{ metric: accuracy, min: 0.85 }"], baseline=None)
    d = check(root, [a], pol)
    v = d.runs[0].verdicts[0]
    assert v.status == "inconclusive" and "straddles" in v.reason
    assert d.status == "inconclusive" and d.exit_code == 2 and d.released is None


def test_wildcard_and_glob_task_matching(root):
    a = write_run(
        root,
        "a",
        {"accuracy": (0.92, (0.90, 0.94))},
        extra={
            "sentiment_hard": {"accuracy": (0.70, (0.66, 0.74))},
            "category": {"accuracy": (0.99, (0.98, 1.0))},
        },
    )
    pol = write_policy(root, ["{ metric: accuracy, task: '*', min: 0.85 }"], baseline=None)
    d = check(root, [a], pol)
    by_task = {v.task: v.status for v in d.runs[0].verdicts}
    assert by_task == {"category": "pass", "sentiment": "pass", "sentiment_hard": "fail"}
    pol = write_policy(root, ["{ metric: accuracy, task: 'sentiment*', min: 0.85 }"], baseline=None)
    d = check(root, [a], pol)
    assert sorted(v.task for v in d.runs[0].verdicts) == ["sentiment", "sentiment_hard"]
    pol = write_policy(root, ["{ metric: accuracy, task: 'nope', min: 0.85 }"], baseline=None)
    d = check(root, [a], pol)
    assert d.runs[0].verdicts[0].status == "fail"
    assert "no task matching 'nope'" in d.runs[0].verdicts[0].reason


def test_pending_run_fails_quality_rules(root):
    a = write_run(root, "a", {})
    data = load(a)
    data["results"], data["evaluation_status"] = [], "pending"
    a.write_text(json.dumps(data))
    pol = write_policy(root, ["{ metric: accuracy, min: 0.5 }"], baseline=None)
    d = check(root, [a], pol)
    assert d.runs[0].status == "fail"
    assert "pending" in d.runs[0].verdicts[0].reason
    assert any("no evaluation results" in c.message for c in d.caveats)


def test_missing_baseline_fails_relative_rules(root):
    a = write_run(root, "a", {"accuracy": (0.9, (0.88, 0.92))})
    pol = write_policy(
        root,
        ["{ metric: accuracy, relative_to: baseline, min_delta: 0 }"],
        baseline="runs/missing/run.json",
    )
    d = check(root, [a], pol)
    assert d.runs[0].verdicts[0].status == "fail"


@pytest.mark.parametrize(
    "acc_ci,expected_code",
    [
        ((0.90, (0.88, 0.92)), 0),
        ((0.80, (0.78, 0.82)), 1),
        ((0.86, (0.84, 0.88)), 2),
    ],
)
def test_cli_exit_code_matches_verdict(root, acc_ci, expected_code):
    """Acceptance: exit 0 pass / 1 fail / 2 inconclusive, every time."""
    a = write_run(root, "a", {"accuracy": acc_ci})
    pol = write_policy(root, ["{ metric: accuracy, min: 0.85 }"], baseline=None)
    res = cli(
        "gate", "check", a, "--policy", pol, "--report", root / "r.html", expect=expected_code
    )
    assert res.exit_code == expected_code
    d = GateDecision.model_validate(load(root / "r.json"))
    assert d.exit_code == expected_code
    assert d.status == {0: "pass", 1: "fail", 2: "inconclusive"}[expected_code]


def test_policy_rejects_malformed_rules(root):
    a = write_run(root, "a", {"accuracy": 0.9})
    pol = write_policy(root, ["{ metric: accuracy }"], baseline=None)
    with pytest.raises(ValueError, match="needs `min` or `max`"):
        check(root, [a], pol)
    pol = write_policy(root, ["{ metric: accuracy, min_delta: -0.1 }"], baseline=None)
    with pytest.raises(ValueError, match="need relative_to"):
        check(root, [a], pol)


# --------------------------------------------------------------------------- paired evidence


def _graded(root: Path, run_id: str, accuracy: float, seed: int) -> None:
    """graded.json with per-example evidence (no metrics in run.json)."""
    rng = random.Random(seed)
    truth = random.Random(0)
    examples, golds, preds = [], [], {}
    for i in range(400):
        label = "neg" if truth.random() < 0.3 else "pos"
        right = rng.random() < accuracy
        pred = label if right else ("pos" if label == "neg" else "neg")
        conf = 0.6 + 0.35 * rng.random()
        scores = {pred: conf, ("pos" if pred == "neg" else "neg"): 1 - conf}
        examples.append(
            {
                "task_id": "sentiment",
                "id": f"e{i}",
                "label": label,
                "prediction": pred,
                "scores": scores,
                "correct": right,
            }
        )
        golds.append((f"e{i}", label, None))
        preds[f"e{i}"] = {"prediction": pred, "scores": scores}
    data, _ = M.build_cls_data(golds, preds, ["neg", "pos"], positive_label="neg")
    metrics = {m: M.estimate(m, data, n_boot=200).to_metric_value() for m in ("accuracy", "pr_auc")}
    report = {
        "schema_version": "1.0",
        "created_at": "x",
        "run_id": run_id,
        "evalpack_ref": "missing.json",
        "predictions_ref": "p.jsonl",
        "predictions_sha256": "-",
        "examples": examples,
        "results": [{"task_id": "sentiment", "n": 400, "metrics": metrics}],
    }
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "graded.json").write_text(json.dumps(report))
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "run_id": run_id,
                "created_at": "x",
                "model": {"base": "m", "backend": "mock"},
                "results": [],
                "cost": {"train_usd": 1.0, "eval_usd": 0.0},
                "latency": {"p95_ms": 80},
            }
        )
    )


def test_graded_evidence_fills_results_and_enables_paired_deltas(root):
    _graded(root, "baseline", 0.80, seed=1)
    _graded(root, "a", 0.88, seed=2)
    pol = write_policy(root, ["{ metric: accuracy, relative_to: baseline, min_delta: -0.02 }"])
    d = check(root, [root / "runs/a/run.json"], pol, n_boot=200)
    v = d.runs[0].verdicts[0]
    assert v.ci_method.startswith("paired bootstrap")
    assert v.status == "pass" and v.delta_ci95[0] > -0.02
    # paired CI is narrower than the conservative independent approximation would be
    run = Run.model_validate(load(root / "runs/a/run.json"))  # written back
    assert run.evaluation_status == "complete" and run.results[0].examples_ref == "graded.json"
    b = GradedReport.model_validate(load(root / "runs/baseline/graded.json"))
    hw_ind = (
        (run.results[0].metrics["accuracy"].ci95[1] - run.results[0].metrics["accuracy"].ci95[0])
        ** 2
        + (b.results[0].metrics["accuracy"].ci95[1] - b.results[0].metrics["accuracy"].ci95[0]) ** 2
    ) ** 0.5 / 2
    assert (v.delta_ci95[1] - v.delta_ci95[0]) / 2 < hw_ind
    # second run reads the written-back results and gives the same verdict
    d2 = check(root, [root / "runs/a/run.json"], pol, n_boot=200)
    assert d2.runs[0].verdicts[0].model_dump() == v.model_dump()


def test_baseline_in_run_list_is_not_gated(root):
    write_run(root, "baseline", {"accuracy": (0.85, (0.83, 0.87))})
    write_run(root, "a", {"accuracy": (0.9, (0.88, 0.92))})
    pol = write_policy(root, ["{ metric: accuracy, relative_to: baseline, min_delta: -0.02 }"])
    d = check(root, sorted((root / "runs").glob("*/run.json")), pol)
    assert [r.run_id for r in d.runs] == ["a"] and d.baseline.run_id == "baseline"


# --------------------------------------------------------------------------- pareto


def test_pareto_dominance_knee_and_selection():
    pts = [
        Point("base", 1.0, 0.78, None, "baseline", True),
        Point("a", 1.7, 0.88, None, "pass"),
        Point("b", 70.0, 0.96, None, "fail"),
        Point("c", 1.7, 0.64, None, "fail"),
        Point("d", 2.0, 0.80, None, "pass"),
    ]
    assert dominated(pts) == {"c", "d"}
    assert [p.run_id for p in frontier(pts)] == ["base", "a", "b"]
    assert knee(frontier(pts), log_x=True).run_id == "a"
    assert select_release(pts, "knee", log_x=True).run_id == "a"
    assert select_release(pts, "best_quality").run_id == "a"  # b fails, so not eligible
    assert select_release(pts, "cheapest").run_id == "a"
    assert select_release([p for p in pts if p.status != "pass"], "knee") is None
    # lower-is-better quality axis (e.g. ece)
    ece = [
        Point("x", 1, 0.05, None, "pass"),
        Point("y", 2, 0.03, None, "pass"),
        Point("z", 3, 0.04, None, "pass"),
    ]
    assert dominated(ece, higher_is_better=False) == {"z"}


def test_report_pareto_marks_released_and_dominated(demo_data, root):
    runs = sorted((demo_data / "gate/runs").glob("candidate-*/run.json"))
    d = check(root, runs, demo_data / "gate/policy.yaml", write_back=False)
    pts = {p.run_id: p for p in d.pareto.points}
    assert d.released == "candidate-a" and pts["candidate-a"].released and pts["candidate-a"].knee
    assert pts["candidate-c"].dominated and not pts["candidate-c"].frontier
    assert pts["baseline"].is_baseline
    assert d.pareto.x_scale == "log"  # costs span > 20x
    assert any(r.axis == "y" and "baseline" in r.label for r in d.pareto.references)
    assert statuses(d) == {
        "candidate-a": "pass",
        "candidate-b": "fail",
        "candidate-c": "fail",
        "candidate-d": "inconclusive",
    }


# --------------------------------------------------------------------------- report & signing


def test_report_is_self_contained_and_verifiable(demo_data, root):
    runs = sorted((demo_data / "gate/runs").glob("candidate-*/run.json"))
    gate_check(runs, demo_data / "gate/policy.yaml", root / "release.html", write_back=False)
    html = (root / "release.html").read_text()
    assert "<svg" in html and "Release candidate-a" in html
    assert not re.search(r"(src|href)\s*=\s*[\"']?(https?:)?//", html)  # nothing fetched
    assert "http://" not in html.replace("http://www.w3.org", "")
    assert 'id="modelgate-decision"' in html
    for needle in (
        "How each candidate did",
        "Show the chart as a table",
        "Exact numbers for every check",
        "Policy and audit record",
    ):
        assert needle in html
    ok, notes = verify(root / "release.html")
    assert ok, notes
    assert verify(root / "release.json")[0]


def test_tampering_is_detected(demo_data, root):
    runs = sorted((demo_data / "gate/runs").glob("candidate-*/run.json"))
    gate_check(runs, demo_data / "gate/policy.yaml", root / "release.html", write_back=False)
    html = (root / "release.html").read_text()
    body_edit = root / "body.html"
    body_edit.write_text(html.replace("Release candidate-a", "Release candidate-b", 1))
    ok, notes = verify(body_edit)
    assert not ok and any("modified after signing" in n for n in notes)
    decision = json.loads((root / "release.json").read_text())
    decision["released"] = "candidate-b"
    (root / "forged.json").write_text(json.dumps(decision))
    ok, notes = verify(root / "forged.json")
    assert not ok and "INVALID" in notes[0]


def test_hmac_signing(demo_data, root, monkeypatch):
    runs = sorted((demo_data / "gate/runs").glob("candidate-*/run.json"))
    monkeypatch.setenv("MODELGATE_SIGNING_KEY", "s3cret")
    d = check(root, runs, demo_data / "gate/policy.yaml", write_back=False)
    assert d.signature.alg == "hmac-sha256" and d.signature.key_id
    assert verify(root / "release.html")[0]
    monkeypatch.setenv("MODELGATE_SIGNING_KEY", "wrong")
    assert not verify(root / "release.html")[0]
    monkeypatch.delenv("MODELGATE_SIGNING_KEY")
    ok, notes = verify(root / "release.html")
    assert not ok and "MODELGATE_SIGNING_KEY" in notes[0]
    res = cli("gate", "verify", root / "release.html", expect=1)
    assert "VERIFICATION FAILED" in res.output


def test_report_is_deterministic(demo_data, root):
    runs = sorted((demo_data / "gate/runs").glob("candidate-*/run.json"))
    gate_check(runs, demo_data / "gate/policy.yaml", root / "one.html", write_back=False)
    gate_check(runs, demo_data / "gate/policy.yaml", root / "two.html", write_back=False)
    assert (root / "one.html").read_text() == (root / "two.html").read_text()


def test_report_leads_with_the_decision_and_explains_blocking_checks(demo_data, root):
    runs = sorted((demo_data / "gate/runs").glob("candidate-*/run.json"))
    d = check(root, runs, demo_data / "gate/policy.yaml", write_back=False)
    html = (root / "release.html").read_text()
    assert html.index("Release candidate-a") < html.index("How each candidate did")
    for run in d.runs:  # each blocked candidate's failures (else its unclear checks), in words
        fails = [v for v in run.verdicts if v.status == "fail"]
        for v in (fails or [v for v in run.verdicts if v.status == "inconclusive"])[:2]:
            assert escape(explain(v), quote=True) in html
    assert "Too close to call on" in html  # candidate-d is inconclusive
    # the statistics and the audit record stay on the page, collapsed
    assert '<details class="more" id="exact">' in html
    assert '<details class="more" id="audit">' in html and d.signature.value in html


@pytest.mark.parametrize(
    ("threshold", "delta", "expected", "words"),
    [
        ("≥ 0.85", None, Limits(False, 0.85, None), "at least 85%"),
        ("≥ 0.1 and ≤ 0.9", None, Limits(False, 0.1, 0.9), "between 10% and 90%"),
        (
            "Δ ≥ -0.01 vs baseline (0.938)",
            -0.02,
            Limits(True, -0.01, None),
            "at most 1 point lower",
        ),
        ("Δ ≥ 0.02 vs baseline (0.5)", 0.01, Limits(True, 0.02, None), "at least 2 points higher"),
        ("Δ ≥ -0.01 and Δ ≤ 0.03 vs baseline (0.9)", 0.0, Limits(True, -0.01, 0.03), None),
        ("accuracy Δ ≥ -0.01 vs baseline on task *", None, Limits(True, -0.01, None), None),
    ],
)
def test_report_reads_every_threshold_shape(threshold, delta, expected, words):
    """The report reads rules back from rules.py's threshold text; pin every shape it emits."""
    v = Verdict(
        rule_id="R1", metric="accuracy", task="t", observed=0.9, threshold=threshold,
        status="pass", reason="", delta=delta,
    )  # fmt: skip
    assert limits_of(v) == expected
    if words:
        assert requirement("accuracy", expected) == words


def test_report_words_system_and_decimal_metrics():
    lat = Verdict(
        rule_id="R5", metric="p95_latency_ms", task=None, observed=619.0, threshold="≤ 500",
        status="fail", reason="",
    )  # fmt: skip
    assert explain(lat) == "p95 latency is 619 ms; the maximum is 500 ms."
    auc = Verdict(
        rule_id="R3", metric="pr_auc", task="t", observed=0.946, ci95=[0.926, 0.961],
        threshold="Δ ≥ -0.02 vs baseline (0.976)", status="inconclusive", reason="",
        baseline_value=0.976, delta=-0.03, delta_ci95=[-0.048, -0.016],
    )  # fmt: skip
    assert explain(auc) == (
        "PR-AUC is 0.030 below the baseline; the allowed drop is 0.02, and the 95% range "
        "(0.048 below to 0.016 below) crosses that limit."
    )


def test_old_report_format_is_flagged_and_render_restores_it(demo_data, root):
    runs = sorted((demo_data / "gate/runs").glob("candidate-*/run.json"))
    gate_check(runs, demo_data / "gate/policy.yaml", root / "release.html", write_back=False)
    page = (root / "release.html").read_text()
    old = re.sub(r'<meta name="modelgate-report-format"[^>]*>\n', "", page)
    (root / "old.html").write_text(old)  # a format-1 page: same decision, older layout
    ok, notes = verify(root / "old.html")
    assert not ok and any("report format 1" in n and "gate render" in n for n in notes)
    res = cli("gate", "render", root / "old.html")
    assert "report format" in res.output
    assert (root / "old.html").read_text() == page
    assert verify(root / "old.html")[0]
    cli("gate", "render", root / "release.json", "--out", root / "from-json.html")
    assert (root / "from-json.html").read_text() == page


def test_lens_caveats_merge_similar_failures():
    def pert(name, kind, **params):
        return PerturbationInfo(name=name, kind=kind, description="", params=params)

    perts = [
        pert("abstain_1", "abstention", rate=0.01),
        pert("abstain_5", "abstention", rate=0.05),
        pert("temperature_0.5", "calibration_shift", temperature=0.5),
        pert("temperature_2", "calibration_shift", temperature=2.0),
        pert("minority_shift", "subgroup_shift", compress=0.5, flip=0.1),
    ]
    assert _plain_failures(perts) == (
        "refuses to answer up to 5% of inputs, becomes over- or underconfident or gets worse "
        "only on its smallest group of examples"
    )
    assert _plain_failures(perts[2:3]) == "becomes overconfident"


def test_caveats_carry_forward_evalpack_lint(demo_data, root):
    a = write_run(root, "a", {"accuracy": (0.9, (0.88, 0.92))})
    pack = {
        "schema_version": "1.0",
        "dataset_ref": "d.json",
        "tasks": [{"id": "sentiment"}],
        "judge_calibration": {
            "agreement": 0.7,
            "cohen_kappa": 0.41,
            "n": 60,
            "judge": "stub",
            "task_id": "sentiment",
            "flagged": True,
            "notes": ["Cohen's kappa 0.41 < 0.6"],
        },
        "lint": {
            "flags": ["label noise: ~11% of 'sentiment' labels contradict ..."],
            "label_noise_est": 0.11,
        },
        "contamination": {"overlap_ratio": 0.0, "n_eval": 300},
    }
    (root / "evalpack.json").write_text(json.dumps(pack))
    pol = write_policy(root, ["{ metric: accuracy, min: 0.85 }"], baseline=None)
    d = check(root, [a], pol, evalpack_path=root / "evalpack.json")
    sources = [(c.source, c.severity) for c in d.caveats]
    assert ("probe lint", "warn") in sources and ("probe judge", "warn") in sources
    assert any("no train/eval contamination" in c.message for c in d.caveats)
    assert any(i.role == "evalpack" for i in d.inputs)


def test_policy_baseline_resolves_next_to_policy_before_cwd(root):
    """An unrelated runs/baseline in the CWD must not shadow the policy's own baseline."""
    pending = write_run(root, "baseline", {})
    data = load(pending)
    data["results"] = []
    pending.write_text(json.dumps(data))  # CWD copy: unevaluated
    pol_dir = root / "policy_home"
    write_run(pol_dir, "baseline", {"accuracy": (0.85, (0.83, 0.87))})
    a = write_run(root / "cands", "a", {"accuracy": (0.9, (0.88, 0.92))})
    pol = pol_dir / "policy.yaml"
    pol.write_text(
        "version: 1\nbaseline: runs/baseline/run.json\nrules:\n"
        "  - { metric: accuracy, relative_to: baseline, min_delta: -0.02 }\n"
    )
    d = check(root, [a], pol)
    assert d.baseline.run_ref.startswith("policy_home/")
    assert d.runs[0].status == "pass"
    # an unevaluated baseline fails relative rules and is called out
    d = check(root, [a], pol, baseline_path=pending)
    assert d.runs[0].status == "fail"
    assert any("has no evaluation results" in c.message for c in d.caveats)
