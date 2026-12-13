"""End-to-end: curate -> probe build -> lens recommend -> forge x4 -> probe grade ->
lens analyze -> gate check, plus cross-process determinism."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import EXAMPLES, FAST_BOOT, FIXED_EPOCH, ROOT, cli, load

from modelgate.artifacts import DatasetManifest, EvalPack, GateDecision, SensitivityReport
from modelgate.gate import verify

RUNS = ["baseline", "candidate-a", "candidate-b", "candidate-c"]


@pytest.fixture(scope="module")
def pipeline(demo_data, tmp_path_factory):
    work = tmp_path_factory.mktemp("pipeline")
    old = Path.cwd()
    os.chdir(work)
    try:
        cli(
            "curate",
            demo_data / "raw",
            "--out",
            "data/dataset.json",
            "--ratios",
            "0.9,0.1,0",
            "--expect",
            demo_data / "raw/ground_truth.json",
        )
        cli(
            "probe",
            "build",
            "data/dataset.json",
            "--tasks",
            EXAMPLES / "tasks",
            "--out",
            "evalpack.json",
            "--bootstrap",
            FAST_BOOT,
        )
        records = Path("data/records.jsonl").read_text().splitlines()
        test_rows = [r for r in map(json.loads, records) if r["split"] == "test"]
        Path("labels.jsonl").write_text(
            "".join(json.dumps({"id": r["id"], "label": r["label"]}) + "\n" for r in test_rows)
        )
        cli(
            "lens",
            "recommend",
            "--task",
            EXAMPLES / "tasks/sentiment.yaml",
            "--labels",
            "labels.jsonl",
            "--out",
            "metrics.json",
        )
        for run in RUNS:
            cli(
                "forge",
                "train",
                "data/dataset.json",
                "--config",
                EXAMPLES / f"configs/{run}.yaml",
                "--run-id",
                run,
                "--out",
                "runs",
                "--evalpack",
                "evalpack.json",
            )
            cli(
                "probe",
                "grade",
                "evalpack.json",
                "--predictions",
                f"runs/{run}/predictions.jsonl",
                "--out",
                f"runs/{run}/graded.json",
                "--bootstrap",
                FAST_BOOT,
            )
        args = []
        for run in RUNS:
            args += ["--predictions", f"runs/{run}/predictions.jsonl"]
        cli(
            "lens",
            "analyze",
            "evalpack.json",
            *args,
            "--out",
            "sensitivity.json",
            "--bootstrap",
            FAST_BOOT,
        )
        gate = cli(
            "gate",
            "check",
            *[f"runs/{r}/run.json" for r in RUNS[1:]],
            "--policy",
            EXAMPLES / "policy.yaml",
            "--sensitivity",
            "sensitivity.json",
            "--report",
            "release.html",
            "--bootstrap",
            FAST_BOOT,
            expect=1,
        )
        yield work, gate
    finally:
        os.chdir(old)


def test_curated_data_is_clean_for_the_eval(pipeline):
    work, _ = pipeline
    m = DatasetManifest.model_validate(load(work / "data/dataset.json"))
    pack = EvalPack.model_validate(load(work / "evalpack.json"))
    assert m.checks.leakage.removed == 8
    assert pack.contamination.n_contaminated == 0  # Curator removed every leaked copy
    assert pack.judge_calibration.n == 60 and pack.judge_calibration.cohen_kappa >= 0.6
    assert load(work / "metrics.json")["primary"] == "pr_auc"


def test_gate_releases_a_and_explains_b_and_c(pipeline):
    work, gate_output = pipeline
    d = GateDecision.model_validate(load(work / "release.json"))
    status = {r.run_id: r for r in d.runs}
    assert d.released == "candidate-a" and d.exit_code == 1 and d.status == "fail"
    assert status["candidate-a"].status == "pass"
    # B: better on every quality metric, fails only the latency budget
    b_fail = [v.metric for v in status["candidate-b"].verdicts if v.status != "pass"]
    assert b_fail == ["p95_latency_ms"]
    # C: accuracy cannot see its regression; PR-AUC can
    c = {(v.rule_id, v.metric): v for v in status["candidate-c"].verdicts}
    assert c[("R2", "accuracy")].status != "fail"
    assert c[("R3", "pr_auc")].status == "fail"
    assert c[("R3", "pr_auc")].ci_method.startswith("paired bootstrap")
    assert c[("R3", "pr_auc")].delta_ci95[1] < -0.02
    pts = {p.run_id: p for p in d.pareto.points}
    assert pts["candidate-c"].dominated and pts["candidate-a"].knee
    assert d.pareto.frontier == ["baseline", "candidate-a", "candidate-b"]
    assert any(c.source == "lens" for c in d.caveats)
    assert "release: candidate-a" in gate_output.output
    ok, notes = verify(work / "release.html")
    assert ok, notes


def test_lens_sees_what_accuracy_misses(pipeline):
    work, _ = pipeline
    sens = SensitivityReport.model_validate(load(work / "sensitivity.json"))
    cell = {(c.perturbation, c.metric): c for c in sens.matrix}
    assert not cell[("minority_shift", "accuracy")].detectable
    assert cell[("minority_shift", "pr_auc")].detectable
    comp = {(c.a, c.b, c.metric): c for c in sens.comparisons}
    assert not comp[("baseline", "candidate-c", "accuracy")].separable
    assert comp[("baseline", "candidate-c", "pr_auc")].separable


def test_runs_were_completed_by_gate(pipeline):
    work, _ = pipeline
    run = load(work / "runs/candidate-a/run.json")
    assert run["evaluation_status"] == "complete"
    assert run["results"][0]["examples_ref"] == "graded.json"
    assert run["evalpack_ref"] == "../../evalpack.json"


def _chain(workdir: Path, data: Path, hashseed: str) -> dict[str, bytes]:
    env = {**os.environ, "PYTHONHASHSEED": hashseed, "SOURCE_DATE_EPOCH": FIXED_EPOCH}
    mg = [sys.executable, "-m", "modelgate.cli"]
    steps = [
        ["curate", str(data / "raw"), "--out", "data/dataset.json", "--ratios", "0.9,0.1,0"],
        [
            "probe",
            "build",
            "data/dataset.json",
            "--tasks",
            str(EXAMPLES / "tasks"),
            "--out",
            "evalpack.json",
            "--bootstrap",
            "50",
        ],
        [
            "forge",
            "train",
            "data/dataset.json",
            "--config",
            str(EXAMPLES / "configs/candidate-c.yaml"),
            "--run-id",
            "c",
            "--out",
            "runs",
        ],
        [
            "probe",
            "grade",
            "evalpack.json",
            "--predictions",
            "runs/c/predictions.jsonl",
            "--out",
            "runs/c/graded.json",
            "--bootstrap",
            "50",
        ],
        [
            "lens",
            "analyze",
            "evalpack.json",
            "-p",
            "runs/c/predictions.jsonl",
            "--out",
            "sensitivity.json",
            "--bootstrap",
            "50",
        ],
    ]
    workdir.mkdir(parents=True)
    for step in steps:
        subprocess.run(mg + step, cwd=workdir, env=env, check=True, capture_output=True)
    names = [
        "data/dataset.json",
        "data/records.jsonl",
        "evalpack.json",
        "runs/c/run.json",
        "runs/c/predictions.jsonl",
        "runs/c/graded.json",
        "sensitivity.json",
    ]
    return {n: (workdir / n).read_bytes() for n in names}


def test_outputs_are_byte_identical_across_processes_and_hash_seeds(demo_data, tmp_path):
    """Same input -> byte-identical output, regardless of Python's string-hash randomisation."""
    first = _chain(tmp_path / "one", demo_data, "1")
    second = _chain(tmp_path / "two", demo_data, "2")
    for name in first:
        assert first[name] == second[name], name


def test_pipeline_script_exists_and_is_wired():
    text = (ROOT / "examples/pipeline.sh").read_text()
    for cmd in (
        "curate",
        "probe build",
        "lens recommend",
        "forge train",
        "probe grade",
        "lens analyze",
        "gate check",
        "gate verify",
    ):
        assert cmd in text
