"""Forge: reproducible (mock) fine-tuning runs and complete run records."""

from __future__ import annotations

import builtins
import subprocess
import sys

import pytest
from conftest import EXAMPLES, cli, load

from modelgate.artifacts import Run
from modelgate.common import metrics as M
from modelgate.common.evaldata import load_dataset, load_predictions
from modelgate.forge import BackendUnavailable, TrainConfig, get_backend, load_config, train_run

CONFIGS = ["baseline", "candidate-a", "candidate-b", "candidate-c"]


@pytest.fixture(scope="module")
def trained(demo_data, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    runs = {
        c: train_run(demo_data / "dataset/dataset.json", EXAMPLES / f"configs/{c}.yaml", c, out)
        for c in CONFIGS
    }
    return out, runs


def _quality(demo_data, run_dir):
    _, records = load_dataset(demo_data / "dataset/dataset.json")
    golds = [(r["id"], r["label"], None) for r in records if r["split"] == "test"]
    preds = load_predictions(run_dir / "predictions.jsonl")
    data, missing = M.build_cls_data(golds, preds, ["neg", "pos"], positive_label="neg")
    assert missing == 0
    return {m: M.compute(m, data) for m in ("accuracy", "pr_auc", "ece")}


def test_run_directory_is_complete_and_pending_evaluation(trained):
    out, runs = trained
    run_dir = out / "candidate-a"
    for name in (
        "run.json",
        "predictions.jsonl",
        "loss_curve.json",
        "train.log",
        "adapter/adapter_config.json",
        "adapter/adapter_model.mock",
    ):
        assert (run_dir / name).exists(), name
    run = Run.model_validate(load(run_dir / "run.json"))
    assert run.evaluation_status == "pending" and run.results == []
    assert run.model.backend == "mock" and run.model.config["lora"]["rank"] == 16
    assert run.training.loss_curve_ref == "loss_curve.json"
    assert run.training.dataset_ref.endswith("dataset/dataset.json")
    assert run.latency.p95_ms > run.latency.mean_ms > 0
    curve = load(run_dir / "loss_curve.json")
    assert curve["train"][0]["train_loss"] > curve["train"][-1]["train_loss"]
    assert len(curve["val"]) == 3


def test_three_candidates_differ_in_expected_ways(trained, demo_data):
    """Acceptance: bigger model -> better, costlier, slower; 10x lr -> unstable, worse
    minority-class ranking at the same cost; and every rerun is reproducible."""
    out, runs = trained
    q = {c: _quality(demo_data, out / c) for c in CONFIGS}
    a, b, c = runs["candidate-a"], runs["candidate-b"], runs["candidate-c"]
    # B: 7B base model, rank 64
    assert q["candidate-b"]["pr_auc"] > q["candidate-a"]["pr_auc"]
    assert q["candidate-b"]["accuracy"] > q["candidate-a"]["accuracy"]
    assert b.cost.train_usd > 10 * a.cost.train_usd
    assert b.latency.p95_ms > 500 > a.latency.p95_ms
    # C: identical to A except a 10x learning rate
    assert c.cost.train_usd == a.cost.train_usd
    assert abs(c.latency.p95_ms - a.latency.p95_ms) < 10
    assert q["candidate-a"]["pr_auc"] - q["candidate-c"]["pr_auc"] > 0.1
    assert c.training.final_loss > a.training.final_loss
    assert c.backend_info["profile"]["instability"] > 0 == a.backend_info["profile"]["instability"]
    # A improves on the baseline adapter (rank 4, 1 epoch)
    assert q["candidate-a"]["pr_auc"] > q["baseline"]["pr_auc"]
    assert runs["baseline"].training.steps < a.training.steps


def test_rerun_is_byte_identical(trained, demo_data, tmp_path):
    out, _ = trained
    train_run(
        demo_data / "dataset/dataset.json",
        EXAMPLES / "configs/candidate-c.yaml",
        "candidate-c",
        tmp_path,
    )
    for name in (
        "run.json",
        "predictions.jsonl",
        "loss_curve.json",
        "train.log",
        "adapter/adapter_config.json",
        "adapter/adapter_model.mock",
    ):
        assert (tmp_path / "candidate-c" / name).read_bytes() == (
            out / "candidate-c" / name
        ).read_bytes(), name


def test_seed_changes_noise_but_not_profile(demo_data, tmp_path):
    cfg = load_config(EXAMPLES / "configs/candidate-a.yaml")
    other = cfg.model_copy(update={"seed": cfg.seed + 1})
    assert other.config_hash() != cfg.config_hash()
    r1 = train_run(demo_data / "dataset/dataset.json", cfg, "s1", tmp_path)
    r2 = train_run(demo_data / "dataset/dataset.json", other, "s2", tmp_path)
    p1 = (tmp_path / "s1/predictions.jsonl").read_text()
    p2 = (tmp_path / "s2/predictions.jsonl").read_text().replace('"s2"', '"s1"')
    assert p1 != p2
    assert r1.backend_info["profile"] == r2.backend_info["profile"]
    q1, q2 = _quality(demo_data, tmp_path / "s1"), _quality(demo_data, tmp_path / "s2")
    assert abs(q1["accuracy"] - q2["accuracy"]) < 0.05


def test_config_hash_ignores_notes_and_rejects_typos():
    cfg = TrainConfig(base_model="small-llm-1b")
    assert cfg.model_copy(update={"notes": "x"}).config_hash() == cfg.config_hash()
    with pytest.raises(ValueError):
        TrainConfig.model_validate({"base_model": "small-llm-1b", "learning_rate": 1e-4})


def test_unknown_base_model_for_mock(demo_data, tmp_path):
    with pytest.raises(ValueError, match="mock backend knows base models"):
        train_run(
            demo_data / "dataset/dataset.json", TrainConfig(base_model="gpt-x"), "x", tmp_path
        )


def test_mock_backend_never_imports_the_training_stack(demo_data, tmp_path):
    """Checked in a fresh interpreter: other tests may legitimately import torch."""
    script = (
        "import sys\n"
        "from modelgate.forge import train_run\n"
        f"train_run({str(demo_data / 'dataset/dataset.json')!r}, "
        f"{str(EXAMPLES / 'configs/candidate-a.yaml')!r}, 'a', {str(tmp_path)!r})\n"
        "print(sorted({'torch', 'transformers', 'peft', 'accelerate'} & set(sys.modules)))\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_peft_backend_reports_missing_dependencies(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers", "peft", "accelerate"}:
            raise ImportError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(BackendUnavailable, match=r"pip install -e '\.\[peft\]'"):
        get_backend("peft")
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("tpu")


def test_cli_train(demo_data, tmp_path):
    res = cli(
        "forge",
        "train",
        demo_data / "dataset/dataset.json",
        "--config",
        EXAMPLES / "configs/candidate-b.yaml",
        "--run-id",
        "cand-b",
        "--out",
        tmp_path,
    )
    assert "pending evaluation" in res.output and "cand-b" in res.output
    run = Run.model_validate(load(tmp_path / "cand-b/run.json"))
    assert run.model.base == "base-llm-7b"
