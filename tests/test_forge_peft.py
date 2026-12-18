"""Forge's real LoRA backend end to end, on a tiny Llama built locally (no download).

Runs only where the optional training stack is installed (`pip install -e ".[peft]"`);
otherwise every test here is skipped. Same architecture and tokenizer quirks as Llama 3.2
(no pad token), so it exercises exactly the code path a real small Llama takes.
"""

from __future__ import annotations

import json

import pytest
from conftest import cli, load

for _module in ("torch", "transformers", "peft", "accelerate"):
    pytest.importorskip(_module)

from modelgate.artifacts import GradedReport  # noqa: E402
from modelgate.common.io import read_jsonl  # noqa: E402
from modelgate.forge import LoraSettings, TrainConfig, train_run  # noqa: E402


@pytest.fixture(scope="module")
def tiny_llama(demo_data, tmp_path_factory):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    out = tmp_path_factory.mktemp("tiny-llama")
    texts = [r["text"] for r in read_jsonl(demo_data / "dataset/records.jsonl")]
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=["<unk>", "</s>"]))
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="</s>"
    ).save_pretrained(out)  # no pad token, like Llama
    cfg = LlamaConfig(
        vocab_size=tok.get_vocab_size(),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        eos_token_id=tok.token_to_id("</s>"),
    )
    LlamaForCausalLM(cfg).save_pretrained(out)
    return out


def test_peft_backend_fine_tunes_a_llama_and_writes_a_complete_run(
    tiny_llama, demo_data, tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = TrainConfig(
        base_model=str(tiny_llama),
        backend="peft",
        lora=LoraSettings(rank=4, alpha=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
        lr=3e-3,
        epochs=1,
        batch_size=32,
        max_seq_len=48,
        seed=7,
        gpu_usd_per_hour=1.0,
    )
    run = train_run(demo_data / "dataset/dataset.json", cfg, "tiny", tmp_path)
    run_dir = tmp_path / "tiny"

    assert run.model.backend == "peft" and run.evaluation_status == "pending"
    assert (run_dir / "adapter/adapter_model.safetensors").exists()
    assert load(run_dir / "adapter/adapter_config.json")["r"] == 4
    assert not (run_dir / "hf").exists()  # Trainer scratch dir cleaned up
    info = run.backend_info
    assert 0 < info["trainable_params"] < info["total_params"]
    curve = load(run_dir / "loss_curve.json")
    assert curve["train"][0]["train_loss"] > curve["train"][-1]["train_loss"]  # it learned
    assert curve["val"] and run.training.steps == 25  # 800 train rows / batch 32, 1 epoch

    preds = read_jsonl(run_dir / "predictions.jsonl")
    assert len(preds) == 400
    for p in preds[:20]:
        assert p["prediction"] in {"neg", "pos"} and p["latency_ms"] > 0
        assert abs(sum(p["scores"].values()) - 1) < 1e-3
    assert 0 < run.latency.mean_ms <= run.latency.p95_ms
    assert run.cost.train_usd >= 0

    # the run plugs straight into the rest of ModelGate
    graded = tmp_path / "tiny/graded.json"
    cli(
        "probe",
        "grade",
        demo_data / "lens/evalpack.json",
        "--predictions",
        run_dir / "predictions.jsonl",
        "--out",
        graded,
        "--bootstrap",
        "50",
    )
    report = GradedReport.model_validate(json.loads(graded.read_text()))
    assert report.run_id == "tiny" and report.missing == {"sentiment": 0}
    assert report.results[0].metrics["accuracy"].ci95 is not None
