# Fine-tune a small Llama and gate it with ModelGate

This walkthrough replaces Forge's simulated models with real LoRA fine-tunes of a small
open model. Everything around training stays the same: Curator cleans the data, Probe builds
and grades the eval, Lens picks the metrics, and Gate decides what ships and writes the
signed report.

The `peft` backend is tested end to end (`tests/test_forge_peft.py`) on a tiny Llama built
locally, which goes through the identical code path. It has **not** been run on the real
Llama 3.2 1B weights in this repo's CI: that needs a gated multi-GB download.

## 1. Pick a model

| `base_model` | Size | Access | Why |
|---|---|---|---|
| `meta-llama/Llama-3.2-1B` | 1.24B | gated (Llama 3.2 Community License) | the small Llama |
| `HuggingFaceTB/SmolLM2-360M` | 362M | open, Apache-2.0 | Llama architecture, 3.4× smaller: fastest to iterate, and a useful "is the big one worth it?" comparison |
| `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` | 1.1B | open, Apache-2.0 | drop-in if you can't get Llama access (final 3T-token base checkpoint, safetensors) |

Forge fine-tunes these as **classifiers**: it adds a classification head and trains LoRA
adapters plus that head. The base (non-Instruct) checkpoint is the usual choice; Instruct also
works. For generative tasks, see *Limitations*.

## 2. Install and authenticate

```bash
source .venv/bin/activate
uv pip install -e ".[dev,peft]"   # torch, transformers, peft, accelerate
hf auth login                     # gated models only; opens a browser or takes a token
```

Use `uv pip` if your venv was made by uv: such a venv has no `pip` of its own, so a bare
`pip install` would quietly install into some other Python. In a `python -m venv` venv,
plain `pip` is fine.

For Llama 3.2, open its model page on Hugging Face, fill in the short form and accept the
license. Access is granted per account and can take a while. To check whether you are
approved, fetch only the 1 KB config:

```bash
hf download meta-llama/Llama-3.2-1B config.json   # "Access denied ... requires approval" = still waiting
```

**Not approved yet? Start with open models now.** `examples/real/configs-open/` has the same
experiment on models that need no approval: SmolLM2-360M (baseline and candidate) and
TinyLlama-1.1B. Run it with
`CONFIGS=examples/real/configs-open BASELINE=smollm2-360m-quick` (see step 4).

The device is picked automatically: Apple-silicon **MPS**, NVIDIA **CUDA**, or CPU (slow; use
SmolLM2 there). Weights load in fp32, so a 1B model needs about 5 GB for weights plus
activations. 16 GB or more of (unified) memory is comfortable at `batch_size: 8`,
`max_seq_len: 128`. As a rough estimate, expect minutes per run for a few thousand short
examples on an M-series Mac or a single consumer GPU. The run's `train.log` and CLI output
print the real wall-clock time.

## 3. Prepare your data

Curator reads a directory of JSONL files with one example per line:

```json
{"id": "r-0001", "text": "The lid cracked on day two.", "label": "neg"}
```

- `id` must be unique across all files. `text` is the input, `label` the class name.
- A file named `test.jsonl` (or `eval.jsonl`) is a **frozen test set**: it stays the test
  split, and Curator removes any training copies of it (leakage). Use `RATIOS=0.9,0.1,0` so
  the rest becomes train and val only.
- Without a `test.jsonl`, the default `RATIOS=0.8,0.1,0.1` carves a stratified test split out
  of everything.

No data yet? Fetch SST-2 (binary movie-review sentiment) in this format:

```bash
uv pip install datasets
python examples/real/get_sst2.py --out data/raw --train 3000   # 3000 train rows + 872 test rows
```

Curator finds real problems even in SST-2: in a 3,000-row sample it removed 17 exact and 61
near duplicates and 10 test sentences that had leaked into the training phrases.

The task spec `examples/real/tasks/sentiment.yaml` (the pipeline's default) matches this
format: `text`, `label`, labels `neg`/`pos`. For other tasks, copy it and change
`label_field`, `labels` and `positive_label` (the class you care most about; PR-AUC is
computed for it). It grades by exact match only. The demo's offline stub judge is a lexicon
tuned to the synthetic reviews, and Probe measures it at κ ≈ 0.1 on real text, so it is
left out.

## 4. Run the whole pipeline

```bash
RAW=data/raw RATIOS=0.9,0.1,0 bash examples/real/pipeline.sh
open real-demo/release.html
```

Without Llama access, run the open-model set instead:

```bash
RAW=data/raw RATIOS=0.9,0.1,0 CONFIGS=examples/real/configs-open BASELINE=smollm2-360m-quick \
    bash examples/real/pipeline.sh
```

Measured on an M4 Pro (24 GB) with SST-2 (2,620 training rows after curation), the
`smollm2-360m-quick` run took 45 s to train on MPS (821k of 363M parameters trainable). It
reached accuracy 0.885 [0.864, 0.905] and PR-AUC 0.946, with a p95 latency of 24 ms. The first
run also downloads each model once (about 720 MB for SmolLM2-360M; later runs reuse the
Hugging Face cache).

`pipeline.sh` trains one run per YAML file in `examples/real/configs/` (or `CONFIGS`). The baseline (default
`llama-3.2-1b-quick`) is trained first and is the reference for the policy's relative rules.

| Config | What it tests |
|---|---|
| `llama-3.2-1b-quick` (baseline) | quick LoRA: rank 8 on q/v, 1 epoch |
| `llama-3.2-1b` | more capacity: rank 16 on all attention projections, 2 epochs |
| `llama-3.2-1b-mlp` | LoRA on every linear layer (attention + MLP), lower learning rate |
| `smollm2-360m` | a 3.4× smaller model: is it good enough at a fraction of the latency? |

Environment knobs: `CONFIGS=my/configs`, `BASELINE=<config name>`, `TASKS=my/tasks`,
`POLICY=my/policy.yaml`, `OUT=dir`. `REUSE=1` skips runs that already have a `run.json`, so you
can resume after a failure without retraining.

The same pipeline, step by step (what the script runs):

```bash
modelgate curate data/raw --out data/dataset.json --ratios 0.9,0.1,0
modelgate probe build data/dataset.json --tasks examples/real/tasks --out evalpack.json
modelgate forge train data/dataset.json --config examples/real/configs/llama-3.2-1b.yaml \
    --run-id llama-3.2-1b --out runs --evalpack evalpack.json        # once per config
modelgate probe grade evalpack.json --predictions runs/llama-3.2-1b/predictions.jsonl \
    --out runs/llama-3.2-1b/graded.json                              # once per run
modelgate lens analyze evalpack.json -p runs/llama-3.2-1b-quick/predictions.jsonl \
    -p runs/llama-3.2-1b/predictions.jsonl -p runs/smollm2-360m/predictions.jsonl \
    --out sensitivity.json
modelgate gate check runs/llama-3.2-1b/run.json runs/llama-3.2-1b-mlp/run.json \
    runs/smollm2-360m/run.json --policy examples/real/policy.yaml \
    --baseline runs/llama-3.2-1b-quick/run.json --sensitivity sensitivity.json \
    --report release.html
modelgate gate verify release.html
```

## 5. Read the report

The report reads top to bottom: the decision in a sentence, then one row per candidate with
every check as an icon and a number and a sentence on what held it back, then the
quality-versus-speed chart and anything to check before relying on the result. The exact
statistics and the audit record (input hashes, signature) are collapsed at the end. A report
made by an older ModelGate can be rebuilt in the current layout with
`modelgate gate render release.html`.

- **Verdicts.** Each candidate is compared with the baseline using paired bootstrap deltas on
  the same test examples. A CI that straddles a threshold is *inconclusive*, never a pass.
- **Pareto chart.** `examples/real/policy.yaml` plots PR-AUC against **p95 latency**, because
  a laptop run has no meaningful dollar cost. The knee shows whether the 1B model's quality
  gain is worth its latency over SmolLM2. If you train on rented GPUs, set
  `gpu_usd_per_hour` in the configs and switch the policy to `pareto: { x: total_usd, ... }`.
- **Caveats.** Probe flags an eval set that is too easy (saturation) or contaminated. Lens
  flags metrics in your policy that are blind to some kinds of regression.
- **Expect calibration to bite.** Fine-tuned LLM classifiers are often overconfident: the
  SmolLM2 run above had ECE 0.128, so the policy's `ece ≤ 0.08` rule would fail it. That is the
  gate doing its job. Loosen the rule only if nothing downstream uses the scores as
  probabilities.

The policy's latency budget (p95 ≤ 150 ms) is measured per request **on the machine that ran
`forge train`**. Re-measure on your serving hardware before treating it as an SLO.

## 6. Iterate

Add a YAML file to the configs directory and it becomes a candidate on the next run. The
knobs that matter most:

| Knob | Effect |
|---|---|
| `lora.rank`, `lora.target_modules` | adapter capacity: q/v → all attention → + MLP (`gate_proj`, `up_proj`, `down_proj`) |
| `lr`, `epochs` | the usual trade-off; Gate's relative rules catch the "faster but worse on the rare class" runs |
| `max_seq_len` | truncation length; raise it for long inputs (memory and time grow with it) |
| `batch_size` | lower it if you run out of memory |
| `seed` | keep it fixed when comparing configs; vary it to see run-to-run noise |

## 7. Use the released adapter

```python
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

adapter = "real-demo/runs/llama-3.2-1b/adapter"
labels = ["neg", "pos"]  # the dataset's label names, sorted (Forge's order)
tok = AutoTokenizer.from_pretrained(adapter)  # saved with the pad token Forge configured
base = AutoModelForSequenceClassification.from_pretrained(
    "meta-llama/Llama-3.2-1B",
    num_labels=len(labels),
    id2label=dict(enumerate(labels)),
    label2id={l: i for i, l in enumerate(labels)},
)
base.config.pad_token_id = tok.pad_token_id
model = PeftModel.from_pretrained(base, adapter).eval()  # restores LoRA + trained head

with torch.no_grad():
    probs = model(**tok("The lid cracked on day two.", return_tensors="pt")).logits.softmax(-1)
print(dict(zip(labels, probs[0].tolist())))
```

(A "score.weight MISSING" notice while the base loads is expected: the adapter restores the
trained head. This snippet reproduces Forge's own predictions exactly.)

## Troubleshooting

| Symptom | Fix |
|---|---|
| `BackendUnavailable ... Missing: accelerate` (or torch/peft) | `pip install -e ".[peft]"` |
| 401/403 or "gated repo" from Hugging Face | accept the license on the model page, then `hf auth login` |
| out of memory (MPS or CUDA) | `batch_size: 4`, `max_seq_len: 64`, or start with SmolLM2-360M |
| very slow | you are on CPU; use SmolLM2-360M or a GPU |
| Probe or Gate says "saturated" | your eval is too easy to separate the candidates; use harder or more data |

## Limitations

- **Classification only.** The `peft` backend trains a sequence-classification head. Generative
  tasks (summaries, answers) would need an SFT wrapper (e.g. `trl.SFTTrainer`) and Probe's
  generation graders; neither is wired up yet.
- **Not byte-identical.** Real runs are reproducible up to accelerator nondeterminism. Latency
  and wall-clock time are measured on your machine.
- **fp32 weights.** No quantisation or mixed precision yet. It is simple and portable, but
  uses more memory than necessary.
