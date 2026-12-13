# Forge: reproducible fine-tuning

## Elevator pitch

> Forge is one-command, reproducible fine-tuning: you give it a dataset and a YAML config,
> and it writes a checkpoint plus a complete run record. Same config and seed give a
> byte-identical run, and the record captures everything needed to explain a result: config
> hash, data hash, loss curve, cost, latency and predictions. A deterministic mock backend
> runs anywhere in seconds; the same command with `backend: peft` runs a real LoRA fine-tune.

## The problem

"Which settings produced the model we shipped?" should have a one-line answer. Fine-tuning
scripts tend to scatter that across notebooks, environment variables and the memory of
whoever ran them. Forge makes a run a pure function of (config, dataset). Its output
directory is a self-describing record that any other tool can read without asking anyone.

## Commands

```bash
python examples/sample_data.py

modelgate forge train examples/data/dataset/dataset.json \
    --config examples/configs/candidate-a.yaml --run-id candidate-a --out runs/

# the four demo configs
for c in baseline candidate-a candidate-b candidate-c; do
  modelgate forge train examples/data/dataset/dataset.json \
      --config examples/configs/$c.yaml --run-id $c --out runs/
done
```

`--backend peft` overrides the config's backend. `--evalpack evalpack.json` records which
eval suite will judge the run.

## Sample output

```text
$ modelgate forge train examples/data/dataset/dataset.json --config examples/configs/candidate-c.yaml --run-id candidate-c --out runs/
Forge train - run 'candidate-c' (mock backend, config a6b268074eb2e6a6)
base small-llm-1b | LoRA r=16 alpha=32 dropout=0.05 | lr 0.002 | 3 epochs | batch 16 | seed 7
steps 150 | final train loss 0.5618
simulated profile: separation 2.25 (minority 1.69), sharpness 1.98, instability 0.7
predictions on 'test' | latency mean 63.18 ms, p95 102.16 ms
cost: train $0.2726, eval $0.0029
metrics: pending evaluation -> modelgate probe grade <evalpack.json> --predictions runs/candidate-c/predictions.jsonl --out runs/candidate-c/graded.json
wrote runs/candidate-c/run.json, predictions.jsonl, loss_curve.json, train.log, adapter/
```

On the demo dataset (400 test reviews, 25% negative), the four configs differ in the ways the
config implies:

| run | config | accuracy | PR-AUC (neg) | train $ | p95 ms | final loss |
|---|---|---|---|---|---|---|
| baseline | 1B, rank 4, 1 epoch | 0.838 | 0.681 | 0.09 | 97 | 0.47 |
| candidate-a | 1B, rank 16, 3 epochs | 0.892 | 0.834 | 0.27 | 105 | 0.33 |
| candidate-b | **7B**, rank 64, 3 epochs | 0.932 | 0.919 | **6.95** | **622** | 0.13 |
| candidate-c | A with **10× learning rate** | 0.818 | **0.650** | 0.27 | 102 | **0.56** (spiky) |

(Quality numbers come from `modelgate probe grade`. Forge itself only writes predictions, and
metrics stay `pending` until an evaluator fills them in.)

## Run directory

```
runs/<run_id>/
  run.json            Run: model + full config, config_hash, dataset ref + sha256, cost,
                      latency, refs below; evaluation_status "pending", results []
  predictions.jsonl   {"id", "prediction", "scores", "latency_ms", "run_id"} per predict-split example
  loss_curve.json     {"train": [{"step", "epoch", "train_loss", "lr"}], "val": [{"epoch", "val_loss"}]}
  train.log           plain-text log (no timestamps, so reruns diff cleanly)
  adapter/            adapter_config.json + weights (mock: a digest file; peft: real safetensors)
```

## Config

```yaml
base_model: small-llm-1b      # mock knows tiny-llm-125m, small-llm-1b, base-llm-7b; peft: any HF id
backend: mock                 # mock | peft
lora: { rank: 16, alpha: 32, dropout: 0.05, target_modules: [q_proj, v_proj] }
lr: 2.0e-4
epochs: 3
batch_size: 16
seed: 7
predict_split: test
notes: free text (excluded from the config hash)
```

Unknown keys are rejected. `config_hash` is the first 16 hex characters of the SHA-256 of the
canonical JSON config, excluding `notes`.

## How the mock backend works

The mock turns a config into a **profile** using explicit, monotone rules, all in
`backends/mock.py` so they are easy to read:

- Base model sets class separation, latency and price. Larger LoRA rank and more epochs (up to
  3) raise separation, and rank adds a little latency.
- A learning rate away from 2e-4 costs separation quadratically in decades. More than ~2×
  above it makes the run **unstable**: the loss curve spikes, confidence on minority-class
  inputs collapses, and scores elsewhere become overconfident. This is a regression that
  accuracy barely registers but PR-AUC and calibration do.
- Scores come from a **calibrated binormal model**,
  `logit_k = mu·[k = gold] + log prior_k + sqrt(mu)·eps_k`. The noise `eps` is mostly shared
  across models (0.8 weight), so hard examples are hard for every model, as in reality.
  Everything is seeded by the config hash and example id, so a rerun is byte-identical and a
  different `seed` changes only the noise draws.

The mock reads gold labels to simulate a model of a given quality. That is what a simulator
does, and it is the only use of the labels.

## Real training (`backend: peft`)

`pip install -e '.[peft]'` installs torch, transformers, peft and datasets. Forge then wraps
`transformers.Trainer` and `peft.get_peft_model` with a sequence-classification head and LoRA
on the attention projections. It adds no training logic of its own. Imports are lazy, so the
project installs and runs without these packages, and asking for `peft` without them fails
fast with the install command. Real runs are reproducible up to GPU nondeterminism. Latency is
measured and cost is `gpu_usd_per_hour × wall-clock`.

## Limitations

- The mock's quality model is a simulation tuned to make the demo's trade-offs visible. It
  is not a predictor of real fine-tuning outcomes.
- The peft path supports classification tasks (sequence classification). Generation tasks
  would need an SFT wrapper, such as `trl.SFTTrainer`.
- The peft path is not exercised in this repository's tests (it needs model weights and a
  training stack). Only its import and error handling are tested.
