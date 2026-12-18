# ModelGate

ModelGate decides whether a fine-tuned model should ship, and shows its work. It is five small
tools that each solve one release-engineering problem on their own: dataset hygiene,
evaluation suites, metric choice, reproducible fine-tuning and release policy. They compose
only through versioned JSON artifacts. Everything runs offline, deterministically and on a
CPU. The full demo, from raw data to a signed release report, takes about 6 seconds.

```bash
pip install -e ".[dev]"
pytest                          # 123 tests, ~10 s, no network, no GPU
bash examples/pipeline.sh       # end-to-end demo -> demo/release.html
```

## The problem

Bad models reach production through gaps between steps, not through one dramatic bug:

- **The data was dirty.** Duplicates overweighted some examples, customer emails sat in the
  training set, and a few dozen benchmark examples leaked into training, so every eval score
  was inflated.
- **The eval couldn't tell models apart.** Every candidate scored 99% on one task. One label
  in ten was wrong. The LLM judge preferred whichever answer came first.
- **The gate watched the wrong number.** On a 75/25 task, a new model lost a third of its
  precision on the rare class while accuracy moved less than its own confidence interval.
- **Nobody could say what shipped.** The config, data hash and seed of the released adapter
  were in someone's notebook.
- **The decision was made on point estimates.** 0.858 "passed" a 0.85 floor even though its
  CI was [0.836, 0.879].

ModelGate makes each gap a measured, versioned artifact with numbers attached, never "looks
good".

## Five standalone tools

Each module has its own README with commands, sample output and limitations. Each one runs
without the others: it reads fixture artifacts as happily as artifacts produced by its
neighbours.

| Module | Elevator pitch | Command | Reads → writes |
|---|---|---|---|
| [**Curator**](modelgate/curator/README.md) | A dataset hygiene tool: exact and near dedupe, PII scrub, train/eval leakage check and seeded stratified splits, with a manifest that counts every problem it found. | `modelgate curate raw/ --out dataset.json` | raw JSONL → `dataset.json` + `records.jsonl` |
| [**Probe**](modelgate/probe/README.md) | pytest for models: YAML eval specs, pluggable graders (exact + LLM judge), judge calibration with bias checks, and eval-set lint for saturation, label noise, redundancy, small n and contamination. | `modelgate probe build dataset.json --tasks tasks/ --out evalpack.json`<br>`modelgate probe grade evalpack.json --predictions p.jsonl --out graded.json` | dataset + task YAML → `evalpack.json`; predictions → `graded.json` |
| [**Lens**](modelgate/lens/README.md) | Which metric should I trust? A task-aware metric recommender plus perturbation analysis that shows which metrics actually move when a model regresses, and which ones separate candidates. | `modelgate lens recommend --task t.yaml --labels l.jsonl --out metrics.json`<br>`modelgate lens analyze evalpack.json --predictions p.jsonl --out sensitivity.json` | labels/predictions → `metrics.json`, `sensitivity.json` |
| [**Forge**](modelgate/forge/README.md) | One-command reproducible fine-tuning: config in, checkpoint plus a complete run record out. Byte-identical reruns on the mock backend; real LoRA via a lazily imported transformers + peft backend. | `modelgate forge train dataset.json --config c.yaml --run-id a --out runs/` | dataset + config → `runs/<id>/run.json`, predictions, loss curve, log, adapter |
| [**Gate**](modelgate/gate/README.md) | A release policy engine: CI-aware pass / fail / inconclusive per rule with reasons, a cost/quality Pareto frontier with its knee, and a signed, self-contained HTML release report. Exit codes 0/1/2 drop straight into CI. | `modelgate gate check runs/*/run.json --policy policy.yaml --report release.html` | runs + policy (+ evidence) → `release.html`, `release.json` |

### How they compose

```
 raw JSONL ──curate──▶ dataset.json ──probe build──▶ evalpack.json ──────────────┐
                           │                             │                        │
                           │                 lens recommend (labels → metrics)    │
                           ▼                             ▼                        ▼
                     forge train ──▶ runs/<id>/run.json + predictions ──probe grade──▶ graded.json
                                                  │                                    │
                                      lens analyze (predictions → sensitivity.json)    │
                                                  ▼                                    ▼
                                        gate check (runs + policy + evidence) ──▶ release.html / .json
```

- **Artifacts are the only interface.** The contracts are pydantic models in
  `modelgate/artifacts/` (dataset, evalpack, run, predictions, graded, metrics,
  sensitivity, policy, release). They double as JSON Schema: `modelgate schema export --out
  schemas/`. Every artifact carries `schema_version: "1.0"`. Readers keep unknown fields, so
  contracts can grow without breaking older tools.
- **No module imports another.** Modules may import only `modelgate.artifacts` and a small
  shared kernel, `modelgate.common` (deterministic IO, RNG, text overlap, metrics and
  bootstrap). `tests/test_architecture.py` enforces this with an AST scan. The root
  `modelgate/cli.py` only mounts each module's CLI, and each module also runs alone as
  `python -m modelgate.<module>`.
- **Numbers over claims.** Every metric estimate carries a bootstrap 95% CI (1000 percentile
  resamples). Comparisons between models on the same examples use paired bootstrap deltas.

## The combined pipeline

`examples/pipeline.sh` runs the whole story on generated product-review data (`examples/sample_data.py`,
fixed seed, 1,431 raw records). The task is binary sentiment, ~27% negative, and the negative
reviews are what support acts on.

```bash
bash examples/pipeline.sh
```

| Step | Command | What it contributes |
|---|---|---|
| 1 | `modelgate curate fixtures/raw --out data/dataset.json --ratios 0.9,0.1,0 --expect ...` | removes injected duplicates, PII and 8 leaked benchmark copies; counts match ground truth exactly |
| 2 | `modelgate probe build data/dataset.json --tasks examples/tasks --out evalpack.json` | builds the eval suite and calibrates the LLM judge (κ 0.83); lint is clean and contamination is 0/300, because Curator removed the leaks |
| 3 | `modelgate lens recommend --task examples/tasks/sentiment.yaml --labels ...` | 73/27 imbalance → **PR-AUC primary, accuracy "avoid"**, ECE for calibration |
| 4 | `modelgate forge train ... --run-id {baseline,candidate-a,candidate-b,candidate-c}` | production baseline + three candidates (configs in `examples/configs/`) |
| 5 | `modelgate probe grade evalpack.json --predictions runs/<id>/predictions.jsonl ...` | per-run metrics with CIs + per-example evidence |
| 6 | `modelgate lens analyze evalpack.json -p runs/*/predictions.jsonl --out sensitivity.json` | proves accuracy is blind to a minority-class regression; shows which metrics separate which candidates |
| 7 | `modelgate gate check runs/candidate-*/run.json --policy examples/policy.yaml --sensitivity sensitivity.json --report release.html` | verdicts, Pareto, signed report; `gate verify release.html` checks it |

## The demo output, and the Pareto story

The four runs, as graded by Probe on the 300-example frozen test set. Gate's verdicts come from
`examples/policy.yaml`: accuracy ≥ 0.80, no accuracy or PR-AUC regression beyond −0.02 vs
baseline, ECE ≤ 0.10 and p95 latency ≤ 500 ms.

| run | config | accuracy | PR-AUC (neg) | ECE | cost | p95 | verdict |
|---|---|---|---|---|---|---|---|
| baseline | production adapter: 1B, LoRA r4, 1 epoch | 0.840 [0.797, 0.880] | 0.792 [0.705, 0.871] | 0.037 | $0.11 | 100 ms | reference |
| **candidate-a** | 1B, r16, 3 epochs | 0.900 [0.867, 0.933] | 0.887 [0.829, 0.936] | 0.023 | $0.34 | 106 ms | **pass → released** |
| candidate-b | **7B**, r64, 3 epochs | 0.940 [0.910, 0.967] | 0.960 [0.930, 0.983] | 0.013 | $8.70 | **619 ms** | fail (latency) |
| candidate-c | A with a **10× learning rate** | 0.843 [0.803, 0.880] | **0.639** [0.559, 0.753] | 0.034 | $0.34 | 102 ms | **fail (PR-AUC)** |

```text
candidate-c  FAIL  (evidence: graded.json)
  [        PASS] R1 accuracy[sentiment] = 0.843 [0.803, 0.880] | ≥ 0.8
  [INCONCLUSIVE] R2 accuracy[sentiment] = 0.843 [0.803, 0.880] | Δ ≥ -0.02 vs baseline (0.840)
                 Δ +0.003, 95% CI [-0.037, +0.050] vs baseline 0.840: CI straddles the threshold, so the change cannot be confirmed
  [        FAIL] R3 pr_auc[sentiment] = 0.639 [0.559, 0.753] | Δ ≥ -0.02 vs baseline (0.792)
                 Δ -0.153, 95% CI [-0.246, -0.044] vs baseline 0.792: entire CI violates Δ ≥ -0.02

Pareto (total_usd vs pr_auc on sentiment, x log): frontier baseline -> candidate-a -> candidate-b; knee candidate-a; dominated candidate-c
release: candidate-a (select: knee)
exit code 1: at least one candidate failed
ok: SHA-256 digest valid (integrity only; set MODELGATE_SIGNING_KEY to sign)
ok: report body matches the signed decision byte-for-byte
```

How to read it:

1. **Candidate C is the trap.** Its accuracy (0.843) matches production (0.840), so an
   accuracy-only gate ships it. Its PR-AUC on the negative class dropped by 0.153, and the
   paired 95% CI [−0.246, −0.044] excludes "no regression". The 10× learning rate collapsed the
   model's confidence on exactly the rare class support cares about. Lens predicted this
   before any candidate was trained: on the baseline's predictions, `minority_shift` moves
   accuracy −0.017 (0.4× its CI half-width, indistinguishable from noise) and PR-AUC −0.172
   (2.1×). It also shows that, of all candidate pairs, accuracy cannot separate baseline from
   C while PR-AUC separates every pair.
2. **Candidate B is the best model and still fails.** It wins every quality metric but its p95
   latency (619 ms) breaks the 500 ms serving budget. It sits at the expensive end of the
   frontier: 25× the cost of A for +0.07 PR-AUC.
3. **Candidate A is the knee.** On the cost/quality frontier (baseline → A → B, with C
   dominated), A gives the largest quality gain per unit of normalised (log) cost. It is the
   only candidate that passes every rule, so `select: knee` releases it.
4. **Caveats travel with the decision.** The report carries Probe's judge calibration
   (agreement 0.92, κ 0.83, no position or verbosity bias), the contamination check (0/300)
   and Lens's warning: *no metric in this policy detects 1–5% abstention at n = 300*. That
   points to a gap in the policy rather than the model.

`demo/release.html` is a single offline file. It has a summary banner, the candidates table,
the Pareto chart (log cost axis, CI bars, frontier, dashed threshold at baseline − 0.02,
released candidate highlighted, hover and keyboard tooltips, table view), per-rule verdict
tables with reasons, the caveats, and input hashes plus the signature.

## Fine-tuning a real model

To run the same pipeline on real LoRA fine-tunes of a small open model (Llama 3.2 1B,
SmolLM2-360M, TinyLlama), follow [`examples/real/README.md`](examples/real/README.md):

```bash
pip install -e ".[dev,peft]"
RAW=data/raw RATIOS=0.9,0.1,0 bash examples/real/pipeline.sh     # -> real-demo/release.html
```

## Determinism and testing

- Every artifact is byte-identical for identical input. The only time-varying field is
  `created_at`, which honours `SOURCE_DATE_EPOCH`. All randomness comes from int-seeded
  MT19937 or SHA-256 of `(seed, name, id)`, never from Python's hash randomisation.
  `tests/test_pipeline.py` runs the pipeline in two processes with different
  `PYTHONHASHSEED` values and compares bytes.
- 123 tests cover every acceptance criterion:
  - Curator counts equal injected ground truth.
  - Probe lint flags a saturated set and a 10%-noise set, and calibration catches a
    position-biased judge.
  - Lens: accuracy is insensitive and PR-AUC sensitive under minority-subset degradation.
  - Forge: three configs differ in expected ways and reruns are byte-identical.
  - Gate: pass, fail, relative-delta fail, wildcard, inconclusive, exit codes, and tamper
    detection.
- `ruff check .` is clean. Dependencies are typer, pydantic and pyyaml (pinned), with pytest
  and ruff for dev; the reasons are in `DECISIONS.md`.

## Repository layout

```
modelgate/
  artifacts/   pydantic contracts (the only thing modules share)
  common/      shared kernel: io, rng, text overlap, metrics + bootstrap, tables
  curator/  probe/  lens/  forge/  gate/     one standalone tool each, with its own README
  cli.py       mounts each module's CLI under `modelgate`
examples/
  sample_data.py   seeded generator for every fixture (writes examples/data/)
  tasks/  configs/  probe_demo/  policy.yaml  pipeline.sh
tests/          one test file per module + architecture + end-to-end pipeline
DECISIONS.md    every judgement call made while building this, one line of rationale each
```

## Limitations

- **The demo models are simulated.** Forge's mock backend turns configs into quality, cost
  and latency through documented rules and a calibrated score simulator. Its job is to make
  the pipeline run anywhere and the trade-offs visible, not to predict real fine-tuning
  outcomes. For real models, the `peft` backend runs actual LoRA fine-tunes. It is tested end
  to end on a tiny local Llama, but not on full-size weights. See
  [`examples/real/README.md`](examples/real/README.md).
- **The LLM judge is a stub.** `StubJudge` is a deterministic lexicon or reference judge for
  tests and demos. Real use means plugging in an API-backed judge through the `Judge`
  protocol, after which the calibration numbers are the ones that matter.
- **Lexical overlap only.** Dedupe, leakage and contamination detect copies and near-copies,
  not paraphrases. PII detection is precise rather than exhaustive (emails, NANP phones,
  gazetteer names).
- **Classification first.** Perturbation analysis and paired deltas cover classification and
  ordinal tasks. Multilabel and generation tasks get recommendations, grading and absolute
  rules, but no perturbation matrix.
- **System metrics are point measurements.** Latency and cost rules have no CI.
- **Signing is HMAC** (or a bare digest without a key): it proves integrity and key
  possession, not identity.
