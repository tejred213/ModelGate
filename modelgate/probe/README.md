# Probe: pytest for models

## Elevator pitch

> Probe turns a few YAML task specs into a versioned evaluation suite and grades any
> predictions file against it, using exact-match and pluggable LLM-judge graders. Before you
> trust the judge, it checks it against labels and tests it for position and verbosity bias.
> Before you trust the eval set, it lints it for saturation, label noise, redundancy, small n
> and train contamination.

## The problem

An eval suite can look healthy and still be unable to rank models. Every candidate may already
score 99%. One label in ten may be wrong. A sixth of the test set may sit in the training
data. The LLM judge may prefer whichever answer comes first. None of this shows up in an
accuracy number. Probe makes each of these failure modes a measured, reported quantity
attached to the eval suite itself.

## Commands

```bash
python examples/sample_data.py

# Build an evalpack (calibration + lint + contamination); candidates are optional.
modelgate probe build examples/data/probe/dataset.json --tasks examples/probe_demo/tasks \
    --candidates examples/data/probe/candidates/cand-1.jsonl \
    --candidates examples/data/probe/candidates/cand-2.jsonl \
    --candidates examples/data/probe/candidates/cand-3.jsonl \
    --out evalpack.json

# Grade one model's predictions against every task in the evalpack.
modelgate probe grade evalpack.json \
    --predictions examples/data/probe/candidates/cand-1.jsonl --out graded.json
```

`--strict` makes `probe build` exit 1 when any lint flag fires, so it can run as a CI check on
the eval set itself.

## Sample output

The demo eval set *looks* fine: 200 examples, two tasks, a calibrated judge. Probe flags it
anyway:

```text
Probe build - 2 task(s) from examples/probe_demo/tasks
task       type            split  labels                                    graders          metrics
---------  --------------  -----  ----------------------------------------  ---------------  ------------------------
category   classification  test   electronics,fitness,home,kitchen,outdoor  exact            accuracy,f1_macro
sentiment  classification  test   neg,pos                                   exact,llm_judge  accuracy,f1_macro,pr_auc

judge calibration (stub, task 'sentiment', n=60): agreement 0.83, Cohen's kappa 0.67
  position bias: first-slot rate 0.50, order consistency 1.00 -> ok
  verbosity bias: length/score r = +0.00 -> ok

lint: label_noise_est=0.097 (candidate_consensus (3 candidates)), redundancy=0.000, saturated tasks=1
contamination: 30/200 eval examples (overlap_ratio=0.150)
  pe-0002 <- pt-copy-15 (100%): Excellent sleeping bag, very happy. Even the lining is well made. ...

5 flag(s):
  ! saturation: every candidate scores >= 95% accuracy on 'category' (cand-1=0.990, cand-2=0.985, cand-3=0.995); this task cannot separate them
  ! min-n: 'category' class:fitness has n=24 < 30
  ! label noise: ~10% of 'sentiment' labels contradict a unanimous candidate consensus; scores are capped and comparisons blurred
  ! ci-width: 'sentiment' accuracy 95% CI is 0.110 wide (> 0.1); differences below that are noise
  ! contamination: 30/200 eval examples (15.0%) overlap training records (>= 50% of their 8-grams)
```

The generator injected exactly 10% label noise and 30 contaminated examples. Probe recovers
both numbers (an estimated 9.7% and 30/200).

```text
$ modelgate probe grade evalpack.json --predictions .../cand-1.jsonl
task       metric           value [95% CI]        n
---------  ---------------  --------------------  ---
category   accuracy         0.990 [0.975, 1.000]  200
category   f1_macro         0.992 [0.979, 1.000]  200
sentiment  accuracy         0.820 [0.770, 0.870]  200
sentiment  f1_macro         0.802 [0.743, 0.856]  200
sentiment  pr_auc           0.764 [0.665, 0.851]  200
sentiment  judge_pass_rate  0.815 [0.755, 0.865]  200
exact vs judge agreement on 'sentiment': 0.855
```

## Task spec (YAML)

```yaml
id: sentiment
type: classification        # classification | ordinal | multilabel | generation
input_field: text
label_field: label
split: test
labels: [neg, pos]          # optional; inferred from data if omitted (ordinal: low -> high)
positive_label: neg         # class PR-AUC is computed for
graders:
  - type: exact
  - type: llm_judge
    judge: stub             # or "my_pkg.judges:ApiJudge"; `params:` go to its constructor
    rubric: Pass if the label matches the sentiment, taking negation and sarcasm into account.
metrics: [accuracy, f1_macro, pr_auc, ece, brier]
```

Unknown keys are rejected, so a typo fails loudly.

## How it works

**Graders.** `exact` is a case-, whitespace- and punctuation-insensitive match
(order-insensitive for multi-label), and every metric is built on it. `llm_judge` sends
`JudgeRequest(rubric, input, candidate | options, reference, labels)` to any object with
`name` and `judge(request) -> JudgeVerdict(passed, score, choice, rationale)`. The bundled
`StubJudge` is deterministic and offline. On sentiment labels it is a lexicon judge that
negation and sarcasm can fool, so its calibration numbers are realistic. On any other label
set it does reference-guided matching with a fixed, hash-chosen error rate.

**Judge calibration** runs on 60 sampled items by default:
- *Agreement and Cohen's kappa*: half the candidates are the gold label and half are wrong, so
  the true verdict is known. Kappa below 0.6 is flagged.
- *Position bias*: each pairwise question is asked in both option orders. The check fails if
  the first-slot pick rate leaves 0.5 ± 0.1, or if the judge picks the same answer in both
  orders less than 85% of the time.
- *Verbosity bias*: every answer is judged both short and padded with neutral filler. Since
  length is independent of correctness by construction, a length-score correlation with
  |r| > 0.2 is flagged.

**Lint**
| Check | Method |
|---|---|
| saturation | every candidate ≥ 95% on the task's primary metric |
| label noise | among examples where all candidates agree, the share that disagrees with the label (consensus over ≥ 2 candidates). Without candidates: 1 − judge agreement, reported as an upper bound |
| redundancy | share of eval inputs with a near-duplicate (char-5-shingle Jaccard ≥ 0.8) earlier in the split |
| min-n | task n < 100 or any class < 30 |
| CI width | widest bootstrap 95% CI across candidates (or the expected Wilson width), compared against 0.10 |

**Contamination.** An eval example counts as contaminated if a training record is an exact
normalised copy of it, or contains at least 50% of its word 8-grams. The offending (eval id,
train id) pairs are listed.

## Inputs and outputs

| File | Format |
|---|---|
| `dataset.json` + records | Curator's manifest (any JSON that follows the contract works) |
| task specs | YAML, one or more per file, or a directory of them |
| `evalpack.json` | `EvalPack`: tasks, `judge_calibration`, `lint`, `contamination`, params |
| predictions | JSONL `{"id", "prediction", "scores"?, "task_id"?, "latency_ms"?}` |
| `graded.json` | `GradedReport`: per-task metrics with 95% CIs, per-example verdicts, exact-vs-judge agreement, missing counts, latency |

## Limitations

- Calibration measures the judge against *labels*. If the labels are noisy, part of the
  disagreement is the labels' fault. The consensus noise estimate helps separate the two.
- Consensus noise estimation needs at least 2 candidates that are reasonably accurate.
  Candidates that share a blind spot inflate the estimate.
- `StubJudge` is a stand-in for tests and demos. Plug in a real judge for production evals.
