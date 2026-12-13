# Lens: which metric should I trust?

## Elevator pitch

> Lens tells you which evaluation metric to trust for a task, and proves it. It recommends
> metrics from the task type and the data's actual properties, with a rationale and a pitfall
> for each. Then it deliberately breaks a model's predictions in realistic ways and shows which
> metrics notice and which stay silent.

## The problem

Teams usually gate releases on whichever metric they started with, often accuracy. On a
75/25 imbalanced task, a model can lose a third of its precision on the rare class and
accuracy moves less than its own confidence interval. Nobody notices until production. Lens
measures that blindness directly, using your own labels and predictions.

## Commands

```bash
python examples/sample_data.py   # demo fixtures -> examples/data/

# 1. Recommend metrics from task type + data properties (+ optional sample predictions)
modelgate lens recommend --task examples/tasks/sentiment.yaml \
    --sample examples/data/lens/preds.jsonl --labels examples/data/lens/labels.jsonl \
    --out metrics.json

# 2. Perturbation analysis: metric x perturbation sensitivity matrix
modelgate lens analyze examples/data/lens/evalpack.json \
    --predictions examples/data/lens/preds.jsonl --out sensitivity.json

# Compare candidates too: repeat --predictions (the first one is perturbed)
modelgate lens analyze evalpack.json -p runs/a/predictions.jsonl -p runs/b/predictions.jsonl
```

`lens analyze` also accepts a task YAML in place of an evalpack: `modelgate lens analyze
task.yaml --labels labels.jsonl -p preds.jsonl`. Lens works without the other modules: an
evalpack is just JSON (see `modelgate schema export`).

## Sample output

```text
$ modelgate lens recommend --task examples/tasks/sentiment.yaml --sample ... --labels ...
Lens recommend - task 'sentiment' (classification), n=400
labels: neg=96, pos=304  (majority share 0.76)
role       metric             value [95% CI]        rule
---------  -----------------  --------------------  --------------
primary    pr_auc             0.814 [0.733, 0.886]  CLS-IMBALANCED
secondary  f1_macro           0.844 [0.803, 0.886]  CLS-IMBALANCED
secondary  balanced_accuracy  0.864 [0.825, 0.906]  CLS-IMBALANCED
avoid      accuracy           0.880 [0.848, 0.912]  CLS-IMBALANCED
secondary  ece                0.021 [0.014, 0.054]  CALIBRATION
report     brier              0.187 [0.143, 0.230]  CALIBRATION

- pr_auc (primary): Classes are imbalanced (pos = 76% > 60/40); PR-AUC on 'neg' measures how
  well the rare class is ranked, which accuracy hides.
    pitfall: PR-AUC's chance level is the prevalence of 'neg' (0.24 here), not 0.5; compare
    against that floor.
- accuracy (avoid): A constant 'pos' predictor already scores 0.76 accuracy; small accuracy
  changes can hide large minority-class regressions.
...
```

```text
$ modelgate lens analyze examples/data/lens/evalpack.json -p examples/data/lens/preds.jsonl
base: accuracy 0.880 [0.848, 0.912] | f1_macro 0.844 [0.803, 0.886] | pr_auc 0.814 [0.733, 0.886] | ece 0.021 [0.014, 0.054] | brier 0.187 [0.143, 0.230]

perturbation        accuracy        f1_macro        pr_auc          ece             brier
------------------  --------------  --------------  --------------  --------------  --------------
swap_confusable_10  -0.070 (2.1x)*  -0.078 (1.9x)*  -0.213 (2.8x)*  +0.059 (3.0x)*  +0.114 (2.6x)*
abstain_1           -0.010 (0.3x)   -0.006 (0.1x)   -0.004 (0.1x)   +0.005 (0.3x)   +0.004 (0.1x)
abstain_5           -0.045 (1.4x)*  -0.023 (0.5x)   -0.013 (0.2x)   +0.022 (1.1x)*  +0.016 (0.4x)
abstain_10          -0.083 (2.5x)*  -0.029 (0.7x)   -0.017 (0.2x)   +0.050 (2.5x)*  +0.024 (0.6x)
temperature_0.5     +0.000 (0.0x)   +0.000 (0.0x)   +0.000 (0.0x)   +0.059 (2.9x)*  +0.015 (0.3x)
temperature_2       +0.000 (0.0x)   +0.000 (0.0x)   +0.000 (0.0x)   +0.102 (5.0x)*  +0.030 (0.7x)
noise_5             -0.040 (1.2x)*  -0.046 (1.1x)*  -0.139 (1.8x)*  +0.034 (1.7x)*  +0.068 (1.6x)*
noise_10            -0.070 (2.1x)*  -0.078 (1.9x)*  -0.172 (2.2x)*  +0.056 (2.8x)*  +0.109 (2.5x)*
minority_shift      -0.020 (0.6x)   -0.031 (0.7x)   -0.248 (3.2x)*  +0.026 (1.3x)*  +0.037 (0.8x)
* detectable: |delta| >= 1x the base metric's 95% CI half-width

Conclusion:
  - Under minority_shift, accuracy moved -0.020 (0.6x its CI half-width: indistinguishable from
    noise) while pr_auc moved -0.248 (3.2x its CI half-width) and ece moved +0.026 (1.3x its CI
    half-width). Accuracy is blind to this regression; gate on pr_auc / ece instead.
  - Metric sensitivity (perturbations detected): ece 8/9, accuracy 5/9, pr_auc 4/9, brier 3/9, f1_macro 3/9.
  - Calibration shift (temperature_0.5) leaves accuracy unchanged (+0.000) but moves ECE +0.059:
    only calibration metrics see confidence regressions.
```

Read the matrix one row at a time. Each row is a regression that a model could plausibly
ship. Each cell is the metric's delta, followed by its **SNR**: the delta divided by the
half-width of that metric's own 95% CI. Below 1×, a gate on that metric cannot tell the broken
model from the original. No metric catches everything: accuracy misses calibration and
subgroup shifts, PR-AUC misses abstentions and calibration, and ECE misses swaps less
sharply. That is why the gate uses more than one metric.

## How it works

**Recommender** (`recommend.py`): an ordered list of plain-function rules. Each rule receives
the task spec plus a measured `DataProfile` and returns zero or more recommendations, each
with a role (`primary` / `secondary` / `avoid` / `report`), a rationale that quotes the numbers
that triggered it, and a pitfall.

| Rule | Fires when | Recommends |
|---|---|---|
| CLS-IMBALANCED | majority class > 60% | PR-AUC on the rare class (F1-macro if there are no scores); accuracy marked *avoid* |
| CLS-BALANCED | majority class ≤ 60% | accuracy, with F1-macro secondary |
| CALIBRATION | predictions carry scores | ECE (secondary), Brier (report) |
| ORDINAL | `type: ordinal` | quadratic weighted kappa and MAE; accuracy marked *avoid* |
| MULTILABEL | `type: multilabel` | macro-F1 vs micro-F1 contrast |
| GENERATION | `type: generation` | exact match + LLM judge, with a judge-agreement caveat |
| SMALL-N / RARE-CLASS / STRATA | n < 200 / a class < 30 / strata present | CI-width, per-class and worst-stratum caveats |

**Perturbations** (`perturb.py`) all run on the reference predictions. Affected examples are
picked by a stable hash of `(seed, perturbation, example id)`.

| Perturbation | What it simulates |
|---|---|
| `swap_confusable_10` | 10% of predictions swapped between the two most-confused classes (taken from the confusion matrix) |
| `abstain_{1,5,10}` | the model refuses or returns garbage on 1/5/10% of inputs |
| `temperature_{0.5,2}` | calibration drift: scores sharpened or flattened, argmax unchanged |
| `noise_{5,10}` | 5/10% of predictions replaced by a random wrong class |
| `minority_shift` | only the smallest stratum (the rare class by default) degrades: confidence pulled 75% toward chance and 10% of its correct predictions flipped |

**Statistics.** Every number comes with a bootstrap 95% CI (1000 percentile resamples by
default). Deltas are **paired**: the base and perturbed metrics are computed on identical
resamples, so `delta_ci95` is the uncertainty of the change itself. Resamples are integer
weight vectors, so PR-AUC needs no re-sorting per resample and the full matrix runs in about
a second.

**Candidate separability.** Pass more than one `--predictions` file and Lens reports, for each
metric and each pair of candidates, whether the paired delta CI excludes zero. That answers
the question "which metrics actually distinguish these models?".

## Inputs and outputs

| File | Format |
|---|---|
| task spec | YAML: `TaskSpec` (`id`, `type`, `label_field`, `labels`, `positive_label`, ...) |
| labels | JSONL: `{"id": ..., "<label_field>": ...}` |
| predictions | JSONL: `{"id": ..., "prediction": "neg", "scores": {"neg": 0.9, "pos": 0.1}}` |
| `metrics.json` | `MetricsReport`: data profile, recommendations with values and CIs, rules fired |
| `sensitivity.json` | `SensitivityReport`: base metrics, perturbations, matrix, findings, per-candidate results, pairwise comparisons |

## Limitations

- Perturbation analysis covers classification and ordinal tasks. Multilabel and generation
  tasks get recommendations only.
- The "detectable" threshold (1× CI half-width) is a convention for practical detectability,
  not a hypothesis test. Use `--threshold` to change it.
- Recommendations are heuristics with stated rationales. They do not replace knowing what a
  wrong prediction costs in your product.
