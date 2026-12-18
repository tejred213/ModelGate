# Design decisions

Each decision was made without asking, with a one-line reason. Newest at the bottom of each section.

## Architecture

- **Shared kernel = `modelgate.artifacts` + `modelgate.common`.** Modules (`curator`, `probe`, `lens`, `forge`, `gate`) may import only these two and themselves. Metrics and bootstrap code is needed by Probe, Lens and Gate, and duplicating it would let the three drift apart. `tests/test_architecture.py` enforces the rule with an AST scan.
- **The root `cli.py` is the only place that touches more than one module.** It mounts each module's public typer app. Each module is also runnable as `python -m modelgate.<module>`.
- **Artifacts allow extra fields; human-written configs forbid them.** Readers must pass through fields that newer writers add (contracts grow, never shrink). A typo in `policy.yaml` should fail loudly.
- **Artifact refs are stored relative to the artifact's own directory** and resolved against that directory, then the CWD. A `runs/` or `demo/` directory can then be moved as a whole.
- **"Stop after each milestone" is read as a checkpoint, not a pause.** Each milestone is finished, tested, demoed and committed before the next starts. The brief also says not to wait for approval.
- **Milestone commits go on `main`.** The repository was created fresh for this build, so there is no shared default branch to protect.

## Determinism

- **`created_at` honours `SOURCE_DATE_EPOCH`** (the reproducible-builds convention). Tests pin it and compare artifacts byte-for-byte.
- **Own RNG wrapper built on `random.random()` only.** `random.shuffle`, `sample` and `gauss` are not guaranteed stable across Python versions, but MT19937 seeded with an int is.
- **Per-item randomness comes from `stable_hash(seed, name, id)`**, so the result for an example does not depend on file order.
- **Floats in artifacts are rounded to 4 decimals.** This hides last-ULP libm differences between platforms and keeps the JSON readable.

## Statistics

- **Percentile bootstrap, 1000 resamples by default, seed 0.** It is simple, assumption-light and standard. `--bootstrap` trades precision for speed, and tests use 200.
- **Bootstrap resamples are integer weight vectors**, cached per `(n, B, seed)`. Every metric is then O(n) per resample, with PR-AUC orderings computed once, and two models can be compared on identical resamples (paired deltas).
- **Resamples where a metric is undefined (e.g. no positives drawn) are dropped.** If more than 10% are undefined, the CI is reported as `null` rather than a misleading interval.
- **Abstentions, missing predictions and unparseable labels count as wrong**, with uniform scores. Silently dropping them would flatter the model.
- **`pr_auc` is step-wise average precision** (no interpolation, ties grouped) on `positive_label`. Without one, it uses the minority class for binary tasks and the macro average for multi-class tasks.
- **`ece` uses top-label confidence and 10 equal-width bins. `brier` is the multi-class sum over classes** (twice the binary Brier score), so it means the same thing for every class count.
- **Ordinal abstentions count as the farthest class from the truth** (worst case) for MAE and QWK.

## Lens

- **The detectability threshold is SNR ≥ 1**: |Δ| at least as large as the half-width of the metric's own 95% CI. A paired-delta CI that excludes 0 is reported too, but a paired test calls even tiny shifts "significant". The gate-relevant question is whether the shift leaves the metric's normal sampling range.
- **`minority_shift` targets the smallest stratum.** The stratum is `task.stratum_field` if set, otherwise the gold label, so by default it is the rare class. Confidence is mixed 75% toward uniform, which preserves the argmax, and 10% of the stratum's *correct* predictions are flipped. That combination makes the regression realistic: mostly lost confidence, plus a few extra errors.
- **The recommender is an ordered list of plain functions**, not a config DSL. Rules are then easy to read, unit-test and extend, and every recommendation carries the rule ID that fired it.

- **With labels only (no `--sample`), the recommender assumes the model emits scores.** Any softmax classifier does, and a missing sample says nothing about scores. The assumption is stated in the report's caveats.

## Probe

- **`exact` grading always runs**, because accuracy, F1 and PR-AUC are defined on it. `llm_judge` adds `judge_pass_rate` and an exact-vs-judge agreement figure on top.
- **Judge calibration uses known-correctness candidates** (half gold, half a wrong label) on a hash-chosen sample of 60. Agreement and kappa then measure the *judge*, not some model's accuracy.
- **Position bias = swap test.** The same pairwise question is asked in both orders. It is flagged when the first-slot pick rate leaves 0.5 ± 0.1 or order consistency drops below 0.85. **Verbosity bias** = correlation between answer length and score on a design where length is independent of correctness, flagged when |r| > 0.2.
- **`StubJudge` is a lexicon judge on sentiment labels.** That makes it genuinely fallible (negation and sarcasm fool it), so calibration numbers are realistic rather than a trivial 1.0. On other label sets it does reference-guided matching with a fixed hash-chosen error rate.
- **Label noise is a candidate-consensus estimate**: among examples where every candidate agrees, the share that disagrees with the gold label. Without at least 2 candidates, it falls back to judge disagreement, explicitly labelled an upper bound and not raised as a lint flag.
- **Contamination is an exact normalised copy, or ≥ 50% of an eval example's word 8-grams inside one training record.** Containment catches embedded copies that Jaccard similarity misses.
- **`probe build --strict` exits 1 on any lint flag**, so the eval set itself can be a CI check. Without it, lint informs and does not block.

## Curator

- **Dedupe runs within each split group, leakage runs across groups.** A frozen benchmark copied into the training pool is then reported (and removed) as *leakage*, not swallowed as an ordinary duplicate.
- **Frozen splits are pinned by file name** (`test.jsonl`, `eval.jsonl`, `val.jsonl`, ...) or by a per-record `split` field. Everything else is split by `sha256(seed, id)` with per-label cumulative rounding, so assignment is independent of file order and counts add up exactly.
- **Near-dedupe is an exact similarity join** (prefix filtering over rarest-first char-5 shingles), not MinHash. Ground-truth counts then match exactly, with no false negatives from approximation.
- **Leakage removes the lower-split copy and keeps the held-out example.** The eval set stays intact and the model loses only the training copy. `eval_examples_in_train` counts held-out examples found in *any* less held-out split.
- **The PII name detector is a gazetteer**, minus names that double as months or common words (May, June, Will, Mark), followed by a capitalised surname. Precision beats recall for a tripwire, and the README says so.
- **`--expect` turns injected or known counts into an assertion**, so data-pipeline regressions fail CI.

## Forge

- **The mock profile comes from documented monotone rules** (`backends/mock.py`). Rank and epochs raise separation; learning rate costs separation quadratically in decades; above ~2× the sweet spot the run is "unstable". The demo's trade-offs are then explainable, not magic numbers.
- **Instability is modelled as confidence collapse on minority-class inputs** (logits shrunk toward the prior) plus overconfidence elsewhere. This is the regression accuracy cannot see; a majority-class bias alone leaves PR-AUC unchanged (ranking is threshold-invariant), so it would not demonstrate anything.
- **Scores come from a calibrated binormal model with mostly shared noise** (0.8 shared, 0.6 own). Hard examples are hard for every model, as in reality, which makes paired comparisons meaningful.
- **Forge writes predictions, not metrics.** `run.json` stays `evaluation_status: pending` until an evaluator fills it in, so training and judging stay separate concerns.
- **The peft backend uses `transformers.Trainer` + `peft.get_peft_model` with a sequence-classification head**, not `trl`. `trl.SFTTrainer` is for generative SFT; for classification it would add a dependency without adding behaviour.
- **The peft backend avoids `datasets`.** Trainer accepts any sized, indexable dataset, so a list of tokenised feature dicts replaces a heavy pyarrow/pandas dependency. The extra is torch, transformers, peft and `accelerate`; `Trainer` needs `accelerate` at runtime, and the original extra was missing it.
- **It is compatible with transformers 4.46+ and 5.x.** Warmup is passed as an integer `warmup_steps` (5.x removed `warmup_ratio`). Only `input_ids`/`attention_mask` reach the model, because some tokenizers also emit `token_type_ids`, which decoder classifiers reject.
- **Latency is measured per request after one untimed warm-up per distinct input length.** Accelerators compile kernels per input shape. A single warm-up left 13 of 872 SmolLM2 requests at 360–460 ms (against a 22 ms median), which pushed the mean above p95. With per-length warm-up, the max is 27 ms.
- **Real data is graded without the stub judge** (`examples/real/tasks/`). The stub is a lexicon tuned to the synthetic reviews, and Probe's own calibration measured it at κ = 0.10 on SST-2.
- **Backend details go in `run.json → backend_info`** (simulated profile for mock; device, params, wall-clock for peft). It was previously called `simulation`, which was wrong for real runs.
- **Real runs are tested with a tiny Llama built locally** (word-level tokenizer, no pad token, 2 layers). It goes through the exact Llama 3.2 code path with no download. The test skips itself when the training stack is not installed.
- **The demo's frozen test set is 300 examples**, so the 95% CIs are tight enough for the demo's verdicts to be decisive.

## Gate

- **Inconclusive is a first-class verdict.** A rule passes only when the whole 95% CI clears it; a straddling CI is `inconclusive` (exit 2), never a silent pass.
- **Relative rules use paired bootstrap when both runs have per-example evidence** (Probe's `graded.json`). Otherwise the two CIs are combined in quadrature, a conservative approximation that the report labels as such.
- **Gate completes `run.json` from evidence and writes it back** (`--no-write-back` to opt out), matching the contract "run.json is written by Forge and completed by Gate". It is idempotent: the second run reads the completed results.
- **Policy paths resolve next to the policy file first, then the CWD**, the same rule as every artifact ref. Found while walking the READMEs in order: a `runs/` directory left in the CWD by the Forge demo silently shadowed the Gate fixture's baseline. Gate now also prints the resolved baseline path and warns when the baseline has no results.
- **The baseline is a reference, not a candidate.** If it appears in the run glob it is skipped.
- **Exit codes summarise every gated candidate** (0 all pass / 1 any fail / 2 inconclusive only), as specified. `released` in `release.json` answers "is anything releasable?" separately.
- **Release selection only considers passing candidates.** `select: knee` takes the knee of the frontier formed by passing candidates. The knee is Kneedle: maximise normalised quality minus normalised (log) cost over the frontier.
- **The cost axis switches to log scale when costs span more than 20×**, for both the chart and the knee normalisation. Otherwise the cheap candidates collapse into one pixel column.
- **The HTML report is a pure function of `release.json`.** `gate verify` can then check the signature *and* re-render the page byte-for-byte, which also catches edits to the visible page. HMAC-SHA256 is used when `MODELGATE_SIGNING_KEY` is set, a SHA-256 digest otherwise.
- **The chart follows the dataviz method**: an emphasis encoding (accent for the released run, gray for the rest), status colours only for verdicts and always with an icon and a label, text in text tokens, dashed reference lines labelled with their value, 24 px focusable hit targets, a table-view twin, and separate light and dark token steps. The accent was checked with the palette validator.
- **The Lens headline only counts metrics that moved in the worse direction.** On an already-degenerate model, a "degradation" can improve PR-AUC. That is not catching a regression, and a real Llama run exposed it.
- **Lens caveats are reported per policy.** A metric's blind spot is a note if another metric in the same policy catches it. It becomes a warning only when *no* policy metric can see the regression.
- **The report is written for two readers and leads with the decision.** The first layout gave every section equal weight and put raw statistics (Δ, CI brackets, rule ids, hashes) first, which only the person who ran the gate could read. Now the page opens with the decision as a sentence, then one row per candidate with each check as an icon and a number, plus a generated sentence naming the check that held it back and its limit in words. The exact statistics and the audit record stay on the page, collapsed, so nothing signed is hidden. The renderer reads each rule back from the verdict's threshold text instead of adding fields to `release.json`, so existing decisions re-render without a schema change; a test pins every threshold shape `rules.py` emits.
- **Caveats are written in plain words at the source.** Gate now phrases Lens findings as what a regression would look like ("a model that refuses to answer up to 5% of inputs or becomes overconfident") instead of perturbation ids and SNR thresholds, merging perturbations of one kind. The CLI and the report share the wording; the numbers stay in `sensitivity.json`.
- **Reports carry a format stamp, and `gate render` rebuilds them.** A layout change would otherwise make every older report fail `verify` with "modified after signing", which reads like tampering. `verify` now says the page comes from another report format, and `gate render` re-renders it from the signed decision. Rendering copies the decision and signature unchanged, so it cannot launder an edited decision.

## Demo data

- **`examples/sample_data.py` does not import `modelgate`.** It writes plain JSON to the published contracts, so each module's demo exercises the real readers, and the generator cannot share a bug with the code it tests.
- **The simulated models are calibrated by construction**: a prediction is correct with probability equal to its confidence. Miscalibration is then something a config or perturbation *introduces* and Lens can measure. It is never an accident of the simulator.
- **No two generated reviews share more than one sentence.** This keeps accidental near-duplicates and n-gram overlaps out of the base data, so the Curator ground truth is exactly what was injected.
