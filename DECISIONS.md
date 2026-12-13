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

## Demo data

- **`examples/sample_data.py` does not import `modelgate`.** It writes plain JSON to the published contracts, so each module's demo exercises the real readers, and the generator cannot share a bug with the code it tests.
- **The simulated models are calibrated by construction**: a prediction is correct with probability equal to its confidence. Miscalibration is then something a config or perturbation *introduces* and Lens can measure. It is never an accident of the simulator.
- **No two generated reviews share more than one sentence.** This keeps accidental near-duplicates and n-gram overlaps out of the base data, so the Curator ground truth is exactly what was injected.
