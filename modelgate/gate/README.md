# Gate: release policy engine

## Elevator pitch

> Gate is a release policy engine. It checks every candidate model against a YAML policy and
> gives a pass, fail or inconclusive verdict per rule, with the observed value, its
> confidence interval, the threshold and the reason. It plots cost against quality to show
> which candidates are worth their price, then writes a signed, self-contained HTML release
> report and exits 0, 1 or 2 so it can be dropped straight into CI.

## The problem

Release decisions tend to be made in a meeting, from a slide, on point estimates. Gate makes
the decision a function of written rules and measured evidence. It refuses to round
uncertainty into a pass: if a 95% CI straddles the threshold, the verdict is
**inconclusive**. It also shows the trade-off a single leaderboard hides: the best model may
fail the latency budget, and a cheaper one may sit on the knee of the cost/quality curve.

## Commands

```bash
python examples/sample_data.py

# Pre-evaluated runs (results already in run.json):
modelgate gate check examples/data/gate/runs/candidate-*/run.json \
    --policy examples/data/gate/policy.yaml --report release.html
echo $?    # 0 all pass, 1 any fail, 2 inconclusive only

modelgate gate verify release.html
modelgate gate render release.json   # rebuild release.html from the signed decision
```

In the full pipeline, each run directory also holds Probe's `graded.json`. Gate fills the run's
results from it (and writes them back into `run.json`), and uses its per-example evidence for
**paired** bootstrap deltas:

```bash
modelgate gate check runs/candidate-*/run.json --policy examples/policy.yaml \
    --sensitivity sensitivity.json --report release.html
```

| Flag | Meaning |
|---|---|
| `--evalpack` | eval suite whose lint, judge calibration and contamination become caveats (default: read from the runs) |
| `--sensitivity` | Lens report: adds "this metric is blind to that regression" caveats |
| `--baseline` | override the policy's baseline run |
| `--bootstrap / --seed` | resamples for paired deltas (default 1000 / 0) |
| `--no-write-back` | don't complete `run.json` files with the evidence found |
| `--json-out` | where to write the decision JSON (default: next to the report) |

## Policy

```yaml
version: 1
baseline: runs/baseline/run.json      # resolved next to the policy file, then from the CWD
rules:
  - { metric: accuracy, task: "*", min: 0.80 }                                   # absolute
  - { metric: pr_auc, task: sentiment, relative_to: baseline, min_delta: -0.02 }  # relative
  - { metric: ece, task: "*", max: 0.10 }
  - { metric: p95_latency_ms, max: 500 }        # run-level: p95/mean latency, train/eval/total usd
pareto: { x: total_usd, y: pr_auc, task: sentiment }
select: knee                                    # knee | best_quality | cheapest
```

`task` is a glob over task ids (`"*"`, `"sentiment*"`). A glob that matches several tasks
produces one verdict per task, and a glob that matches none is a failure. Unknown keys and
malformed rules (no threshold, or `min_delta` without `relative_to`) are rejected when the
policy loads.

## Sample output

From the gate fixture (`examples/data/gate`). Candidate D shows what CI-awareness means:

```text
candidate-a  PASS  (evidence: run.json)
  [        PASS] R1 accuracy[sentiment] = 0.905 [0.887, 0.922] | ≥ 0.85
                 entire 95% CI [0.887, 0.922] satisfies ≥ 0.85
  [        PASS] R2 pr_auc[sentiment] = 0.860 [0.835, 0.884] | Δ ≥ -0.02 vs baseline (0.780)
                 Δ +0.080, 95% CI [+0.041, +0.119] vs baseline 0.780: entire CI satisfies Δ ≥ -0.02
...
candidate-c  FAIL  (evidence: run.json)
  [        FAIL] R2 pr_auc[sentiment] = 0.660 [0.625, 0.695] | Δ ≥ -0.02 vs baseline (0.780)
                 Δ -0.120, 95% CI [-0.166, -0.074] vs baseline 0.780: entire CI violates Δ ≥ -0.02
  [INCONCLUSIVE] R3 ece[sentiment] = 0.110 [0.095, 0.126] | ≤ 0.1
                 95% CI [0.095, 0.126] straddles the threshold (≤ 0.1); point estimate 0.110 cannot be confirmed
candidate-d  INCONCLUSIVE  (evidence: run.json)
  [INCONCLUSIVE] R1 accuracy[sentiment] = 0.858 [0.836, 0.879] | ≥ 0.85
                 95% CI [0.836, 0.879] straddles the threshold (≥ 0.85); point estimate 0.858 cannot be confirmed

Pareto (total_usd vs pr_auc on sentiment, x log): frontier baseline -> candidate-d -> candidate-a -> candidate-b; knee candidate-a; dominated candidate-c
release: candidate-a (select: knee)
exit code 1: at least one candidate failed
wrote release.html and release.json (signature: sha256)
```

Candidate D's point estimate (0.858) clears the 0.85 floor, but its CI does not, so a
point-estimate gate would have passed it silently.

## The report

`release.html` is one self-contained file: inline CSS, inline SVG and a few lines of inline
JS (tooltips and a theme toggle). It fetches nothing. It is written for two readers: whoever
ran the gate, and whoever acts on the decision without reading statistics. Top to bottom:

- **The decision** as a sentence: *Release candidate-a*, or *No release* with which
  candidates were too close to call and which failed. Below it: the baseline, the test-set
  size and when the report was generated.
- **How each candidate did**: one row per candidate (released first), one column per check
  with its limit in words ("at most 1 point lower"). Each cell is an icon plus the number
  that decided it. Under each row, a sentence explains what held the candidate back, e.g.
  "Accuracy is 0.8 points below the baseline; the allowed drop is 1 point, and the 95% range
  (2.4 points below to 0.7 points above) crosses that limit." The baseline closes the table
  with its own values.
- **Quality and speed (or cost)**: the Pareto chart with CI bars. The released candidate is
  in the accent colour, each label carries its result icon, outdone runs are hollow, the
  baseline is a diamond, and policy limits are dashed lines. The legend lists only what the
  chart shows, a limit far outside the data is named in the caption instead of squashing
  the axis, and a table view sits behind a disclosure.
- **Before you rely on this**: warnings in plain words; the remaining notes (Probe lint, judge
  calibration, contamination, Lens findings, Gate's own checks) are one click away.
- Collapsed at the end: **Exact numbers for every check** (measured value and difference from
  the baseline with 95% ranges, and the CI method), and the **Policy and audit record**
  (rules, release choice, exit code, SHA-256 of every input, the signature).

Status is always an icon and a word, never colour alone. Colours come from the dataviz
reference palette with separate light and dark steps; status colours are reserved for
verdicts. On narrow screens each candidate row stacks into a list of checks, and printing
expands every collapsed section.

## How it works

**Verdicts.** An absolute rule passes only if the *entire* 95% CI clears the threshold. It
fails if the entire CI is on the wrong side, and is inconclusive otherwise. A relative rule
applies the same logic to the CI of (candidate − baseline):

- With per-example evidence for both runs (Probe's `graded.json`), the CI is a **paired
  bootstrap**: both runs are recomputed on identical resamples, which is much tighter
  because shared hard examples cancel out.
- Without that evidence, the two runs' CIs are combined in quadrature. This is conservative,
  and the report says so.

Latency and cost are measurements, so they get plain pass/fail.

**Exit codes.** `0` means every candidate passed every rule, `1` means any rule failed for any
candidate, and `2` means no failures but at least one inconclusive verdict.

**Pareto and knee.** A run is dominated if another run is no more expensive and no worse, and
strictly better on one axis. The knee is the frontier point furthest above the chord joining
the frontier's cheapest and best points, after normalising both axes over the frontier (the
Kneedle definition). `select: knee` releases the knee of the frontier formed by *passing*
candidates only. A failing model is never released, however good it looks on the chart.

**Signing.** The decision (`release.json`) is signed over its canonical JSON. With
`MODELGATE_SIGNING_KEY` set the signature is HMAC-SHA256 (authenticity); without it, a SHA-256
digest (integrity only). The HTML is a pure function of the decision, so `gate verify
release.html` checks the signature *and* re-renders the page byte-for-byte. Edits to either
the embedded decision or the visible page are caught.

Each page is stamped with its report format. A page from an older ModelGate fails `verify`
with a note saying so (its layout cannot be re-checked by newer code), and
`modelgate gate render release.html` (or `release.json`) re-renders it from the signed
decision. The decision and signature are copied unchanged, so a genuine report verifies
again and an edited one still fails.

## Limitations

- Latency and cost are point measurements with no CI. A p95 near the limit is not flagged as
  uncertain.
- Paired deltas need both runs graded on the same examples. Otherwise Gate falls back to the
  conservative independent approximation.
- Exit codes summarise *all* gated candidates. To ask "is there anything releasable?", read
  `released` in `release.json`.
- HMAC signing proves the report came from someone holding the key. It is not a PKI
  signature.
