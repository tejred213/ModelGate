#!/usr/bin/env bash
# End-to-end ModelGate demo: curate -> probe build -> lens recommend -> forge train x4 ->
# probe grade -> lens analyze -> gate check. Offline, no GPU, ~10 seconds.
#
#   bash examples/pipeline.sh            # writes everything under demo/
#   OUT=/tmp/mg bash examples/pipeline.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-$ROOT/demo}"
MG="${MG:-modelgate}"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1767225600}"  # reproducible created_at

python "$ROOT/examples/sample_data.py" --out "$OUT/fixtures" >/dev/null
mkdir -p "$OUT" && cd "$OUT"
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "1. curate: dedupe, PII scrub, leakage check, stratified split"
$MG curate fixtures/raw --out data/dataset.json --ratios 0.9,0.1,0 \
    --expect fixtures/raw/ground_truth.json

step "2. probe build: eval suite + judge calibration + lint + contamination"
$MG probe build data/dataset.json --tasks "$ROOT/examples/tasks" --out evalpack.json

step "3. lens recommend: which metrics to trust for this task"
python - <<'PY'
import json
rows = [json.loads(l) for l in open("data/records.jsonl")]
with open("data/test_labels.jsonl", "w") as fh:
    for r in rows:
        if r["split"] == "test":
            fh.write(json.dumps({"id": r["id"], "label": r["label"]}) + "\n")
PY
$MG lens recommend --task "$ROOT/examples/tasks/sentiment.yaml" \
    --labels data/test_labels.jsonl --out metrics.json

step "4. forge train x4: production baseline + three candidates"
for run in baseline candidate-a candidate-b candidate-c; do
  $MG forge train data/dataset.json --config "$ROOT/examples/configs/$run.yaml" \
      --run-id "$run" --out runs --evalpack evalpack.json
done

step "5. probe grade: score every run's predictions (fills the evidence Gate reads)"
for run in baseline candidate-a candidate-b candidate-c; do
  $MG probe grade evalpack.json --predictions "runs/$run/predictions.jsonl" \
      --out "runs/$run/graded.json"
done

step "6. lens analyze: which metrics see a regression, and which candidates they separate"
$MG lens analyze evalpack.json --predictions runs/baseline/predictions.jsonl \
    --predictions runs/candidate-a/predictions.jsonl \
    --predictions runs/candidate-b/predictions.jsonl \
    --predictions runs/candidate-c/predictions.jsonl --out sensitivity.json

step "7. gate check: policy verdicts, Pareto frontier, signed release report"
set +e
$MG gate check runs/candidate-*/run.json --policy "$ROOT/examples/policy.yaml" \
    --sensitivity sensitivity.json --report release.html
code=$?
set -e
$MG gate verify release.html
echo
echo "gate exit code: $code (0 pass, 1 fail, 2 inconclusive). Report: $OUT/release.html"
