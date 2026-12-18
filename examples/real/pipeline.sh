#!/usr/bin/env bash
# Fine-tune real models with Forge's peft backend, then grade, analyse and gate them.
#
#   pip install -e ".[dev,peft]"
#   RAW=path/to/raw bash examples/real/pipeline.sh
#
# RAW       directory of raw JSONL ({"id", "text", "label"}); test.jsonl is pinned as the test set
# CONFIGS   directory of Forge YAML configs, one run each   (default: examples/real/configs)
# BASELINE  run id (config file name) used as the baseline  (default: llama-3.2-1b-quick)
# TASKS     task spec(s) for probe build                     (default: examples/real/tasks)
# POLICY    release policy                                   (default: examples/real/policy.yaml)
# RATIOS    train,val,test split of unpinned records         (default: 0.8,0.1,0.1)
# OUT       working directory                                (default: ./real-demo)
# REUSE=1   skip training for runs whose run.json already exists (resume after a failure)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RAW="$(cd "${RAW:?set RAW to a directory of raw JSONL - see examples/real/README.md}" && pwd)"
CONFIGS="$(cd "${CONFIGS:-$ROOT/examples/real/configs}" && pwd)"
BASELINE="${BASELINE:-llama-3.2-1b-quick}"
TASKS="${TASKS:-$ROOT/examples/real/tasks}"
POLICY="${POLICY:-$ROOT/examples/real/policy.yaml}"
RATIOS="${RATIOS:-0.8,0.1,0.1}"
OUT="${OUT:-$PWD/real-demo}"
MG=(${MG:-modelgate})
[[ -f "$CONFIGS/$BASELINE.yaml" ]] || { echo "no baseline config $CONFIGS/$BASELINE.yaml" >&2; exit 2; }

mkdir -p "$OUT" && cd "$OUT"
step() { printf '\n== %s\n' "$*"; }

step "curate $RAW"
"${MG[@]}" curate "$RAW" --out data/dataset.json --ratios "$RATIOS"

step "probe build"
"${MG[@]}" probe build data/dataset.json --tasks "$TASKS" --out evalpack.json

step "lens recommend"
python - <<'PY'
import json
rows = [json.loads(line) for line in open("data/records.jsonl")]
with open("data/test_labels.jsonl", "w") as fh:
    for r in rows:
        if r["split"] == "test":
            fh.write(json.dumps({"id": r["id"], "label": r["label"]}) + "\n")
PY
for spec in "$TASKS"/*.yaml; do
  "${MG[@]}" lens recommend --task "$spec" --labels data/test_labels.jsonl \
      --out "metrics-$(basename "$spec" .yaml).json" | tail -n 2
done

# baseline first: Lens perturbs the first prediction set it is given
runs=("$BASELINE")
for cfg in "$CONFIGS"/*.yaml; do
  id="$(basename "$cfg" .yaml)"
  [[ "$id" == "$BASELINE" ]] || runs+=("$id")
done

for id in "${runs[@]}"; do
  if [[ "${REUSE:-0}" == 1 && -f "runs/$id/run.json" ]]; then
    step "forge train $id (reusing existing run)"
  else
    step "forge train $id"
    "${MG[@]}" forge train data/dataset.json --config "$CONFIGS/$id.yaml" --run-id "$id" \
        --out runs --evalpack evalpack.json
  fi
  step "probe grade $id"
  "${MG[@]}" probe grade evalpack.json --predictions "runs/$id/predictions.jsonl" \
      --out "runs/$id/graded.json"
done

step "lens analyze"
preds=()
for id in "${runs[@]}"; do preds+=(--predictions "runs/$id/predictions.jsonl"); done
"${MG[@]}" lens analyze evalpack.json "${preds[@]}" --out sensitivity.json

step "gate check"
cands=()
for id in "${runs[@]}"; do [[ "$id" == "$BASELINE" ]] || cands+=("runs/$id/run.json"); done
set +e
"${MG[@]}" gate check "${cands[@]}" --policy "$POLICY" --baseline "runs/$BASELINE/run.json" \
    --sensitivity sensitivity.json --report release.html
code=$?
set -e
"${MG[@]}" gate verify release.html
echo
echo "gate exit code: $code (0 pass, 1 fail, 2 inconclusive). Report: $OUT/release.html"
