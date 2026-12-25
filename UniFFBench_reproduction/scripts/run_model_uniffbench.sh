#!/usr/bin/env bash
set -euo pipefail

# Parameterized template to run UniFFBench MD + EM evaluation for one SUS2 model.
# Required env vars: MODEL_TAG, UNIFF_ROOT (containing inputs/MinX-{Eq,HTP,POcc,EM}).
# Optional env vars: WORKERS (default 56), MODEL_PATH, SCRIPTS_DIR, SUS2_ENV_SCRIPT.

ROOT="${UNIFF_ROOT:?Set UNIFF_ROOT to the directory holding inputs/MinX-*}"
TAG="${MODEL_TAG:?Set MODEL_TAG (e.g. DCBF)}"
WORKERS="${WORKERS:-56}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS_DIR="${SCRIPTS_DIR:-$REPO_DIR/scripts}"
MODEL="${MODEL_PATH:-$REPO_DIR/models/${TAG}.sus2}"
RUN_ROOT="${RUN_ROOT:-$ROOT/runs_${TAG}}"
SUMMARY_ROOT="${SUMMARY_ROOT:-$ROOT/summaries}"

if [[ -n "${SUS2_ENV_SCRIPT:-}" ]]; then
  # shellcheck disable=SC1090
  source "$SUS2_ENV_SCRIPT"
fi

export OMP_NUM_THREADS=1
export SUS2_ASE_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

test -s "$MODEL"
MODEL_SHA="$(sha256sum "$MODEL" | awk '{print $1}')"
echo "=== START $TAG UniFFBench | model=$MODEL | sha256=$MODEL_SHA ==="

run_md() {
  local dataset="$1"
  local args=("$SCRIPTS_DIR/run_uniff_md_safe.py"
    --dataset "$dataset"
    --input-dir "$ROOT/inputs/$dataset"
    --model "$MODEL"
    --out-root "$RUN_ROOT/$dataset"
    --workers "$WORKERS"
    --n-threads 1
    --runsteps 50000
    --timestep-fs 1.0
    --max-atoms 200
    --minimize-steps 1000
    --fmax 0.05
    --dump-interval 10
    --coord-interval 100)
  if [[ -n "${FILE_LIST_DIR:-}" && -f "$FILE_LIST_DIR/${dataset,,}_lpt.txt" ]]; then
    args+=(--file-list "$FILE_LIST_DIR/${dataset,,}_lpt.txt")
  fi
  python3 "${args[@]}"
}

run_md MinX-Eq
run_md MinX-HTP
run_md MinX-POcc

python3 "$SCRIPTS_DIR/run_uniff_em.py" \
  --input-dir "$ROOT/inputs/MinX-EM" \
  --model "$MODEL" \
  --out-root "$RUN_ROOT/MinX-EM" \
  --workers "$WORKERS" \
  --n-threads 1 \
  --max-atoms 200 \
  --minimize-steps 1000

python3 "$SCRIPTS_DIR/analyze_uniffbench.py" \
  --runs-root "$RUN_ROOT" \
  --out-dir "$SUMMARY_ROOT/$TAG" \
  --model-name "$TAG" \
  --model-sha256 "$MODEL_SHA" \
  --tag "$TAG"

python3 "$SCRIPTS_DIR/compute_rdf_moesm7.py" \
  --model-name "$TAG" \
  --runs-root "$RUN_ROOT" \
  --analysis-dir "$SUMMARY_ROOT/$TAG" \
  --out-dir "$SUMMARY_ROOT/rdf" \
  --workers "$WORKERS"

echo "=== DONE $TAG UniFFBench ==="
