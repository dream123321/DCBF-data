#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
P="${PYTHON_BIN:-python3}"
C="${CALM_PYTHON:-$P}"
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
check() {
  if ! "$1" -c "$2"; then
    echo "Use Python 3.12. Run $1 -m pip install -r $3 (see README.md)." >&2
    exit 2
  fi
}
basic() { check "$P" 'import numpy,pandas,matplotlib,PIL' requirements-quick.txt; }
full() {
  basic
  check "$P" 'import scipy,sklearn,fastcluster,ase,quests.entropy,maml.sampling.pca' requirements-full.txt
  command -v g++ >/dev/null || { echo "Install g++ with OpenMP support." >&2; exit 2; }
}
calm() {
  check "$C" 'from tensorpotential.uq.cli.strategies import selection_tower,calm_greedy' requirements-calm.txt
  "$P" src/check_calm.py
}
select_one() {
  case "$1" in
    DCBF) dir=dcbf ;;
    DIRECT) dir=02_direct ;;
    FPS) dir=03_m3gnet_fps ;;
    CALM) calm; "$C" methods/04_calm/run.py --n-threads "${CALM_THREADS:-8}"; return ;;
    MaxVol) dir=05_maxvol ;;
    QUESTS) dir=06_quests ;;
    Random) dir=07_random ;;
    *) echo 'Choose DCBF DIRECT FPS CALM MaxVol QUESTS Random'; exit 2 ;;
  esac
  "$P" -u "methods/$dir/run.py"
}
measure() {
  "$P" src/subsets.py "$1"
  "$P" -u src/evaluate.py "$1" dcbf direct fps maxvol
  "$P" -u src/evaluate.py "$1" quests
  "$C" -u src/evaluate.py "$1" calm
  "$P" src/evaluate.py "$1" merge
  "$P" src/score.py --measured "results/$1/measured.csv"
  "$P" src/plot.py "results/$1"
}
case "${1:-all}" in
  select) select_one "${2:-}" ;;
  export|--materialize) basic; "$P" src/subsets.py "${2:-reference}" --export ;;
  evaluate) full; calm; measure "${2:-reference}" ;;
  all) full; calm
       "$P" src/verify.py --mode full
       for key in DCBF Random FPS DIRECT MaxVol QUESTS CALM; do select_one "$key"; done
       "$P" src/subsets.py fresh --export
       measure fresh ;;
  *) echo 'Use select METHOD, export [fresh|reference], evaluate [fresh|reference], or all'; exit 2 ;;
esac
