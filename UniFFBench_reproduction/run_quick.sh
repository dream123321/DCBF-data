#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "$PYTHON_BIN" -c 'import numpy, pandas, matplotlib, PIL' >/dev/null 2>&1; then
  echo "Missing dependencies for $PYTHON_BIN. Run: $PYTHON_BIN -m pip install -r $ROOT/requirements.txt" >&2
  exit 2
fi
"$PYTHON_BIN" "$ROOT/scripts/verify.py"
"$PYTHON_BIN" "$ROOT/scripts/rank.py"
"$PYTHON_BIN" "$ROOT/scripts/plot.py"
echo "UniFFBench quick reproduction completed. See $ROOT/results/"
