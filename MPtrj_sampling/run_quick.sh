#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "$PYTHON_BIN" -c 'import numpy, pandas, matplotlib, PIL' >/dev/null 2>&1; then
  echo "Missing quick-reproduction dependencies for $PYTHON_BIN." >&2
  echo "Install them with: $PYTHON_BIN -m pip install -r $ROOT/requirements-quick.txt" >&2
  exit 2
fi
"$PYTHON_BIN" "$ROOT/src/verify.py" --mode quick
"$PYTHON_BIN" "$ROOT/src/score.py"
"$PYTHON_BIN" "$ROOT/src/plot.py"
echo "Quick reproduction completed. See $ROOT/results/"
