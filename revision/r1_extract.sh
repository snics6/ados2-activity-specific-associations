#!/usr/bin/env bash
# First review round (December 2026): the paper's four features on the odd / even / truncated spans written by
# revision/r1_setup_spans.py, by the manuscript's own code (pairs/scripts/extract_task_features.py, Python 3.12).
# Writes $ADOS_ROOT/analysis/r1/{odd,even,trunc}/features/. Run from the repository root:
#   ADOS_ROOT=/absolute/path PY=$PWD/.venv-pairs/bin/python revision/r1_extract.sh
# Adapted on 2026-12-15 from the study's copy (r1_extract.sh, sha256 862c45276b27387a...): only the paths changed.
set -euo pipefail
: "${ADOS_ROOT:?set ADOS_ROOT to the data root}"
PY=${PY:-python3}
cd "$(dirname "$0")/../pairs"
export PYTHONDONTWRITEBYTECODE=1
for name in odd even trunc; do
  echo "=== $(date +%H:%M:%S) $name"
  ADOS_CONFIG=$ADOS_ROOT/inputs/analysis_r1_$name.yaml "$PY" -u scripts/extract_task_features.py
done
echo "=== $(date +%H:%M:%S) all done"
