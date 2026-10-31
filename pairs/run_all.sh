#!/usr/bin/env bash
# Run every step, from the session files to the numbers, tables and figures of
# the paper.  Which data are read and where the outputs go is set entirely by
# the configuration file:
#
#   ADOS_CONFIG=config.yaml ./run_all.sh                       # real data
#   ADOS_CONFIG=examples/synthetic/config.yaml ./run_all.sh    # made-up example
#
# PY selects the Python interpreter (default: python3).  Steps 1 and 7 read
# every session file; a real session file takes several GB of memory once
# loaded, and round3_calcs.py reads JSON_WORKERS of them at the same time.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
export ADOS_CONFIG=${ADOS_CONFIG:-config.yaml}
export PYTHONDONTWRITEBYTECODE=1
JSON_WORKERS=${JSON_WORKERS:-6}
RF_WORKERS=${RF_WORKERS:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}

step() { echo "=== $(date +%H:%M:%S) $*"; t0=$(date +%s); "$@"; echo "--- done in $(( $(date +%s) - t0 ))s"; }

# 1. features from the session files (both tables)
step $PY -u scripts/extract_task_features.py
# 2. labels_min.csv, task_durations.csv, quality_task.csv
step $PY scripts2/build_tables.py
# 3. the frozen design must match src2/ados_pre/design_speakerfree.py
#    (checks the committed freeze in outputs2/; never overwrites it)
step $PY scripts2/freeze_design_speakerfree.py
# 4. statistics
step $PY -u scripts2/run_exp2_speakerfree.py
step $PY -u scripts2/run_exp2_control.py --design speakerfree
step $PY -u scripts2/plot_task_boxplots.py --features speakerfree
step $PY -u scripts2/report_feature_task_similarity.py --features speakerfree
step $PY -u scripts2/run_ols_sa.py
step $PY -u scripts2/run_composite_sa.py
step $PY -u scripts2/run_weights_sa.py
step $PY -u scripts2/run_ml_sa.py
# 5. numbers.json, then the analyses that read it
step $PY paper/collect_numbers.py
step $PY paper/pooled_vs_activity.py
step $PY paper/selection_nested_cv.py
step $PY paper/cells30_all_activities.py
step $PY paper/round1_extra.py
step $PY paper/round1_adjustments.py
step $PY -u paper/round1_missing.py
step $PY paper/round2_calcs.py
RES=$($PY -c "import sys; sys.path.insert(0, 'src'); import ados_config as C; print(C.RESULTS)")
mkdir -p "$RES"
step bash -c "$PY paper/trunk_zero_inflation.py > '$RES/trunk_zero_inflation.txt'"
# 6. Table 1 and the figures
step $PY paper/make_table_sample.py
step $PY paper/make_figures.py
# 7. sensitivity and the remaining checks (read the session files again)
step $PY -u paper/round1_sensitivity.py
step $PY -u paper/round3_calcs.py --workers "$JSON_WORKERS" --rf-workers "$RF_WORKERS"
echo "=== ALL DONE $(date +%H:%M:%S)"
