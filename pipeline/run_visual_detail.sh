#!/usr/bin/env bash
# Keep the GPU busy with extract_visual_detail.py workers (whole-body keypoints + face behaviour) while
# sharing it with the extract_visual.py workers of run_all_ids.sh. Resumable; run from the repository root:
#   nohup pipeline/run_visual_detail.sh > $ADOS_ROOT/logs/run_visual_detail.log 2>&1 &
# Every minute a new detail worker starts if all of these hold:
#   - extract_visual workers + detail workers < SLOTS (default 4: 3 visual + 1 detail while the visual
#     batch runs, up to MAX_DETAIL detail workers once it is over);
#   - detail workers < MAX_DETAIL (default 3);
#   - the GPU has at least MIN_FREE_MB free (a detail worker needs about 3.8 GB);
#   - some ID has its visual analysis finished, a detail output missing and no live worker on it.
# A worker exits after one pass over the IDs that were ready when it started. The loop ends when all
# 74 IDs are done and no worker is left.
set -u
# Release layout (2026-10-30): run from anywhere; the code is in <repository>/pipeline, every output under $ADOS_ROOT
# (default <repository>/ados_root, see pipeline/gen3_paths.py); PY is the Python of the measurement environment.
cd "$(dirname "$0")/.."
export ADOS_ROOT=${ADOS_ROOT:-$PWD/ados_root}
PY=${PY:-python}
SLOTS=${SLOTS:-4}
MAX_DETAIL=${MAX_DETAIL:-3}
MIN_FREE_MB=${MIN_FREE_MB:-6000}
L=$ADOS_ROOT/logs; mkdir -p "$L"
n_visual() { pgrep -fc "^$PY pipeline/extract_visual.py" || true; }
n_detail() { pgrep -fc "^$PY pipeline/extract_visual_detail.py --all" || true; }
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' '; }
pending() { $PY pipeline/extract_visual_detail.py --all --tasks wholebody face --count-pending 2>/dev/null | tail -1; }
n_done() { ls $ADOS_ROOT/work/*/face_behavior/*_face_behavior.json 2>/dev/null | wc -l; }

echo "$(date -Is) start (SLOTS=$SLOTS MAX_DETAIL=$MAX_DETAIL MIN_FREE_MB=$MIN_FREE_MB)"
w=0
while true; do
  v=$(n_visual); d=$(n_detail); p=$(pending)
  if [ "${p:-0}" -eq 0 ] && [ "$d" -eq 0 ] && [ "$v" -eq 0 ]; then
    break
  fi
  if [ "${p:-0}" -gt "$d" ] && [ $((v + d)) -lt "$SLOTS" ] && [ "$d" -lt "$MAX_DETAIL" ] \
     && [ "$(free_mb)" -ge "$MIN_FREE_MB" ]; then
    w=$((w + 1))
    $PY pipeline/extract_visual_detail.py --all --tasks wholebody face --skip-done \
      > $L/extract_visual_detail_w$w.log 2>&1 &
    echo "$(date -Is) detail worker $w started (visual $v, detail $((d + 1)), pending $p, done $(n_done))"
    sleep 120          # let it load its models and claim an ID before counting again
    continue
  fi
  sleep 60
done
echo "$(date -Is) all done: $(n_done) IDs with face behaviour, $(ls $ADOS_ROOT/work/*/wholebody/*_wholebody.json 2>/dev/null | wc -l) with whole-body"
grep -h "FAILED" $L/extract_visual_detail_w*.log
echo "$(date -Is) end"
