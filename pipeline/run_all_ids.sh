#!/usr/bin/env bash
# gen3 pipeline for all 74 IDs, resumable: every step skips IDs that are already done,
# and a failure on one ID is logged ("<ID>: FAILED" + traceback) without stopping the others.
# Run from the repository root:
#   nohup pipeline/run_all_ids.sh > $ADOS_ROOT/logs/run_all_ids.log 2>&1 &
# WORKERS visual workers (default 3, which keeps an RTX 4090 at ~95%) share the IDs
# through lock files; a new worker starts only while fewer than WORKERS are running.
set -u
# Release layout (2026-10-30): run from anywhere; the code is in <repository>/pipeline, every output under $ADOS_ROOT
# (default <repository>/ados_root, see pipeline/gen3_paths.py); PY is the Python of the measurement environment.
cd "$(dirname "$0")/.."
export ADOS_ROOT=${ADOS_ROOT:-$PWD/ados_root}
PY=${PY:-python}
WORKERS=${WORKERS:-3}
L=$ADOS_ROOT/logs; mkdir -p "$L"
n_visual() { pgrep -fc "^$PY pipeline/extract_visual.py" || true; }

echo "$(date -Is) start"
# audio (about 1 min per ID): session wav -> WavLM -> child / adult speech probabilities
(
  $PY pipeline/build_session_audio.py --all --skip-done > $L/build_session_audio_all.log 2>&1
  $PY pipeline/extract_wavlm_features.py --all --skip-done > $L/extract_wavlm_features_all.log 2>&1
  $PY pipeline/apply_role_detector.py --skip-done > $L/apply_role_detector.log 2>&1
  echo "$(date -Is) audio done"
) &
audio=$!

# visual (about 1 h per ID per worker)
workers=()
for w in $(seq 1 "$WORKERS"); do
  while [ "$(n_visual)" -ge "$WORKERS" ]; do sleep 30; done
  $PY pipeline/extract_visual.py --all --skip-done > $L/extract_visual_all_w$w.log 2>&1 &
  workers+=($!)
  echo "$(date -Is) visual worker $w started"
  sleep 60
done
wait "$audio" "${workers[@]}"
# workers started before this script (labelled IDs) may still hold an ID
while [ "$(n_visual)" -gt 0 ]; do sleep 30; done
echo "$(date -Is) visual done: $(ls $ADOS_ROOT/work/*/visual/*_visual.json | wc -l) IDs"

$PY pipeline/identify_persons.py --all --skip-done > $L/identify_persons_all.log 2>&1
echo "$(date -Is) identities done: $(ls $ADOS_ROOT/outputs/*/visual/*_identities_v2.json | wc -l) IDs"
grep -h "FAILED" $L/*_all.log $L/apply_role_detector.log $L/extract_visual_all_w*.log
echo "$(date -Is) end"
