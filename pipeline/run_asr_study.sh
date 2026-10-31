#!/usr/bin/env bash
# ASR fine-tuning on the 15 labelled IDs: LoRA on Whisper large-v3 by 5-fold ID cross-validation
# (train_asr_lora.py: train, then transcribe each fold's held-out IDs), then the character error rates.
# The zero-shot comparison (run_asr.py on the original models) was stopped on 2026-10-23 at the user's
# decision: off-the-shelf Whisper is clearly not good enough here; the earlier Whisper transcripts serve as
# the baseline. Start it as its own systemd unit with a memory cap:
#   systemd-run --user --unit=gen3-asr-study -p MemoryMax=40G -p WorkingDirectory=$PWD \
#     /bin/bash -c 'pipeline/run_asr_study.sh >> $ADOS_ROOT/logs/run_asr_study.log 2>&1'
set -u
# Release layout (2026-10-30): run from anywhere; the code is in <repository>/pipeline, every output under $ADOS_ROOT
# (default <repository>/ados_root, see pipeline/gen3_paths.py); PY is the Python of the measurement environment.
cd "$(dirname "$0")/.."
export ADOS_ROOT=${ADOS_ROOT:-$PWD/ados_root}
PY=${PY:-python}
L=$ADOS_ROOT/logs; mkdir -p "$L"
echo "$(date -Is) start"
$PY pipeline/train_asr_lora.py --model large-v3 --tag v1 >> $L/train_asr_lora_v1.log 2>&1
echo "$(date -Is) trained and decoded"
for s in large-v3-lora-v1_detector30 large-v3-lora-v1_oracle30; do
  $PY pipeline/evaluate_asr.py --system "$s" > $L/evaluate_asr_$s.log 2>&1 \
    && echo "$(date -Is) scored $s: $(tail -1 $ADOS_ROOT/outputs/evaluation/asr_$s.tsv | cut -f5-10)"
done
echo "$(date -Is) end"
