# ados2-activity-specific-associations

Code for "Activity-specific associations of automatically quantified language, voice, and movement features with ADOS-2
Social Affect scores", a study submitted to *Frontiers in Psychiatry*.

The study examined whether associations between automatically quantified behavioral features and clinician-rated
social communication and interaction difficulties, as indexed by the ADOS-2 Social Affect (SA) score, vary across
assessment activities, and whether the activity characteristics described in the manual can help predict where these
associations emerge. From 59 Module 2 recordings of one site, the child and the examiner were told apart and measured
automatically from one camera (language, voice, and movement: the examiner's words, the voice, the body and the face).
Four features were computed in each of ten hand-marked activities; five activity-feature pairs and the expected sign
of each correlation with the SA score were taken from the manual before measuring and tested with rank correlations,
permutation tests and a within-child shuffle of the activity labels. A broad set of 55 frozen features of the child,
the examiner and the dyad, measured per activity or pooled, was evaluated by nested cross-validated ridge regression.
The measurements were checked against hand transcripts, a second estimator and a blind rater.

## What the repository contains, and what it does not

It contains the code that processes the recordings (people, faces, speech and transcript extraction; separation of the
child and the examiner), builds the feature tables, runs every analysis, validation, robustness and sensitivity
analysis of the main text and the supplement, and writes the tables and figures; the frozen feature list
(`config/feature_set_v2.json`); the frozen design of the five pairs (`pairs/src2/ados_pre/design_speakerfree.py` and
its hash record `pairs/outputs2/design_speakerfree_frozen.json`); and templates of the analysis settings (`config/`).
It also contains the training code of the speech-role detector (`pipeline/train_role_detector.py`) and of the Whisper
fine-tuning (`pipeline/train_asr_lora.py`, `pipeline/train_asr_lora_final.py`).

It does not contain any data: no recordings, audio, frames or images, no transcripts, no hand-marked activity spans,
no ADOS-2 scores or other labels, no participant IDs, no feature tables, results or logs. The weights of the
speech-role detector and of the fine-tuned speech recognizer were trained on the children's voices and are not
distributed. Third-party models are not included either; they are listed below with their versions and sources (as in
Supplementary Data Sheet 2, F2) and must be obtained from their providers under their own licenses.

## Layout

```
pipeline/    recordings -> per-frame time series of the child and the examiner (GPU)
             gen3_paths.py (all paths), gen3_common.py (provenance, I/O), gen3_visual.py, gen3_features.py,
             gen3_onnx.py, gen3_whisper_timing.py, vendor/pyfeat_mt/ (py-feat multitask model code, MIT)
             build_manifest, build_session_audio, align_manual_transcripts, extract_wavlm_features,
             train_role_detector, apply_role_detector, tune_role_postprocessing (+ feature_agreement),
             extract_visual, identify_persons, export_roles, extract_audio_primitives, extract_visual_detail,
             export_roles_detail, run_asr, train_asr_lora, train_asr_lora_final, import_ados_labels,
             run_all_ids.sh, run_visual_detail.sh, run_asr_study.sh
features/    mm_features.py (the 51 broad-set features per span), mm_quality_check.py (recording-condition
             covariates), frontiers_session_from_gen3.py (session files read by pairs/)
pairs/       the four pre-specified features and the statistics of the five designated pairs (RQ1, RQ2),
             Table 1, numbers.json; its own README.md describes it (run with pairs/run_all.sh)
analysis/    one-sided tests of the pairs, the specificity test and other pre-specified analyses, the broad set
             (H1-H4, feature level), robustness and sensitivity analyses
validation/  speech features against hand transcripts, two-estimator reliability, the blind rater (item cutting,
             rating page, agreement), error versus SA, the head-turn anchor check, detector and transcript accuracy
figures/     Figures 1-6 and Supplementary Figures S1-S2
tables/      LaTeX tables (Tables 2-3 and Supplementary Tables, Data Sheet items)
config/      feature_set_v2.json (frozen) and templates of the settings
env/         requirements.lock.txt, constraints.txt, requirements.freeze_2026-10-30.txt
```

## Environment

- Linux (the study used Ubuntu 22.04.5), an NVIDIA GPU with CUDA (the study used one RTX 4090, 24 GB, driver 550,
  CUDA 12 builds of torch) for the measurement pipeline, and ffmpeg / ffprobe (4.4.2). Everything after the
  measurement runs on the CPU.
- Measurement pipeline, broad set, validation, figures and tables: Python 3.10 (3.10.12). Install the exact versions
  of `env/requirements.lock.txt` with the pins of `env/constraints.txt` (the torch wheels are the `+cu126` builds of
  the PyTorch index):

  ```
  python3.10 -m venv .venv-pipeline
  .venv-pipeline/bin/pip install -r env/requirements.lock.txt -c env/constraints.txt \
      --extra-index-url https://download.pytorch.org/whl/cu126
  ```

  `swift-f0` was installed with `--no-deps`. Install only `onnxruntime-gpu`, never `onnxruntime` beside it.
  `env/requirements.lock.txt` is the environment in which the measurements were made (frozen 2026-10-23).
  `env/requirements.freeze_2026-10-30.txt` is the same environment on the day of release; it differs only by packages
  added for the figure-image tools that are not distributed (accelerate, diffusers and their dependencies) and by
  huggingface_hub 1.33.0 in place of 2.2.0.
- `pairs/`: Python 3.12 (3.12.3) with `pairs/requirements.txt` (numpy 2.5.1, pandas 3.0.3, scipy 1.18.0,
  scikit-learn 1.9.0, matplotlib 3.11.1, pyyaml, openpyxl, tqdm). The scripts of `analysis/`, `tables/` and
  `figures/` that import `pairs/src` ran in the Python 3.10 environment above.

  ```
  python3.12 -m venv .venv-pairs
  .venv-pairs/bin/pip install -r pairs/requirements.txt
  ```

### External models

Put them under `$ADOS_ROOT/models/` (Hugging Face downloads go to `$ADOS_ROOT/models/huggingface/`, which
`gen3_paths.setup_runtime_env()` sets). Versions as in Supplementary Data Sheet 2 (F2).

| Model (version) | Used for | Where to get it | Place |
|---|---|---|---|
| YOLO11x-pose (`yolo11x-pose.pt`, ultralytics 8.4.183) | people and 17 body keypoints | Ultralytics release assets | `models/ultralytics/yolo11x-pose.pt` |
| InsightFace `buffalo_l` (SCRFD-10GF `det_10g`, `1k3d68`, ArcFace `w600k_r50`; insightface 2.1) | faces, 68 landmarks, head pose, mouth opening, face embedding | InsightFace model zoo (non-commercial terms) | `models/insightface/models/buffalo_l/` |
| WavLM-large (`microsoft/wavlm-large`) | speech-role detector features | Hugging Face | downloaded to `models/huggingface/` |
| pyannote `speaker-diarization-community-1` (pyannote.audio 4.0.7) | baseline diarizer (validation only) and speaker embeddings (computed, not used by any feature) | Hugging Face, gated: accept the terms and log in | `models/huggingface/` |
| Whisper large-v3 (`openai/whisper-large-v3`, revision 06f233fe06e710322aca913c1bc4249a0d71fce1; transformers 5.20.2) | transcript for the attention-bid words, after LoRA fine-tuning | Hugging Face | `models/huggingface/` |
| RTMW-l (`rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip`, ONNX) | 133 whole-body keypoints (second trunk estimator) | `https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/` | `models/rtmw/x384/end2end.onnx` (the FP16 fused file is made by `gen3_onnx.py`) |
| py-feat 2.1.5 multitask (`py-feat/face_multitask_v2`, revision d710b6f48edfed379ba422953ee2f123e250e698, `face_multitask_v28.safetensors`) | action units, valence, arousal, smile blendshapes, second head-pose estimator | Hugging Face (weights: research use only) | `models/huggingface/` (code in `pipeline/vendor/pyfeat_mt/`) |
| GaT (`gat_stwsge_gaze360_gf.ckpt`, idiap/gaze3d at f2c13de3ae1910878a25fe15fc809d9d03e83d8b) and Omnivore code (facebookresearch/omnivore at 1d55abdc8dfc7bd5cbf69316841ab804d0acf1ca) | three-dimensional gaze | GitHub (CC BY-NC 4.0) | `models/gaze/gat_stwsge_gaze360_gf.ckpt`, `models/gaze/src/omnivore/` |
| PretrainedSED BEATs (`BEATs_strong_1.pt`, release v0.0.1; code at 1aa47e482f7e89904cba2338999345025d8b4e36) | laughter (sound events) | GitHub fschmid56/PretrainedSED (MIT) | `models/pretrained_sed/BEATs_strong_1.pt`, `models/pretrained_sed/src/` |
| SwiftF0 0.3.0; Praat 6.1.38 via praat-parselmouth 0.4.7 | voice pitch (Praat as a check) | pip | (packages) |
| MeCab via fugashi 1.5.2, unidic-lite 1.0.8 | kana readings for the character error rate | pip | (packages) |

The speech-role detector (`wavlm_role_v1`) and the fine-tuned Whisper (`large-v3-lora-v1`) are trained by the code of
this repository on your own hand transcripts; their weights are written to `models/trained/`.

## Data root and inputs

All paths come from `pipeline/gen3_paths.py` and one environment variable:

```
export ADOS_ROOT=/absolute/path/to/a/data/folder   # default: <repository>/ados_root; use an absolute path
```

The code writes only under `$ADOS_ROOT`. Supply these inputs (none is distributed):

| Input | Place | Format |
|---|---|---|
| Recordings | `inputs/recordings/<ID>/video1.mp4, video2.mp4, ...` | MP4 (H.264 + AAC), one folder per child. Only the front camera files of 1440 x 1080 are used (`--camera`); a session is the concatenation of its files by video duration, in numeric order. The camera of the study stored 1440 x 1080 with a 4:3 pixel aspect, interlaced, 29.97 frames/s; x is multiplied by 4/3 before angles and distances. |
| Hand-marked activity spans | `inputs/task_segments.json` | JSON object keyed by participant ID; each value a list of rows `{"task_id": 1-10, "stage": ..., "stage_ja": ..., "t0": ..., "t1": ..., "dur": ...}`. `task_id` follows `pairs/src/ados_ffm/data.py` (1 construction, 2 make-believe play, 3 response to joint attention, 4 demonstration, 5 description of a picture, 6 telling a story from a book, 7 free play, 8 birthday party, 9 snack, 10 anticipation of a routine with objects). `t0`/`t1` are text on the session clock: `10:30`, `1:03:50` or the Japanese minutes-seconds form `1分40秒`; a row with an empty time is skipped; an interrupted activity has several rows with the same `task_id` (`pairs/src/ados_extract/task_segments.py`). |
| Hand transcripts for training | `inputs/transcripts_training/<ID>.csv` | CSV without header, one row per labeled interval: `type,start_s,end_s,value` on the annotators' clock (aligned to the session automatically). `type` is the speaker of an utterance (`子供` child, `検査者` examiner, `保護者` parent; `value` is the text) or an annotation of an utterance (`発話相手の有無`, `子供の発話状態`, `保護者の発話相手`). Text marks: `(?)` unintelligible; `(L)`, `(S)`, `(C)`, `(U)` laughing, shouting, crying, singing. The study used 15 sessions. |
| Hand transcripts for validation only | `inputs/transcripts_validation/<ID>.csv` | Same format; never used for training (the study used 11 sessions, 8 of them among the 59 analyzed). |
| ADOS-2 scores | `inputs/scores.xlsx` | One row per child. `pipeline/import_ados_labels.py` reads the original workbook's (Japanese) headers: `ID`, `性別` (sex), `生年月日` and `検査日` (birth and assessment dates; only the age in months is written out), `生活年齢` (age in days), `検査者` (examiner; replaced by E1, E2, ... at once), `属性` (site), the item columns `A-1_...` to `E-3_...`, `SA(対人的感情)`, `RRB(限定的・反復的行動)`, `SUM`, `Comparative Score`, `Diagnosis`; the item sets of SA and RRB are read from the formulas of those two columns, and the totals are recomputed with the algorithm's recoding (3 counts as 2; 7, 8, 9 as 0). `pairs/` reads the subset listed in `pairs/README.md` ("Score table"). |
| Cohort | `inputs/cohort.yaml` | `participant_ids: [...]` (template `config/cohort.example.yaml`) |
| Score corrections | `inputs/score_overrides.yaml` | Template `config/score_overrides.example.yaml`; write `{}` when there are none (the file must exist). |
| Analysis settings | `inputs/analysis.yaml`, `inputs/analysis_shift_m10.yaml`, `inputs/analysis_shift_p10.yaml` | Copies of the templates in `config/`. |
| Rater's answers | `manifest/validity_annotation_<code>.tsv` | Exported by `validation/annotate_validity.html` (step 7). |

Model weights, outputs and intermediate files are written to `$ADOS_ROOT/{models,outputs,media,work,manifest,logs}`,
the analyses to `$ADOS_ROOT/analysis/`, and the tables and figures to `$ADOS_ROOT/paper/`.
Docstrings keep the paths of the research copy; read them as follows: `gen3/outputs`, `gen3/work`, `gen3/media`,
`gen3/manifest`, `gen3/models`, `gen3/logs` -> the same folders under `$ADOS_ROOT`; `gen3/frontiers/work/gen3_v1` ->
`$ADOS_ROOT/analysis`; `gen3/frontiers/config/{cohort_59.yaml, score_overrides.yaml, gen3_v1.yaml}` ->
`$ADOS_ROOT/inputs/{cohort.yaml, score_overrides.yaml, analysis.yaml}`; `gen3/frontiers/config/feature_set_v2.json`
-> `config/feature_set_v2.json`; `gen3/frontiers/code/2_analysis` (or `code/2_analysis`) -> `pairs/`;
`gen3/scripts` -> `pipeline/`, `features/`, `analysis/`, `validation/`, `figures/`, `tables/`;
`gen3/frontiers/paper/latex/{figures_v2, v2/tables}` -> `$ADOS_ROOT/paper/{figures, tables}`;
`gen3/venv/bin/python` -> the Python 3.10 environment. "The 15 labeled IDs" and "74 IDs" are the study's training
sessions and recordings.

## Commands, from the recordings to the tables and figures

Run from the repository root with `PY3=.venv-pipeline/bin/python` (Python 3.10) unless stated. Each script of
`pipeline/` takes `--participant-id ID ...`, nothing (the training sessions) or `--all` (every recording), and
`--skip-done`. Steps marked GPU need CUDA. Processing times of one 42-min session on one RTX 4090 are in
Supplementary Data Sheet 2 (F2).

**1. Manifest and labels**

```
$PY3 pipeline/build_manifest.py                                         # manifest/participants.{json,tsv}
$PY3 pipeline/import_ados_labels.py --scores $ADOS_ROOT/inputs/scores.xlsx --sheet "<sheet name>"
                                                                         # manifest/ados_labels_v1.tsv
```

**2. Audio: session audio, hand transcripts, speech-role detector (GPU)**

```
$PY3 pipeline/build_session_audio.py --all --skip-done
$PY3 pipeline/align_manual_transcripts.py                               # training transcripts -> outputs/<ID>/reference/
$PY3 pipeline/extract_wavlm_features.py --all --skip-done
$PY3 pipeline/train_role_detector.py                                    # leave-one-session-out: wavlm_role_v1, models/trained/
$PY3 pipeline/apply_role_detector.py --skip-done                        # the other sessions: mean of the 15 models (ens15)
$PY3 pipeline/tune_role_postprocessing.py --apply-unlabelled            # post-processing pp1 (leave-one-out; all others)
```

**3. Video: people, faces, persons, child and examiner (GPU)**

```
$PY3 pipeline/extract_visual.py --all --skip-done                       # 3 workers in parallel saturate one RTX 4090
$PY3 pipeline/identify_persons.py --all --skip-done                     # persons, the child (mouth vs detector), visual check sheet
$PY3 pipeline/export_roles.py --all --skip-done                         # outputs/<ID>/roles/<ID>_roles_v2.npz
```

`pipeline/run_all_ids.sh` runs, for all recordings and resumably, the session audio, the WavLM features, the
ensemble detector, `extract_visual.py` (in parallel workers) and `identify_persons.py` (the training,
the post-processing and `export_roles.py` are run separately). The study checked the
child-examiner assignment visually on the face sheet `outputs/<ID>/visual/<ID>_identities_v2.jpg` of every recording.

**4. Second pass: audio primitives, whole body, face behavior and gaze (GPU)**

```
$PY3 pipeline/extract_audio_primitives.py --all --skip-done             # loudness, F0, sound events, speaker embeddings
$PY3 pipeline/extract_visual_detail.py --all --tasks wholebody face --skip-done   # or pipeline/run_visual_detail.sh
$PY3 pipeline/export_roles_detail.py --all --skip-done                  # outputs/<ID>/roles_detail/<ID>_roles_detail_v2.npz
```

**5. Transcript: Whisper large-v3 fine-tuned with LoRA (GPU)**

```
$PY3 pipeline/train_asr_lora.py --model large-v3 --tag v1               # 5-fold CV on the training sessions; transcribes held-out ones
$PY3 pipeline/train_asr_lora_final.py --tag v1                          # final model on all training sessions; transcribes the others
```

(`pipeline/run_asr_study.sh` runs the first command and the character error rates of step 7.)

**6. Features and the pre-specified analyses of the five pairs**

```
$PY3 features/mm_features.py --all --workers 12                         # outputs/<ID>/mm/<ID>_mm_features_v2.json (broad set)
$PY3 features/mm_quality_check.py --feature-version v2                  # manifest/recording_conditions_v1.tsv (covariates)
$PY3 features/frontiers_session_from_gen3.py                            # analysis/sessions/<ID>/<ID>_multimodal_session_v1.json
cp config/analysis.example.yaml $ADOS_ROOT/inputs/analysis.yaml         # then fill in scores_sheet, sample, expected_n
ADOS_CONFIG=$ADOS_ROOT/inputs/analysis.yaml PY=$PWD/.venv-pairs/bin/python pairs/run_all.sh   # Python 3.12; run_all.sh cds into pairs/
export ADOS_CONFIG=$ADOS_ROOT/inputs/analysis.yaml
$PY3 analysis/onesided_designated_v2.py                                 # one-sided p, q, bounds, q16, q_exam
```

`pairs/run_all.sh` ends with `paper/round3_calcs.py`, whose internal reproduction check stops on these measurements
(as in the study: 0.4539 against 0.4517, a difference in how the duration is taken); no number of the manuscript
comes from it, and the trunk-tilt threshold sensitivity comes from `frontiers_extra_v1.py --only-tilt` below.

6.3 Boundary sensitivity: write `$ADOS_ROOT/analysis/sensitivity/task_segments_shift_m10.json` and
`..._shift_p10.json`, copies of `task_segments.json` with every `t0` and `t1` moved by -10 s and +10 s (written as
`H:MM:SS`, other fields unchanged; the study made these two files outside the scripts), then

```
for s in m10 p10; do cp config/analysis_shift_$s.example.yaml $ADOS_ROOT/inputs/analysis_shift_$s.yaml
  ADOS_CONFIG=$ADOS_ROOT/inputs/analysis_shift_$s.yaml .venv-pairs/bin/python pairs/scripts/extract_task_features.py; done
$PY3 analysis/frontiers_extra_v1.py --final                             # specificity, adjustments, prediction, examiners,
                                                                         # head-turn pseudo-response, boundaries, power
$PY3 analysis/frontiers_extra_v1.py --final --only-tilt                 # trunk-tilt threshold sensitivity
```

The `--smoke` option of the analysis scripts runs everything on a random target without reading the SA score.
`--final` refuses to overwrite an existing result (each pre-specified analysis is run once).

**7. Validation**

```
$PY3 validation/frontiers_validate_speech_v1.py                         # training transcripts only: validation/speech_12.*
$PY3 validation/frontiers_error_vs_sa_v1.py                             # robustness/error_vs_sa.* (12 children)
$PY3 pipeline/align_manual_transcripts.py --participant-id <validation IDs>
$PY3 validation/frontiers_validate_speech_v1.py                         # all transcripts: validation/speech_20.*
$PY3 validation/frontiers_error_vs_sa_v1.py --n-transcribed 20          # robustness/error_vs_sa_20.*
$PY3 validation/frontiers_headturn_anchor_check_v1.py                   # analysis/validation_transcripts/headturn_anchor_check.*
$PY3 validation/frontiers_reliability_v1.py                             # two estimators: trunk angle, head yaw
$PY3 validation/make_validity_items.py                                  # 10-s clips and frames for the blind rater (media/validity_v1/)
#   open validation/annotate_validity.html in a browser, choose media/validity_v1/, rate, export the TSV to
#   $ADOS_ROOT/manifest/validity_annotation_<code>.tsv (the page never uploads anything)
$PY3 validation/frontiers_rating_agreement_v1.py --annotator <code>
$PY3 validation/evaluate_diarization.py --system wavlm_role_v1_t05      # detector, leave-one-session-out (training sessions)
$PY3 validation/run_pyannote_diarization.py && $PY3 validation/evaluate_diarization.py --system pyannote_community1
$PY3 validation/evaluate_diarization.py --system wavlm_role_v1_ens15_pp1 --participant-id <validation IDs>
$PY3 validation/evaluate_asr.py --system large-v3-lora-v1_detector30    # character error rate, cross-validated
$PY3 validation/evaluate_asr.py --system large-v3-lora-v1_detector30 --participant-id <validation IDs> --out-suffix _new11
```

The output name `speech_<n>` follows the number of cohort children with an aligned transcript (12 and 20 in the
study); Table 3 uses `speech_20`, Supplementary Table S10 both.

**8. The broad set of 55 features**

```
$PY3 analysis/frontiers_map_v2.py --stage all                           # H1-H3, analysis/map/ (checks config/feature_set_v2.json)
$PY3 analysis/frontiers_map_identity_v1.py --final                      # H4
$PY3 analysis/frontiers_map_features_v1.py --final --workers 20         # feature level (about 3 h on 20 processes)
$PY3 analysis/frontiers_map_features_posthoc_v1.py                      # post hoc checks of the top ten
$PY3 analysis/frontiers_robustness_v1.py --final                        # within ASD, RRB, power, halves, map vs pairs
```

**9. Tables and figures** (written to `$ADOS_ROOT/paper/tables` and `$ADOS_ROOT/paper/figures`)

```
$PY3 tables/make_tables_v2.py                   # tab_validity, tab_activities, tab_featureset, tab_s_adjust, tab_s_boundary,
                                                 # tab_s_examiner, tab_s_tilt, tab_s_map
$PY3 tables/make_tables_features_v2.py          # tab_whose, tab_s_features_{top,stability,ablation,sparse,first60}
$PY3 tables/make_tables_robustness_v2.py        # tab_sensitivity, tab_s_{within_asd,power,rrb,map_checks,error_vs_sa}
$PY3 tables/make_tab_lexicon_v2.py              # tab_s_lexicon
$PY3 figures/make_figures_results_v2.py --out-dir=$ADOS_ROOT/paper/figures cells across
$PY3 figures/make_fig_broadset_map.py --lang en
$PY3 figures/sepA_data.py --pid ID --labelled-pid ID
$PY3 figures/detect_on_image.py --image IMAGE
$PY3 figures/make_fig_separation.py --pid ID --t0 SECONDS --a-image IMAGE --a-t SECONDS --lang en
$PY3 figures/make_fig_measured_print.py --pid ID --t SECONDS --image IMAGE --lang en
$PY3 figures/make_fig_activities_print.py --pid ID --image-dir DIR --lang en
```

Figures 1-3 and Supplementary Figures S1-S2 show one child's recording. In the manuscript their photographs are
synthetic images made with generative AI from real frames; the image tools and the images are not distributed, so
these scripts take the session and an image of your own as arguments.

## Manuscript items and the code that produces them

Paths of outputs are under `$ADOS_ROOT/analysis/` unless stated. "Typed from" means that the LaTeX of the table was
written by hand from the files named.

| Item | Content | Code | Output files |
|---|---|---|---|
| Table 1 | children and activities | `pairs/paper/make_table_sample.py` (run by `pairs/run_all.sh`) | `paper/results/round2/table_sample.tex` |
| Table 2 | signals of each person and the 55 features | `figures/make_fig_separation.py` (`--table-out`) | `$ADOS_ROOT/paper/tables/tab_signals.{tex,md}` |
| Table 3 | measurement validity | `validation/frontiers_validate_speech_v1.py`, `frontiers_headturn_anchor_check_v1.py`, `frontiers_reliability_v1.py`, `frontiers_rating_agreement_v1.py`; `tables/make_tables_v2.py` | `tab_validity.tex` from `validation/speech_20.json`, `validation_transcripts/headturn_anchor_check.tsv`, `validation/reliability_59.json`, `rating/agreement_<code>.json` |
| Table 4 | agreement of each feature across activities | `pairs/scripts2/report_feature_task_similarity.py`, `pairs/paper/collect_numbers.py`, `pairs/paper/round1_extra.py` | typed from `paper/numbers.json` (`similarity`), `paper/results/round1/icc_ci.csv` |
| Table 5 | the five designated pairs | `pairs/scripts2/run_exp2_speakerfree.py`, `run_exp2_control.py`, `pairs/paper/round1_extra.py`, `round2_calcs.py`; `analysis/onesided_designated_v2.py` | typed from `paper/numbers.json` (`primary`), `paper/results/onesided_v2/designated_onesided.csv` |
| Table 6 | differences between activities | `pairs/paper/collect_numbers.py` | typed from `paper/numbers.json` (`task_diffs`) |
| Table 7 | specificity of the five pairs as a whole | `analysis/frontiers_extra_v1.py` (rq3) | typed from `extra/extra_v1.json` |
| Figure 1 | separating the child and the examiner | `figures/make_fig_separation.py` (+ `sepA_data.py`, `detect_on_image.py`) | `paper/figures/separation/fig_separation_en.png` |
| Figure 2 | what is measured | `figures/make_fig_measured_print.py` (+ `make_fig_combined.py`, `make_fig_feature_modalities.py`) | `paper/figures/fig_measured.png` |
| Figure 3 | demonstration task and large trunk tilt rate | `figures/make_fig_activities_print.py --only demo` | `paper/figures/fig_act_demo.png` |
| Figure 4 | the five pairs against the SA score | `figures/make_figures_results_v2.py cells` | `fig3_cells.pdf` |
| Figure 5 | four features in four activities | `figures/make_figures_results_v2.py across` | `fig5_across.pdf` |
| Figure 6 | the broad set by span and block | `analysis/frontiers_map_v2.py`; `figures/make_fig_broadset_map.py` | `map/cells.tsv` -> `fig7_map.png` |
| Table S1 | activities and feature availability | `pairs/scripts2/build_tables.py`; `tables/make_tables_v2.py` | `tab_activities.tex` from `outputs2/{labels_min,task_durations}.csv` and `tables/flow.json` (no script writes `flow.json`; see Notes) |
| Table S2 | attention-bid expressions | `tables/make_tab_lexicon_v2.py` | `tab_s_lexicon.tex` |
| Table S3 | derivation of the signs | text of the manuscript (no computation) | - |
| Table S4 | adjusted correlations | `analysis/frontiers_extra_v1.py` (adjust) -> `tables/make_tables_v2.py`; continuation from `pairs/paper/round1_adjustments.py`, `round1_extra.py`, `round2_calcs.py`, `analysis/onesided_designated_v2.py` | `tab_s_adjust.tex`; `paper/results/round1/{adjust,partial_age_dur}.csv`, `round2/trunk_A7.json`, `onesided_v2/designated_onesided.csv` |
| Table S5 | activity boundaries shifted by 10 s | step 6.3, `analysis/frontiers_extra_v1.py` (boundary) -> `tables/make_tables_v2.py` | `tab_s_boundary.tex` |
| Table S6 | trunk-tilt threshold | `analysis/frontiers_extra_v1.py --only-tilt` -> `tables/make_tables_v2.py` | `tab_s_tilt.tex` from `extra/tilt_threshold_v1.json` |
| Table S7 | trunk tilt close to all-or-nothing | `pairs/paper/trunk_zero_inflation.py`, `pairs/scripts2/run_exp2_control.py` | `paper/results/trunk_zero_inflation.txt`, `outputs2/exp2_control_speakerfree/points.csv` |
| Table S8 | features pooled over the assessment | `pairs/paper/pooled_vs_activity.py` | `paper/results/pooled/{cells,designated_vs_pooled}.csv` |
| Table S9 | the broad set (summary) | `analysis/frontiers_map_v2.py`, `frontiers_map_identity_v1.py` | typed from `map/observed.json`, `map_identity/identity.json` |
| Table S10 | measurement error against the SA score | `validation/frontiers_error_vs_sa_v1.py` -> `tables/make_tables_robustness_v2.py` | `tab_s_error_vs_sa.tex` from `robustness/error_vs_sa{,_20}.json` |
| Table S11 | removing each examiner's children | `analysis/frontiers_extra_v1.py` (examiner) -> `tables/make_tables_v2.py` | `tab_s_examiner.tex` |
| Table S12 | sensitivity: ASD-spectrum children, RRB score | `analysis/frontiers_robustness_v1.py` -> `tables/make_tables_robustness_v2.py` | `tab_sensitivity.tex` |
| Figure S1 | response to joint attention | `figures/make_fig_activities_print.py --only rja` | `fig_act_rja.png` |
| Figure S2 | free play | `figures/make_fig_activities_print.py --only free` | `fig_act_free.png` |
| Data Sheet 1 (L1, L2) | literature search | not produced by code | - |
| Data Sheet 2, F1 | the frozen broad feature set | `config/feature_set_v2.json`; `tables/make_tables_featureset_v2.py` | `tab_featureset.tex` |
| Data Sheet 2, F2 | pipeline, models, settings, times, published accuracy | written from the environment and the model cards (this README, `env/`) | - |
| Data Sheet 2, F3 | sensitivity to the extraction constants | `pairs/paper/round1_sensitivity.py` | `paper/results/round1/sensitivity.csv` |
| Data Sheet 2, F4 | formulas of the dyad features | `features/mm_features.py` (definitions) | - |
| Data Sheet 3, R1 | sixteen pairs | `pairs/scripts2/run_exp2_control.py` | `outputs2/exp2_control_speakerfree/cells.csv` |
| R2 | specificity statistic, three definitions | `analysis/frontiers_extra_v1.py` | `extra/extra_v1.json` (rq3) |
| R3 | every entry of the broad set | `analysis/frontiers_map_v2.py` -> `tables/make_tables_v2.py` | `tab_s_map.tex` |
| R4, R6, R7, R8, R15 | stability selection, ablation, sparse models, first 60 s, whose behavior | `analysis/frontiers_map_features_v1.py` -> `tables/make_tables_features_v2.py` | `map_features/` |
| R5 | post hoc top ten | `analysis/frontiers_map_features_posthoc_v1.py` -> `tables/make_tables_features_v2.py` | `map_features/posthoc_top.tsv` |
| R9-R12 | within ASD, power, RRB, checks of the broad set | `analysis/frontiers_robustness_v1.py`, `frontiers_map_identity_v1.py` -> `tables/make_tables_robustness_v2.py` | `robustness/`, `map_identity/` |
| R13 | the three examiners | `pairs/paper/round1_adjustments.py`, `round2_calcs.py` | `paper/results/round1/examiners.csv`, `round2/examiner_rho.csv` |
| R14 | why a feature has no value | `pairs/paper/round1_missing.py`, `round2_calcs.py` | `paper/results/round1/missing.csv`, `round2/missing_{sa,headturn_groups}.csv` |
| R16 | leave-one-child-out prediction from the five pairs | `analysis/frontiers_extra_v1.py` (predict) | `extra/extra_v1.json` |
| R17 | pairs selected from the data | `pairs/paper/selection_nested_cv.py` | `paper/results/selection/` |

Numbers quoted in the text come from the same files: `paper/numbers.json` (RQ1, RQ2), `extra/extra_v1.json`
(specificity, pseudo-response baseline of the head turn, power), `map/observed.json` and the permutation outputs of
`analysis/` (broad set), `validation/`, `rating/` and `robustness/` (validity), and the outputs of `pipeline/` and
`validation/evaluate_*.py` (detector F1, character error rate, person identification).

## License

The code of this repository is released under the MIT License (`LICENSE`). Third-party code under
`pipeline/vendor/pyfeat_mt/` is MIT-licensed by its authors (its own `LICENSE`). The external models listed above are
not covered by this license; they keep their providers' terms (some of them for non-commercial or research use only).

## Notes and known gaps

- The tables marked "typed from" above (Tables 4-7, Supplementary Table S9) and the assembly of the manuscript and
  its supplement were done by hand or with typesetting scripts that need the manuscript's LaTeX sources; those scripts
  are not part of this repository. Every number in them is in the output files named.
- `analysis/tables/flow.json`, read by `tables/make_tables_v2.py` for Supplementary Table S1 (per activity: children
  with spans of at least 20 s, interrupted activities, children with each feature), was compiled outside the scripts;
  its counts can be read from `task_segments.json` and the two feature tables of `analysis/features/`.
- The boundary-shifted span files of step 6.3 were written outside the scripts (rule given above).
- `analysis/frontiers_extra_v1.py` also compares the five pairs with an earlier measurement of the same children
  (`old_vs_new`); that measurement is not part of this repository and the manuscript does not report the comparison.
  Without it the section holds missing values; nothing else changes.
- `features/mm_features.py` is set to version v2, the version of the frozen feature set (see its header). The R5
  "evidence" letters of the broad set (`analysis/frontiers_map_features_v1.py`, `VALIDATION`) are text constants.
- Some comments, docstrings, Markdown reports and figure labels of the Japanese versions of the figures are in
  Japanese, as are the column headers of the score workbook and of the hand transcripts that the code reads, and the
  attention-bid expressions (`BID_RE`), which are part of the method.
- `pairs/` has its own README (written for an earlier draft; its figure and table numbers are those of that draft).
