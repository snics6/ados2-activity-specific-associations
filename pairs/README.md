# pairs/ — the four manuscript features and the five designated pairs

> **Version 2 (December 2026).** Statements in this folder about how the five pairs were chosen, including those of
> the frozen design record, are corrected in `../CORRECTIONS.md` (section A). The License section below now points to
> the repository's license.
>
> **Release note (2026-10-30).** This folder is the analysis code of the four manuscript features and of the
> statistics of the five designated pairs, as used for the manuscript (copied from the authors' analysis folder; the
> only changes are that `${ADOS_ROOT}` and other environment variables are expanded in the paths of the configuration,
> `src/ados_config.py`, and that a home-folder path was removed from a comment of `paper/paper.mplstyle`). In this repository it runs on the session files that `features/frontiers_session_from_gen3.py`
> builds from the measurement pipeline, with the configuration `config/analysis.example.yaml` of the repository root.
> The text below was written for an earlier draft of the manuscript: its figure and table numbers are those of that
> draft, and the mapping to the published numbering is in the top-level `README.md`. The made-up example data set
> (`examples/synthetic/`) is not shipped; `examples/make_synthetic.py` writes it.

Code that computes the numbers, tables and figures of the manuscript on
activity-specific behavioural features from ADOS-2 Module 2 recordings
(submitted to *Frontiers in Psychiatry*, Computational Psychiatry section).
The pipeline starts from per-session JSON files (pose, face and transcribed
speech already extracted from the video) and from hand-marked activity spans,
computes four features per activity, relates them to the ADOS-2 Social Affect
(SA) total, and writes every number, table and figure the manuscript reports.

**No participant data are included.**  The session files, transcripts, score
table, participant lists and score corrections are not distributed.  The
repository contains a small made-up data set (`examples/synthetic/`) with the
same layout, so that the whole pipeline can be run end to end.

## Layout

```
config.example.yaml      keys of the configuration file (copy to config.yaml)
run_all.sh               every step in order, from the session files to the figures
requirements.txt         package versions the pipeline was verified with (see "Software versions")
src/ados_config.py       reads the configuration; all paths come from here
src/ados_extract/        feature extraction (windows.py: attention bids, head turn,
                         trunk tilt; dynamics/: silent fraction)
src/ados_ffm/            task names, cohort, score table, feature tables; BH correction
src2/ados_pre/           the five designated pairs, their signs and the test settings
                         (design_speakerfree.py), the 4 x 4 grid (design_control_speakerfree.py),
                         the permutation test and bootstrap (confirm.py)
outputs2/                design_speakerfree_frozen.json/.md: the record the statistics
                         check before running (see "Frozen specification")
scripts/                 extract_task_features.py
scripts2/                tables, statistics and regression/prediction analyses
paper/                   numbers.json, Table 1, the figures and the additional analyses
examples/make_synthetic.py   writes the made-up data set
examples/synthetic/      the made-up data set and its configuration
```

The file names and module names are those of the original analysis
repository, so that the provenance of every function can be traced.

## What produces what

All outputs go under `out_dir` (set in the configuration).

| Manuscript item | Produced by | Output file(s) |
|---|---|---|
| Figure 1 (design) | `paper/make_figures.py` (`overview`) | `paper/figures/fig1_overview.pdf` |
| Figure 2 (processing; schematic, no data) | `paper/make_figures.py` (`pipeline`) | `paper/figures/fig2_pipeline.pdf` |
| Figure 3 (five designated pairs) | `paper/make_figures.py` (`cells`) | `paper/figures/fig3_cells.pdf` |
| Figure 4 (adjusted correlations) | `paper/make_figures.py` (`adjusted`), from `round1_adjustments.py` and `round1_extra.py` | `paper/figures/fig4_adjusted.pdf` |
| Figure 5 (four features in four activities) | `paper/make_figures.py` (`across`) | `paper/figures/fig5_across.pdf` |
| Figure 6 (4 x 4 grid) | `paper/make_figures.py` (`grid`) | `paper/figures/fig6_grid.pdf` |
| Table 1 (children and activities) | `paper/make_table_sample.py` | `paper/results/round2/table_sample.tex` |
| Table 2 (agreement across activities) | `scripts2/report_feature_task_similarity.py`, `paper/collect_numbers.py`; intervals `paper/round1_extra.py` | `paper/numbers.json` (`similarity`), `paper/results/round1/icc_ci.csv` |
| Table 3 (five designated pairs) | `scripts2/run_exp2_speakerfree.py`, `scripts2/run_exp2_control.py`, `paper/collect_numbers.py`; q16 `paper/round1_extra.py`; q_exam `paper/round2_calcs.py` | `paper/numbers.json` (`primary`, `control`), `paper/results/round1/bh16.csv`, `paper/results/round2/examiner_perm.csv` |
| Table 4 (differences between activities) | `paper/collect_numbers.py` | `paper/numbers.json` (`task_diffs`) |
| Table 5 (prediction) | `scripts2/run_weights_sa.py`; intervals `paper/round3_calcs.py` | `outputs2/weights_sa/summary.json`, `paper/results/round3/calcs/loo_pred_ci.json` |
| Numbers in the text | `paper/collect_numbers.py` | `paper/numbers.json` |

Supplementary material:

| Content | Produced by |
|---|---|
| Sample (ages, A-1 and E-1 codes) | `paper/round2_calcs.py` (`codes_age.json`), `paper/collect_numbers.py` |
| Feature levels per activity | `scripts2/report_feature_task_similarity.py` (`levels.csv`), `scripts2/plot_task_boxplots.py` |
| Rank partial correlations (age, duration, examiner, A-1, E-1, SA less A-7) | `paper/collect_numbers.py`, `paper/round1_adjustments.py`, `paper/round1_extra.py` |
| The 4 x 4 grid with p and intervals | `scripts2/run_exp2_control.py` (`outputs2/exp2_control_speakerfree/cells.csv`) |
| Trunk tilt close to all-or-nothing | `paper/trunk_zero_inflation.py`, `paper/collect_numbers.py` (`leaning_zero`) |
| Three features by all ten activities | `paper/cells30_all_activities.py` |
| Features pooled over the assessment | `paper/pooled_vs_activity.py` |
| Unit-weighted composite | `scripts2/run_composite_sa.py` |
| Correlations among the pairs, least squares, coefficients | `scripts2/run_ols_sa.py` |
| Weights under least squares and ridge | `scripts2/run_weights_sa.py` |
| Leave-one-out prediction with other predictor sets, permutation null | `scripts2/run_ml_sa.py`, `paper/round3_calcs.py` (random forest null) |
| Pairs selected from the data | `paper/selection_nested_cv.py` |
| Expressions counted as attention bids | `paper/round3_calcs.py` (`bid_expressions.csv`) |
| Sensitivity to the extraction constants and the tilt threshold | `paper/round1_sensitivity.py`, `paper/round3_calcs.py` (`trunk_threshold.csv`) |
| Per-examiner values | `paper/round1_adjustments.py` (`examiners.csv`), `paper/round2_calcs.py` |
| Why a value is missing; missingness against the SA score | `paper/round1_missing.py`, `paper/round2_calcs.py` |
| RQ3 null reference, 16-comparison BH, leave-one-out range of rho | `paper/round3_calcs.py` |

The literature-search table of the supplement is not produced by this code.

## Running

1. Install the packages, preferably in a fresh virtual environment:

   ```
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

2. Run the made-up example:

   ```
   .venv/bin/python examples/make_synthetic.py      # only needed to regenerate it
   ADOS_CONFIG=examples/synthetic/config.yaml PY=.venv/bin/python ./run_all.sh
   ```

   The outputs go to `work/synthetic/`.  The statistics of the made-up data
   mean nothing, and numpy prints warnings about empty or constant inputs;
   the run only shows that every step completes.  It takes about 15 minutes,
   most of it in permutation tests and bootstraps of 10,000 to 20,000
   resamples.

3. For the real data, copy `config.example.yaml` to `config.yaml`, fill in
   the paths, and run

   ```
   ADOS_CONFIG=config.yaml PY=.venv/bin/python ./run_all.sh
   ```

   On the manuscript data (59 children) the whole run took 27 minutes on a
   16-core machine.  A real session file takes several GB of memory once
   loaded.  The extraction reads one at a time; `paper/round3_calcs.py` reads
   `JSON_WORKERS` (default 6) at the same time, so lower it on a machine with
   less than about 48 GB of memory.  `RF_WORKERS` sets the number of processes
   for the random-forest permutation null.

Each script can also be run on its own (`python scripts2/run_exp2_speakerfree.py`
and so on) once its inputs exist; the order in `run_all.sh` respects every
dependency.  Every script finds the configuration through `ADOS_CONFIG` or
`config.yaml`.

## Inputs

### Session files

`<data_root>/<ID>/<ID>_multimodal_session_v1.json`, one per child.  The
pipeline reads these keys:

- `timeline`: list of frames, each with `time_sec`, `face` and `pose`.
  - `face`: list of detections with `role` (`child` or `examiner`),
    `det_score`, `role_confidence`, `head_pose` (`yaw`, `pitch`, `roll`, degrees),
    `mar`, `bbox`.
  - `pose`: list of detections with `role`, `pose_quality`, `keypoints_px`
    (`nose`, `left_shoulder`, `right_shoulder`, ..., each with `x`, `y`,
    `visibility`), `features.torso_lean_deg` (degrees from upright) and
    `events` (list of `{type, ...}`).
- `speech_segments`: list of utterances with `start`, `end` (seconds), `text`,
  `speaker` (`child`, `examiner` or anything else for unattributed speech) and
  optionally `words` (list with `start`).  The silent fraction and the
  attention-bid rate do not use `speaker`.
- `task_segments` is present in the files but never read; the activity spans
  come from the hand-marked file below.

### Activity spans

`task_segments` in the configuration: a JSON object keyed by participant ID,
each value a list of rows `{task_id, stage, stage_ja, t0, t1, dur}`.  `task_id`
is 1-10 in the order of `ados_ffm.data.TASK_JA`.  `t0` and `t1` are text such
as `10:30`, `1:03:50` or `1分40秒`; a row with an empty time is skipped.  An
activity interrupted and resumed has several rows with the same `task_id`;
they are kept as separate stretches.

### Cohort

`cohort` in the configuration: YAML with `participant_ids: [ ... ]`.

### Score table

`scores` in the configuration, `.xlsx` (sheet `scores_sheet`) or `.csv`, one
row per child.  Only these columns are read, matched by their exact header;
any other column in the file is never loaded:

| Column | Used for |
|---|---|
| `ID` | participant ID (`-` is read as `_`) |
| `SA(対人的感情)` | SA total, the outcome |
| `RRB(限定的・反復的行動)`, `Comparative Score`, `SUM` | `labels_min.csv` |
| `生活年齢` | age in days |
| `性別` | `男` / `女` |
| `Diagnosis` | `Autism`, `Autism-spectrum` or `Non-ASD` (ADOS-2 classification) |
| `検査者` | examiner; replaced by A/B/C (most children first) as soon as it is read |
| `A-1_エコラリアではない全体的な言語水準`, `A-7_叙述的・慣習的・道具的・情報提供的な身振り`, `E-1_多動` | adjusted correlations, Table 1 |

### Score corrections

`score_overrides` in the configuration (optional), YAML:

```
scores:
  <ID>:
    SA(対人的感情): {value: 6, was: 7, source: why}
    SUM: {value: 12, was: 13, source: why}
sex:
  <ID>: {value: 男, source: why}
```

A correction is applied only when the table still holds the value in `was`;
otherwise the run stops, so a correction is never applied twice.

### Facts not in the score table

`sample` in the configuration holds what Table 1 reports but no input file
contains: the sex counts when they are known to differ from the score table
(`sex_boys`, `sex_girls`, `sex_source`), the recording lengths
(`recording_length_min`, as printed in the table) and the first language.

## Frozen specification

`src2/ados_pre/design_speakerfree.py` holds the five designated
activity-feature pairs, the sign of each, the family for the
Benjamini-Hochberg correction, the number of permutations and bootstrap
resamples and their seeds.  `outputs2/design_speakerfree_frozen.json` records a
hash of these settings.  `scripts2/run_exp2_speakerfree.py` stops if the
settings no longer hash to the recorded value, and `run_all.sh` checks the
same with `scripts2/freeze_design_speakerfree.py`, which never overwrites an
existing record.  The hash covers everything `design_payload()` in
`design_speakerfree.py` returns, including the stated rationale and
provenance texts, so an edit to any of them stops the statistics until the
record is renewed with `freeze_design_speakerfree.py --force`.  `n_by_cell`
in the record is the number of children per pair in the manuscript data; the
run does not use it.

## Software versions

The manuscript was produced with Python 3.12.3.  The extraction, the
statistics in `scripts2/` and `paper/round1_adjustments.py`,
`round1_missing.py`, `round1_sensitivity.py`, `round2_calcs.py` and
`round3_calcs.py` ran with the versions in `requirements.txt`.  The other
scripts in `paper/` (`collect_numbers.py`, `pooled_vs_activity.py`,
`selection_nested_cv.py`, `cells30_all_activities.py`, `round1_extra.py`,
`trunk_zero_inflation.py`, `make_table_sample.py`, `make_figures.py`) ran
with a second interpreter: numpy 2.4.6, pandas 3.0.3, scipy 1.17.1,
scikit-learn 1.8.0, matplotlib 3.10.9.  Running everything with
`requirements.txt` reproduces the manuscript's numbers (see "Verification").
The figures then carry the same text and numbers, but matplotlib 3.11.1
places some labels and tick labels slightly differently and changes the
cropped size of some figures by a few points; install matplotlib 3.10.9 to
obtain figure files laid out exactly as in the manuscript.

## Differences from the original analysis code

The code was copied from the analysis repository and the manuscript folder and
changed as little as possible:

- Paths: every location comes from the configuration (`src/ados_config.py`);
  no script names a local directory.  The original wrote under fixed folders
  and copied results into the manuscript folder; here everything goes to
  `out_dir`, and the copying step is gone (`scripts2/build_tables.py` keeps
  only the three table builders of the original `export_to_paper.py`).
- Score table: only the columns listed above are read, by exact header.  The
  original read the whole sheet and cached it as a CSV file.
- Dynamics extractor: the head-motion, body-motion, synchrony and
  cross-modal feature families were removed.  No reported number comes from
  them and none of them feeds the silent fraction or the activity length.
- Removed: experiments and designs that the manuscript does not report (earlier
  designs, their runs and reports), and the speaker-label audit tools, which
  need hand-labelled transcripts.  `paper/collect_numbers.py` no longer reads
  the earlier designs' outputs.
- Values that were typed into the scripts now come from the data or the
  configuration: the median activity durations in Figure 1 come from
  `numbers.json`, the examiner counts in Table 1 from `examiners.csv`, the sex
  counts and recording lengths from `sample` in the configuration.
- Defaults: `run_exp2_control.py`, `plot_task_boxplots.py` and
  `report_feature_task_similarity.py` default to the speaker-free feature set
  that the manuscript uses.

## Verification

On 16 October 2026, `run_all.sh` was run on the manuscript data (59
children) with the versions in `requirements.txt`, with the original analysis
repository removed from the import path, and its outputs were compared with
those of the original code:

- Feature tables: all 570 child-activity rows of both tables, and every
  column of the windows table and every column the dynamics table still
  computes, are identical to the original tables (largest difference 0).
- `numbers.json`: all 776 values are equal; 766 are bit-identical and the
  other 10 differ by at most 1.7e-16.  The keys the original carried for the
  earlier designs (`initiator`, `initiator_pairs`, `initiator_superseded`,
  `chain_counts`) are no longer produced.
- The 23 result files in `outputs2/` and the 31 files under `paper/results/`
  that the manuscript draws on are equal to the originals (largest numeric
  difference 3.6e-15).  `table_sample.tex` differs only in its first comment
  line, which names the script.
- Figures: `pdftotext` gives the same text and numbers for all six figures.
  With matplotlib 3.10.9 the extracted text, including its layout, is
  identical for all six; with 3.11.1 the layout differs in Figures 1, 2 and 4
  (see "Software versions").
- The made-up example runs to the end with the same import path.

## License

The MIT License of the repository (`../LICENSE`) applies to this folder.
Third-party components keep their own terms (`../README.md`, "Licenses of
third-party components").
