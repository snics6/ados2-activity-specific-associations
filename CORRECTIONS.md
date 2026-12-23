# Corrections and changes (version 2, December 2026)

This list corrects statements in version 1 of this repository (commit b682743, the version cited in the submitted
manuscript), which remains available as release `v1`. We keep version 1's code files byte-identical, except one comment
line and the texts drawn by four figure scripts (section D), so that the hashes recorded in the frozen design files and
in the outputs still match, and we correct the errors in them here. Line numbers refer to version 1. Dates and times are Japan time. Supplementary Note 3 of the
revised manuscript gives the history with dates.

## A. The history of the five designated pairs

| # | Where (version 1) | Statement | Correction |
|---|---|---|---|
| 1 | `pairs/src2/ados_pre/design_speakerfree.py:32-37`; the same claim at `:189-194` and in the frozen record (`pairs/outputs2/design_speakerfree_frozen.{json,md}`, `pairs_source`) | The two joint-attention measures were named "before any correlation on them existed"; the pairs and directions "come from the protocol, not from the data"; "the same practice was applied to activity 6, where the same directions were stated before the numbers and turned out to be wrong". | Incorrect. Before we froze the design (16 Sep 2026, 19:24), we had computed correlations of about 40 joint-attention quantities with SA, including these two, on the same children with the earlier processing pipeline, and we chose these two after examining them. In the same work (16 Sep 2026, 17:59 to 18:25), we had also computed the two quantities in the book story (activity 6), where they had the direction opposite to the designated one (attention-bid rate −0.221, head turn +0.308; Supplementary Table S21 of the revised manuscript). |
| 2 | `design_speakerfree.py:204-205`; frozen record (`status`). For the directions: `design_speakerfree.py:27`, `:187` (`directions_source`); `design_speakerfree_frozen.md:75`; `design_speakerfree_frozen.json` (`directions_source`) | The designated pairs and directions "were decided from the protocol, not from the data"; the directions "follow what each activity is meant to elicit". | Incorrect, for the reason in #1. We had also examined the other three pairs on the earlier measurements (the trunk tilt in the demonstration task as the same feature; the silent fraction as a closely related feature), and when we froze the design we had computed the correlations of all five pairs with SA. The designated directions are the signs of these correlations; two of them also follow directly from the manual's descriptions (#11). |
| 3 | `design_speakerfree.py:201-203`; frozen record | The operational details of the two joint-attention quantities were chosen by comparing "four" variants, "all of which pass BH for all five cells". | Incorrect. We compared six variants, on four cells that did not include the two silent-fraction pairs. |
| 4 | `design_speakerfree.py:156`; frozen record | The demonstration pair is "unchanged from the first design". | Incorrect. The first design (Design 1) did not include it; we first included it in the design "protocol4" (10 Sep 2026). |
| 5 | `design_speakerfree.py:182`; frozen record | In the audit, the mean chain length changed from "automatic ρ = +0.369 to manual ρ = −0.074 (the same 52 children)". | Incorrect. Our audit gives +0.356 (automatic labels) and −0.155 (manual labels) on the same 49 children (−0.149 with manual labels on all 52). +0.369 (52) is a different quantity (the chain length not split by who initiated it). We found −0.074 in no saved output and could not determine how it was obtained. |
| 6 | `pairs/outputs2/design_speakerfree_frozen.md:5` | "The five cells, signs and families are not changed after the results have been seen." | The cells, signs and families did not change, but after the correlations of the five pairs had been computed, two definitions and one computation did: the anchor of the head turn (16 Sep 2026, 20:01); the computation of the trunk feature, which we corrected on 15 Oct 2026 (the correlation of the trunk tilt pair in the earlier measurements changed from +0.343 to +0.389; Supplementary Table S23); and the attention-bid lexicon, from which we removed one expression (two written forms) on 16 Oct 2026 before freezing the design again (the published version). The lexicon change left every value of the five pairs unchanged. |
| 7 | `pairs/src2/ados_pre/design.py:4-6` (Design 1) | "Nothing here was chosen by looking at the feature-score correlation … exp1 never declared any of these six cells significant." | Incorrect. Five of the six cells had passed FDR in the exhaustive screen (Experiment 1). |
| 8 | `design.py:8`, `:42`, `:168`; `pairs/src2/ados_pre/confirm.py:104` | "pre-registered direction" | Incorrect. We did not publicly preregister any design. |
| 9 | `pairs/scripts2/freeze_design_speakerfree.py:8` | "Three of the five cells use features that are not in the feature tables yet." | Four cells (three features) had no count of children when we froze the design (16 Sep 2026, 19:24). |
| 10 | `pairs/README.md:221-223` | `n_by_cell` in the record is "the number of children per pair in the manuscript data". | It is the count from the earlier measurements (for example, 37 for the head turn; 40 in the manuscript). |
| 11 | `README.md:11-12` | The five pairs and the expected sign of each correlation "were taken from the manual before measuring". | We fixed the pairs before the reported measurements, but we chose them after we had examined their associations with SA on an earlier measurement of the same children (#1, #2). Of the five directions, two follow directly from the manual's descriptions and three involve our inference (Supplementary Table S3). |

## B. Other corrections

| # | Where (version 1) | Statement | Correction |
|---|---|---|---|
| 12 | `README.md:228` | "each pre-specified analysis is run once" | We corrected the ridge analysis of the broad set (`analysis/frontiers_map_v2.py`) on 25 Oct 2026, 01:10, after its first run (01:08) (penalty selection and prediction statistic; reasons in `frontiers_map_v2.py:12-17`). We keep the output of the first run (`map_invalid_run1/`). We did not change the feature list (same SHA-256, 2440e87e…); we last modified it at 00:16, before the first run. |
| 13 | `README.md`, table row R16 | `analysis/frontiers_extra_v1.py` (predict) gives the leave-one-child-out prediction from the five pairs. | The values in the submitted Data Sheet 3 (R16: ρ 0.27, MAE 2.88, permutation p 0.013) come from a run at 01:05 on 25 Oct 2026, before the correction in #12; we did not run that script again before submission. The released code applies the corrected penalty selection and gives ρ 0.30 (95% interval 0.03 to 0.54), MAE 2.83 and p 0.010. The revised manuscript reports these values. |
| 14 | `pairs/README.md:295-296` | License "Not yet chosen … all rights are reserved" | The repository is under the MIT License (`LICENSE`). Third-party components keep their own terms (`README.md`, "Licenses of third-party components"). |
| 15 | `analysis/frontiers_extra_v1.py:1`, `analysis/frontiers_map_v2.py:1`, `config/feature_set_v2.json` (`frozen_by`), `pipeline/feature_agreement.py:3`, `pipeline/tune_role_postprocessing.py:3` | References to planning documents (PLAN_v1, PLAN_v2, `docs/preregistration/…`) | These are our internal planning documents, and we did not include them in the repository. We registered none of them publicly; the folder name `docs/preregistration/` does not mean a public preregistration (#8). |
| 16 | `pairs/scripts2/run_exp2_speakerfree.py:4`; provenance of `design_speakerfree.py` | References to files not in the repository (`run_exp2_initiator.py`, `outputs2/speech_audit`, `outputs2/design_swap/`) | These files are in our earlier analysis repository, and we did not include them. We summarize the audit and the comparison of definitions in the Supplementary Material. |
| 17 | `analysis/frontiers_extra_v1.py:221` | The correlations of the five pairs with the SA score minus item A-7 (`target_SA_minus_A7`) | The script subtracts A-7 without the conversion of the manual (code 3 counted as 2), which applies to one child. The submitted Supplementary Table S4 (upper part, column "SA − A-7") came from it. The revised table takes this column from `pairs/paper/round1_adjustments.py` (`paper/results/round1/adjust.csv`), which applies the conversion. |
| 18 | `figures/make_fig_separation.py:76` (Table 2) | The column of the voice is headed "17 features", so the columns add up to 53 while the rows add up to 55. | The two features that combine face and voice are counted under voice: 19 features, as in Table 2 of the revised manuscript. |
| 19 | `tables/make_tables_v2.py:84` (Table 3) | The silent fraction is put in the voice family ("(V)"). | It belongs to the dyad family (I), as in Section 2.9 and Table 3 of the revised manuscript. That table gives the main values; all values are in Supplementary Table S25. |
| 20 | `tables/make_tables_robustness_v2.py:257` (note of Supplementary Table S10) | "No measure tracked the score at these sample sizes." | Replaced by the values in the revised note: all intervals included zero, and in the 12 children transcribed first the ratio of detected to hand-counted bids rose with the score (ρ = +0.69), as the note also states. |

## C. The word "pre-specified"

Version 1 calls the four manuscript features, the five pairs and several analyses "pre-specified". The revised
manuscript calls the pairs the five activity–feature pairs, uses "designated" for their activities and directions,
and states that we fixed the pairs in the frozen record before the reported measurements, after we had examined
their associations with the SA score on an earlier measurement of the same children (#1, #2). We fixed the broad feature set (55 features, including the four manuscript features)
before its analysis (#12), after we had analyzed an earlier version of it (53 features) on the same children;
Supplementary Note 3 of the revised manuscript gives the dates.

In the prose of `README.md` and `pairs/README.md`, version 2 replaces the word. The code, its comments, the
configuration and the frozen records keep it, because we keep them byte-identical (section D). Read "pre-specified"
there as "fixed before the reported measurements or analyses", not as "chosen without knowledge of the data". Every
occurrence in version 1 is listed below.

- Replaced in version 2: `README.md:46`, `:48`, `:199`, `:228`; `pairs/README.md:1`, `:3`.
- Kept: `analysis/frontiers_extra_v1.py:1`, `:71`, `:467`; `analysis/frontiers_map_features_posthoc_v1.py:1`, `:3`;
  `analysis/frontiers_map_identity_v1.py:212`; `analysis/frontiers_map_v2.py:507`, `:527`;
  `analysis/onesided_designated_v2.py:3`, `:13`; `config/analysis_shift_m10.example.yaml:1`,
  `config/analysis_shift_p10.example.yaml:1`; `config/feature_set_v2.json:5`, `:70` (the key `pre_specified_cells` is
  part of the frozen list's SHA-256); `figures/make_fig_feature_modalities.py:1`, `:33`;
  `pairs/src2/ados_pre/confirm.py:1`; `pairs/src2/ados_pre/design.py:1`, `:33`;
  `pairs/src2/ados_pre/design_control.py:11`; `pairs/src2/ados_pre/design_control_speakerfree.py:11`;
  `pipeline/gen3_paths.py:53`; `tables/make_tables_features_v2.py:217`, `:367`; `tables/make_tables_featureset_v2.py:3`,
  `:88`, `:113`; `tables/make_tables_robustness_v2.py:190`; `tables/make_tables_v2.py:121`, `:177`.

## D. What version 2 changes

- `README.md`: the title of the revised manuscript and a note at the top pointing here; the statements of #11 and #12
  rewritten, and the row R16 pointing to #13; "pre-specified" replaced in the prose (section C); `revision/` and this
  file in the layout; a table of the licenses of all third-party components, with the revisions of WavLM-large and
  pyannote; a License section that names the non-commercial and copyleft components; what can be checked without the
  data, and which scripts have the `--smoke` option; a section on the analyses added in the review (`revision/`), with
  the items of the revised manuscript that they and our records produce; in the table of manuscript items, the
  numbering of the revised manuscript (Tables 6 and 7 swapped), a list of the names that the revised manuscript
  replaced, the source of the column "SA − A-7" of Supplementary Table S4 (#17) and the input of Figure 6
  (`map/observed.json`); in the notes, the earlier measurement of `old_vs_new` and the evidence letters of R5; and
  smaller corrections of the layout, the environment and the processing times.
- `pairs/README.md`: a note at the top pointing here; "manuscript features" in place of "pre-specified features" in
  the title and the release note; the License section points to the repository's MIT License (#14).
- `pipeline/vendor/pyfeat_mt/LICENSES/`: the notice files that py-feat's `LICENSE` refers to (four, and a fifth that
  they refer to), copied unchanged from the same py-feat 2.1.5 wheel as the code (`dist-info/licenses/LICENSES/`);
  `pipeline/vendor/README.md` says so.
- `pipeline/extract_visual_detail.py:206`: the comment on the `GaT` class now says that the class is under CC BY-NC 4.0,
  not MIT. Only this comment changed; the line count is the same. Version 1's file had SHA-256
  21efcda168755d3a7e5e9d798fb608dc5934c9b61369cb1681edd681f885ffd6.
- `figures/make_fig_activities_print.py`, `figures/make_fig_feature_modalities.py` and `figures/make_fig_broadset_map.py`:
  the texts drawn in the figures follow the revised manuscript (the headings and texts of panel C of Figure 3 and
  Supplementary Figures S1 and S2, including the definitions of a bid and of the silent fraction; two Japanese labels of
  Figures 2 and 6), and the Japanese text of panel C is no longer broken inside a number. `make_fig_broadset_map.py`
  reads the entries of Figure 6 at full precision from `analysis/map/observed.json`: rounding the three-decimal values
  of `cells.tsv` again had put 8 of the 88 entries 0.01 off. `git diff b682743` shows the changed lines; data, layout
  and drawing are unchanged.
- `figures/make_figures_results_v2.py`: the labels of the head turn in Figures 4 and 5 ("after a bid", "z, against
  reference windows") and two Japanese labels of Figures 4 and 5 follow the revised manuscript. `git diff b682743` shows the changed lines.
- `revision/` (new): the scripts of the analyses added in the first review round, adapted to `$ADOS_ROOT`.
- `CORRECTIONS.md` (this file).

No other file of version 1 changed.
