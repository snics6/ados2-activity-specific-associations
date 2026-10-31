"""LaTeX tables of the sensitivity and robustness analyses (PLAN_v2 section 13.9) from work/gen3_v1/robustness/,
work/gen3_v1/map_identity/ and work/gen3_v1/map/ (2026-10-26).

Writes into gen3/frontiers/paper/latex/v2/tables/:
  tab_sensitivity.tex      main text: the five pairs, the specificity statistic and the map within the ASD-spectrum
                           children and against the RRB score, beside the full-sample values
  tab_s_within_asd.tex     Supplementary Table S18: the within-ASD analysis in detail (per activity)
  tab_s_power.tex          Supplementary Table S19: power of the permutation tests under a shift model
  tab_s_rrb.tex            Supplementary Table S20: the RRB score as the discriminant target, per pair and per activity
  tab_s_map_checks.tex     Supplementary Table S21: the map against the five pairs under the same cross-validation,
                           the halves of the activities, non-negative activity weights, and the activity-identity test H4
Run: gen3/venv/bin/python gen3/frontiers/paper/latex/v2/make_tables_robustness_v2.py
"""

from __future__ import annotations

import json
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))   # release layout: paths come from pipeline/gen3_paths.py
from gen3_paths import ANALYSIS_DIR, FEATURE_SET_JSON, TABLES_OUT, VALIDATION_TRANSCRIPTS_DIR  # noqa: E402

WORK = ANALYSIS_DIR                          # was gen3/frontiers/work/gen3_v1
OUT = TABLES_OUT                             # $ADOS_ROOT/paper/tables
TASK_EN = {"task01": "Construction", "task02": "Make-believe play", "task03": "Joint attention", "task04": "Demonstration",
           "task05": "Picture description", "task06": "Book story", "task07": "Free play", "task08": "Birthday party",
           "task09": "Snack", "task10": "Routine"}
PAIR_EN = {"txt_attention_bid_per_min@共同注意": ("Attention-bid rate", "Joint attention"),
           "ges_child_head_turn_z@共同注意": ("Head turn after the first bid", "Joint attention"),
           "dyad_silence_frac_all@本": ("Silent fraction", "Book story"),
           "dyad_silence_frac_all@自由遊び": ("Silent fraction", "Free play"),
           "ges_child_leaning_away_per_min@実演": ("Large trunk tilt rate", "Demonstration")}
TEST_EN = {"h1": "H1 activity-wise $\\rho_{cv}$", "h2": "H2 gain from the examiner's and the pair's blocks",
           "h3": "H3 SD of $\\rho_{cv}$ across activities", "h4a": "H4 activity identity (a)", "h4b": "H4 activity identity (b)",
           "rq3": "Specificity $\\bar\\Delta$"}


def r(d: dict) -> str:
    return f"${d['rho']:+.2f}$ [${d['ci'][0]:+.2f}$, ${d['ci'][1]:+.2f}$]"


def dd(d: dict) -> str:
    return f"${d['value']:+.2f}$ [${d['ci'][0]:+.2f}$, ${d['ci'][1]:+.2f}$]"


def main() -> None:
    R = json.loads((WORK / "robustness" / "robustness.json").read_text(encoding="utf-8"))
    ident = json.loads((WORK / "map_identity" / "identity.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    w, rrb, mv, hv, nn, pw = R["within_asd"], R["rrb"], R["map_vs_pairs"], R["halves"], R["nonneg"], R["power"]
    d4 = w["rq3"]["4_activities__signed"]

    # ---- main text: sensitivity
    rows = []
    for k, (name, act) in PAIR_EN.items():
        rows.append(f"{name}, {act.lower()} & {r(w['pairs_full_sample'][k])} & {r(w['pairs'][k])} ({w['pairs'][k]['n']}) & {r(rrb['pairs'][k]['rrb'])} \\\\")
    rows.append("\\midrule")
    rows.append(f"Specificity $\\bar\\Delta$ (one-sided $p$) & $0.235$ ($0.0002$) & ${d4['delta_bar']:.3f}$ (${d4['p_one_sided']:.2f}$) & -- \\\\")
    rows.append(f"Broad set, activity-wise $\\rho_{{cv}}$ (permutation $p$) & {r(mv['map_activity_wise'])} ($0.0008$) & "
                f"{r(w['h1']['activity_wise'])} (${w['h1']['permutation']['p_one_sided']:.2f}$) & {r(rrb['map']['activity_wise_rrb'])} \\\\")
    rows.append(f"Broad set, union of the activities & $+0.26$ [$+0.04$, $+0.47$] & {r(w['h1']['union'])} & {r(rrb['map']['union_rrb'])} \\\\")
    rows.append(f"Broad set, covariates only & $+0.18$ [$-0.07$, $+0.41$] & {r(w['h1']['covariates_only'])} & {r(rrb['map']['covariates_only_rrb'])} \\\\")
    tex = r"""\begin{table}[tbp]
\caption{Sensitivity analyses: the five designated pairs, the specificity statistic and the broad set of 55 features
recomputed within the 41 children classified by the ADOS-2 algorithm as autism or autism spectrum (columns ``within
ASD''), and correlated with the Restricted and Repetitive Behaviour (RRB) score instead of the SA score (column
``RRB''), beside the full-sample values. Spearman $\rho$ with 95\% bootstrap intervals over children; $n$ in
parentheses where it differs from 41. Within the ASD-spectrum children the SA score has a standard deviation of
2.3 (range 4 to 15) against 3.7 in the full sample (0 to 15), so a correlation of 0.45 in the full sample is expected
to fall to about 0.30 under the same relation (restriction of range), and 41 children detect $|\rho| \ge 0.38$ with
power 0.8 (one-sided 5\%). The RRB score ranges from 0 to 6 (mean 1.3) and correlates with the SA score at 0.28.
The specificity statistic and the broad set's activity-wise model use the permutation tests of the main analysis
(10{,}000 and 1{,}000 permutations); the RRB column of the broad set is the same nested cross-validation with the RRB
score as the target. Details in Supplementary Tables S18--S20.}
\label{tab:sensitivity}
\centering
\small
\begin{tabular}{lccc}
\toprule
 & Full sample ($n = 59$), SA & Within ASD ($n = 41$), SA & Full sample, RRB \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (OUT / "tab_sensitivity.tex").write_text(tex, encoding="utf-8")

    # ---- S18 within ASD per activity
    rows = [f"{TASK_EN[a]} & ${w['h1']['per_activity'].get(a, float('nan')):+.2f}$ \\\\" for a in TASK_EN]
    tex = r"""\begin{table}[p]
\caption{The broad set within the 41 ASD-spectrum children: out-of-sample Spearman correlation $\rho_{cv}$ of each
activity's ridge model (55 features and the eight covariates; child-level nested cross-validation, 10 folds, 20
repeats) with the SA score. The activity-wise mean of these models reached """ + r(w["h1"]["activity_wise"]) + r""" (label
permutation $p = """ + f"{w['h1']['permutation']['p_one_sided']:.3f}" + r"""$, null 95th percentile """ + f"{w['h1']['permutation']['null_q95']:.2f}" + r"""), the union of the activities """ + r(w["h1"]["union"]) + r""", the covariates alone """ + r(w["h1"]["covariates_only"]) + r"""; the
specificity statistic $\bar\Delta$ was """ + f"{d4['delta_bar']:.3f}" + r""" ($p = """ + f"{d4['p_one_sided']:.3f}" + r"""$; null mean """ + f"{d4['null_mean']:.3f}" + r""", 95th percentile """ + f"{d4['null_q95']:.3f}" + r""").
Intervals are wide at this sample size and the SA range is restricted (Table~\ref{tab:sensitivity}).}
\label{tab:s_within_asd}
\centering
\small
\begin{tabular}{lc}
\toprule
Activity & $\rho_{cv}$ within ASD \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (OUT / "tab_s_within_asd.tex").write_text(tex, encoding="utf-8")

    # ---- S19 power
    rows = []
    for t in ("h1", "h2", "h3", "h4a", "h4b", "rq3"):
        p = pw[t]
        rows.append(f"{TEST_EN[t]} & {p['alpha']:.4f} & ${p['observed']:.3f}$ & ${p['p']:.4f}$ & ${p['null_mean']:.3f}$ & ${p['null_sd']:.3f}$ & "
                    f"${p['critical_value']:.3f}$ & ${p['observed_shift']:.3f}$ & {p['power_at_observed_shift']:.2f} & ${p['mde_80pct_shift']:.3f}$ \\\\")
    tex = r"""\begin{table}[p]
\caption{Power of the permutation tests under a shift model, computed from the saved permutation null distributions
(no new data). For each test the critical value is the quantile of the null at the test's one-sided level; the
observed shift is the observed statistic minus the null mean; the power at the observed shift is the proportion of
the null that would exceed the critical value if the whole null were shifted by that amount; and the smallest shift
detectable with power 0.8 is the critical value minus the 20th percentile of the null. H4 (a) uses the table as in
H3; H4 (b) standardises every feature within activity before the shuffle (Supplementary Note 3). The three secondary
tests of the broad set (H2, H3, H4) had power 0.27 to 0.53 for the effects observed; the sample was sized for the five
designated correlations and for the specificity test (power 0.97 at its observed shift), not for differences between
activities or persons.}
\label{tab:s_power}
\centering
\small
\begin{tabular}{lccccccccc}
\toprule
Test & Level & Observed & $p$ & Null mean & Null SD & Critical & Shift & Power & Detectable shift \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (OUT / "tab_s_power.tex").write_text(tex, encoding="utf-8")

    # ---- S20 RRB
    rows = []
    for k, (name, act) in PAIR_EN.items():
        v = rrb["pairs"][k]
        rows.append(f"{name}, {act.lower()} & {r(v['sa'])} & {r(v['rrb'])} & {dd(v['abs_sa_minus_abs_rrb'])} \\\\")
    rows.append("\\midrule")
    m = rrb["map"]
    rows.append(f"Broad set, activity-wise & {r(m['activity_wise_sa'])} & {r(m['activity_wise_rrb'])} & {dd(m['sa_minus_rrb_paired'])} \\\\")
    rows.append("\\midrule")
    rows.append("\\multicolumn{4}{l}{\\emph{Per activity, RRB as the target ($\\rho_{cv}$)}} \\\\")
    for a in TASK_EN:
        rows.append(f"\\quad {TASK_EN[a]} & -- & ${m['per_activity_rrb'].get(a, float('nan')):+.2f}$ & -- \\\\")
    tex = r"""\begin{table}[p]
\caption{The RRB score as the discriminant target. For each designated pair, Spearman $\rho$ with the SA score and
with the RRB score (95\% bootstrap intervals over children), and the difference of their absolute values with a
paired bootstrap interval; for the broad set, the activity-wise $\rho_{cv}$ with each score as the target under the same
nested cross-validation and fold assignments, with the paired difference. The RRB score ranges from 0 to 6 (mean
1.3) in this sample and correlates with the SA score at 0.28, so its ceiling is lower; a feature or model that
relates to the RRB score as strongly as to the SA score reflects the overall severity rather than social affect.}
\label{tab:s_rrb}
\centering
\small
\begin{tabular}{lccc}
\toprule
 & SA & RRB & $|\rho_{\mathrm{SA}}| - |\rho_{\mathrm{RRB}}|$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (OUT / "tab_s_rrb.tex").write_text(tex, encoding="utf-8")

    # ---- S21 map checks
    a, b = ident["a"], ident["b"]
    rows = [
        "\\multicolumn{2}{l}{\\emph{The broad set against the five pairs, same cross-validation (excess predictions, 7 child covariates)}} \\\\",
        f"\\quad Five pairs + covariates & {r(mv['five_pairs_plus_covariates'])} \\\\",
        f"\\quad Five pairs only & {r(mv['five_pairs_only'])} \\\\",
        f"\\quad Child covariates only & {r(mv['child_covariates_only'])} \\\\",
        f"\\quad Broad set, activity-wise (55 features) & {r(mv['map_activity_wise'])} \\\\",
        f"\\quad Broad set minus (five pairs + covariates), paired & {dd(mv['map_minus_five_pairs_plus_covariates'])} \\\\",
        f"\\quad (Five pairs + covariates) minus covariates, paired & {dd(mv['five_pairs_plus_covariates_minus_covariates'])} \\\\",
        f"\\quad Five pairs, leave-one-out as in Table~\\ref{{tab:predict}}, penalty by inner 5-fold & {r(mv['five_pairs_v1_raw_loo'])} \\\\",
        "\\midrule",
        "\\multicolumn{2}{l}{\\emph{Halves of the activities (the 51 features other than the four pre-specified ones)}} \\\\",
        f"\\quad First half, activity-wise & {r(hv['half1']['activity_wise'])} \\\\",
        f"\\quad Second half, activity-wise & {r(hv['half2']['activity_wise'])} \\\\",
        f"\\quad First minus second, paired & {dd(hv['half1_minus_half2'])} \\\\",
        f"\\quad Spearman between the two predictions & ${hv['spearman_between_half_predictions']:.2f}$ \\\\",
        "\\midrule",
        "\\multicolumn{2}{l}{\\emph{Non-negative activity weights (nested stacking) instead of the plain mean}} \\\\",
        f"\\quad Non-negative weights & {r(nn['nonneg_weights'])} \\\\",
        f"\\quad Plain mean & {r(nn['plain_mean'])} \\\\",
        f"\\quad Difference, paired & {dd(nn['nonneg_minus_plain'])} \\\\",
        "\\quad Mean weights & " + ", ".join(f"{TASK_EN[k].lower()} {v:.2f}" for k, v in sorted(nn["mean_weights"].items(), key=lambda kv: -kv[1])[:4]) + " \\\\",
        "\\midrule",
        "\\multicolumn{2}{l}{\\emph{H4: activity identity (activity-wise $\\rho_{cv}$ against the within-child activity-label shuffle of H3)}} \\\\",
        f"\\quad Observed & ${ident['observed']['a']['S4']:.3f}$ \\\\",
        f"\\quad (a) Raw table: null mean, 95th percentile, $p$ & ${a['null_mean']:.3f}$, ${a['null_q95']:.3f}$, $p = {a['p_one_sided']:.3f}$ \\\\",
        f"\\quad (b) Standardised within activity: null mean, 95th, $p$ & ${b['null_mean']:.3f}$, ${b['null_q95']:.3f}$, $p = {b['p_one_sided']:.3f}$ \\\\",
        f"\\quad Gain attributed to the identity of the activity (a) / (b) & ${ident['decomposition']['a']['identity_effect']:.2f}$ / ${ident['decomposition']['b']['identity_effect']:.2f}$ "
        f"(segmentation ${ident['decomposition']['a']['segmentation_effect']:.2f}$ / ${ident['decomposition']['b']['segmentation_effect']:.2f}$) \\\\",
    ]
    tex = r"""\begin{table}[p]
\caption{Checks on the broad set. Top: the five designated pairs evaluated by the broad set's own nested cross-validation (child-level
10-fold, 20 repeats, prediction minus the training fold's mean), with the seven child covariates (age, sex, examiner,
noise level and the two shoulder widths), beside the activity-wise model of the broad set; paired differences are bootstrap intervals
over children with both predictions fixed. Middle: the activity-wise model recomputed on the first and the second
half of every activity's spans, and with non-negative least-squares weights over the activities fitted inside each
outer training fold on inner out-of-fold predictions. Bottom: the activity-identity test H4, the activity-wise
$\rho_{cv}$ against the 1{,}000 within-child shuffles of the activity labels used for H3 (the same seeds, so that H3's
null is reproduced), once with the table as it is and once with every feature standardised within activity before
the shuffle; the level is $0.05/4$ with H1--H3 (Supplementary Note 3). Under the shuffle the model falls on average
to $0.29$, close to the value of the pooled model (the union of the activities, $0.26$), so the gain of measuring per
activity is attributed in point estimate to which activity a record comes from rather than to the division into ten
records, but the primary version (a) did not reach its level ($p = """ + f"{a['p_one_sided']:.3f}" + r"""$ against $0.0125$;
version (b), $p = """ + f"{b['p_one_sided']:.3f}" + r"""$, did), so under the rule fixed in advance the identity of the
activity is not shown for the broad set (Supplementary Note 3).}
\label{tab:s_map_checks}
\centering
\small
\begin{tabular}{lc}
\toprule
 & $\rho_{cv}$ [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (OUT / "tab_s_map_checks.tex").write_text(tex, encoding="utf-8")
    print("wrote tab_sensitivity, tab_s_within_asd, tab_s_power, tab_s_rrb, tab_s_map_checks")


def tab_error_vs_sa() -> None:
    # 20 children with hand transcripts since 2026-10-30 (error_vs_sa_20.json); the 12-child result is kept in the caption
    E = json.loads((WORK / "robustness" / "error_vs_sa_20.json").read_text(encoding="utf-8"))
    E12 = json.loads((WORK / "robustness" / "error_vs_sa.json").read_text(encoding="utf-8"))["metrics"]["bids_ratio_vs_sa"]
    m = E["metrics"]
    names = [("silence_diff_vs_sa", "Silent fraction: automatic minus hand transcript, mean over the child's activities"),
             ("silence_absdiff_vs_sa", "Silent fraction: absolute difference, mean over activities"),
             ("bids_ratio_vs_sa", "Attention bids: detected count / hand-counted count"),
             ("tilt_disagreement_vs_sa", "Trunk tilt flag: share of rated frames on which machine and rater disagree"),
             ("tilt_kappa_vs_sa", "Trunk tilt flag: per-child $\\kappa$ (children with both classes only)")]
    rows = [f"{lab} & {m[k]['n']} & ${m[k]['rho']:+.2f}$ [${m[k]['ci'][0]:+.2f}$, ${m[k]['ci'][1]:+.2f}$] & {'tracks the score' if m[k]['reading'].startswith('the error') else 'no relation detected'} \\\\"
            for k, lab in names]
    tex = r"""\begin{table}[p]
\caption{Is the measurement error related to the SA score? Per child, an error measure of the automatic measurement
against human judgement was correlated (Spearman, 95\% bootstrap interval over children) with the SA score: the silent
fraction and the bids on the 20 children with hand transcripts (SA scores 0 to 13), the trunk tilt flag on the 53
children with rated frames. The reading rule was fixed before the computation: $|\rho| \ge 0.4$ with an interval
excluding zero is read as error that tracks the score. No measure tracked the score at these sample sizes. On the
first 12 transcribed children (SA scores 6 to 13), the ratio of detected to hand-counted bids had risen with the
score (@@E12@@).}
\label{tab:s_error_vs_sa}
\centering
\small
\begin{tabular}{lccc}
\toprule
Error measure & $n$ & $\rho$ with SA [95\% CI] & Reading \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    tex = tex.replace("@@E12@@", f"$\\rho = {E12['rho']:+.2f}$, ${E12['ci'][0]:+.2f}$ to ${E12['ci'][1]:+.2f}$")
    (OUT / "tab_s_error_vs_sa.tex").write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    main()
    tab_error_vs_sa()
