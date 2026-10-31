"""LaTeX tables of the feature level of the map (PLAN_v2 section 5.1) from work/gen3_v1/map_features/ (2026-10-25).

Writes into gen3/frontiers/paper/latex/v2/tables/:
  tab_features.tex              main text: the named features with their checks
  tab_s_features_stability.tex  supplement: selection probabilities of every feature with pi >= 0.5 in some activity
  tab_s_features_ablation.tex   supplement: activity-wise rho_cv without each block / person and with each person alone
  tab_s_features_sparse.tex     supplement: sparse model vs ridge, per activity
  tab_s_features_first60.tex    supplement: ridge on the first 60 s of each activity
Run: gen3/venv/bin/python gen3/frontiers/paper/latex/v2/make_tables_features_v2.py [--src map_features_smoke]
"""

from __future__ import annotations

import argparse
import csv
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
           "task09": "Snack", "task10": "Routine", "tasks_union": "Union of activities", "activity_wise": "Activity-wise mean"}
BLOCK_EN = {"child_M": "child M", "child_F": "child F", "child_V": "child V", "examiner_M": "exam.\\ M", "examiner_F": "exam.\\ F",
            "examiner_V": "exam.\\ V", "I": "pair I"}
BASE_EN = {
    "upper_speed_med": "upper-body speed, median", "upper_speed_p90": "upper-body speed, 90th pct.",
    "wrist_speed_med": "wrist speed, median", "wrist_speed_p90": "wrist speed, 90th pct.",
    "wrist_osc_p90": "wrist oscillation 2--6 Hz, 90th pct.", "trunk_tilt_med": "trunk tilt, median",
    "face_visible_frac": "face visible, fraction", "smile_med": "smile, median", "smile_frac": "smiling, fraction",
    "au_variability": "AU variability", "valence_med": "valence, median", "arousal_med": "arousal, median",
    "head_yaw_speed_med": "head yaw speed, median", "look_partner_frac": "looks at the partner, fraction",
    "talk_frac": "time speaking, fraction", "utt_per_min": "utterances per minute", "utt_len_med": "utterance length, median",
    "f0_med_st": "pitch, median", "f0_range_st": "pitch range", "loud_diff_db": "loudness relative to the examiner",
    "loud_sd_ratio": "loudness variability ratio", "laugh_mean": "laughter, mean probability",
}
I_EN = {
    "I_child_reply_dP": "child replies after examiner's speech ($\\Delta P$)",
    "I_examiner_reply_dP": "examiner replies after child's speech ($\\Delta P$)",
    "I_child_reply_gap_med": "child's reply gap, median",
    "I_child_look_after_examiner_speech_dP": "child looks after examiner's speech ($\\Delta P$)",
    "I_examiner_look_after_child_speech_dP": "examiner looks after child's speech ($\\Delta P$)",
    "I_child_smile_after_examiner_smile_dP": "child smiles after examiner's smile ($\\Delta P$)",
    "I_examiner_smile_after_child_smile_dP": "examiner smiles after child's smile ($\\Delta P$)",
    "I_motion_sync_excess": "movement synchrony in excess of chance",
    "I_mutual_gaze_excess": "mutual gaze in excess of chance",
    "I_distance_med": "interpersonal distance, median",
    "dyad_silence_frac_all": "silent fraction",
    "txt_attention_bid_per_min": "attention-bid rate",
    "ges_child_head_turn_z": "head turn after a bid ($z$)",
    "ges_child_leaning_away_per_min": "large trunk tilt rate",
}
TIER = [("a:", "a"), ("b:", "b"), ("c:", "c")]


def feature_en(name: str) -> str:
    if name in I_EN:
        who = {"dyad_silence_frac_all": "Pair", "txt_attention_bid_per_min": "Examiner", "ges_child_head_turn_z": "Child",
               "ges_child_leaning_away_per_min": "Child"}.get(name, "Pair")
        return f"{who}: {I_EN[name]}"
    for who in ("child", "examiner"):
        if name.startswith(who + "_"):
            base = name[len(who) + 3:]
            return f"{who.capitalize()}: {BASE_EN.get(base, base.replace('_', ' '))}"
    return name.replace("_", " ")


def tiers(text: str) -> str:
    return "".join(t for key, t in TIER if key in text) or "--"


def f(x, nd=2, sign=True):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "--"
    if v != v:
        return "--"
    return f"${v:+.{nd}f}$" if sign else f"{v:.{nd}f}"


def ci(lo, hi):
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return "--"
    if lo != lo:
        return "--"
    return f"${lo:+.2f}$ to ${hi:+.2f}$"


def parse_ci(s: str):
    s = s.strip("[]")
    a, b = s.split(",")
    return float(a), float(b)


def read_tsv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def tab_features(src: Path) -> str:
    rows = read_tsv(src / "named_features.tsv")
    summ = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    line = summ["line_550"]
    body = []
    for r in rows:
        exs = [r.get(f"without_{e}_raw", "nan") for e in ("E1", "E2", "E3")]
        exs = [float(x) for x in exs if x not in ("nan", "", None)]
        ex_txt = f"${min(exs):+.2f}$ to ${max(exs):+.2f}$" if exs else "--"
        flags = []
        if r.get("activities_stable") not in ("", None) and int(float(r["activities_stable"])) >= 2 and r.get("same_sign_across_activities") == "True":
            flags.append("G")
        if r.get("activity_specific") == "True":
            flags.append("S")
        if r.get("icc_halves") not in ("nan", "", None) and float(r["icc_halves"]) < 0.5:
            flags.append("u")
        if r.get("sign_stable_without_any_examiner") == "False":
            flags.append("e")
        if r.get("specific_to_SA") == "False":
            flags.append("r")
        body.append(" & ".join([
            TASK_EN.get(r["span"], r["span"]), feature_en(r["feature"]), BLOCK_EN.get(r["block"], r["block"]), r["n"],
            f"{f(r['rho_partial'])} ({ci(r['ci_lo'], r['ci_hi'])})", f(r["p_fwer_550"], 3, False) if r["span"] != "tasks_union" else "--",
            f(r["pi"], 2, False), f(r["icc_halves"], 2, False), ex_txt, f(r["rho_partial_RRB"]), tiers(r.get("validation", "")),
            ",".join(flags) or "--"]) + " \\\\")
    return r"""\begin{table}[h!]
\centering
\caption{Named features of the map: features that lie above the family-wise line (the 95th percentile, """ + f"{line:.2f}" + r""", of the
largest $|\rho|$ over the 550 cells under 10{,}000 permutations of the SA score) or that are stable in stability
selection ($\pi \ge 0.75$; Supplementary Note 2). $\rho$ is the rank partial correlation with the SA score
controlling the eight covariates, with its 95\% bootstrap interval over children; $p_{\mathrm{FW}}$ is the
family-wise $p$ over the 550 combinations; $\pi$ is the selection probability; ICC is the agreement of the feature between
the first and the second half of the activity (ICC(A,1) over children); ``without examiner'' is the range of the raw
Spearman correlation with each examiner's children removed; $\rho_{\mathrm{RRB}}$ is the same partial correlation
with the RRB score; evidence lists the kinds of validation available for the measurement (a, published accuracy; b,
second estimator; c, human agreement; Table~\ref{tab:validity}). Flags: G, stable with the same sign in two or more
activities (activity-general); S, stable in one activity and $|\rho| < 0.2$ elsewhere (activity-specific); u,
between-half ICC below 0.5 (unstable within the activity); e, sign changes without one examiner; r, $|\rho|$ with
the RRB score at least that with the SA score.}
\label{tab:features}
\tiny
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcrlrrrlrcc}
\toprule
Activity & Feature & Block & $n$ & $\rho$ (95\% CI) & $p_{\mathrm{FW}}$ & $\pi$ & ICC & Without examiner & $\rho_{\mathrm{RRB}}$ & Evidence & Flags \\
\midrule
""" + "\n".join(body) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
"""


def tab_whose(src: Path) -> str:
    """Main text: whose behaviour carries the information (person-level ablation), activity-wise and per activity."""
    rows = read_tsv(src / "ablation.tsv")
    by = {(r["span"], r["model"]): r for r in rows}
    spans = ["activity_wise", *[s for s in TASK_EN if s.startswith("task") and s != "tasks_union"]]
    models = [("all", "All blocks (child, examiner, pair)"), ("child_only", "Child's blocks only"), ("examiner_only", "Examiner's blocks only"),
              ("I_only", "Pair's block only"), ("without_child", "Without the child's blocks"), ("without_examiner", "Without the examiner's blocks"),
              ("without_I", "Without the pair's block"), ("covariates_only", "Covariates only")]
    body = []
    for m, lab in models:
        r0 = by[("activity_wise", m)]
        lo, hi = parse_ci(r0["ci"])
        dlo, dhi = parse_ci(r0["drop_ci"])
        cells = [f"{f(r0['rho_cv'])} ({ci(lo, hi)})", "--" if m == "all" else f"{f(r0['drop_from_all'])} ({ci(dlo, dhi)})"]
        for s in spans[1:]:
            r = by.get((s, m))
            cells.append("--" if r is None else f(r["rho_cv"]))
        body.append(lab + " & " + " & ".join(cells) + " \\\\")
    return r"""\begin{table}[h!]
\centering
\caption{Whose behaviour carries the information: out-of-sample $\rho_{cv}$ of the nested-cross-validated ridge
with the blocks of one member of the dyad alone or removed, for the activity-wise mean (with its 95\% bootstrap
interval and the drop from the full model with a paired bootstrap interval over children) and per activity. Every
model includes the eight covariates. Removing the pair's block, a single block, lowered the activity-wise $\rho_{cv}$
by 0.07; removing any one of the child's or the examiner's three blocks (movement, face, voice) changed it by at most 0.04
(Supplementary Table S15).}
\label{tab:whose}
\tiny
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lll""" + "r" * (len(spans) - 1) + r"""}
\toprule
Model & Activity-wise $\rho_{cv}$ (95\% CI) & Drop from full (95\% CI) & """ + " & ".join(TASK_EN[s].split()[0] for s in spans[1:]) + r""" \\
\midrule
""" + "\n".join(body) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
"""


def tab_s_top(src: Path) -> str:
    """Supplement: the strongest cells with the post-hoc checks (posthoc_top.tsv), labelled post hoc."""
    p = src / "posthoc_top.tsv"
    if not p.exists():
        return "% posthoc_top.tsv not found\n"
    rows = read_tsv(p)
    body = []
    for r in rows:
        exs = [float(r[f"without_{e}_raw"]) for e in ("E1", "E2", "E3") if r.get(f"without_{e}_raw", "nan") != "nan"]
        wis = [r.get(f"within_{e}_raw", "nan") for e in ("E1", "E2", "E3")]
        body.append(" & ".join([
            TASK_EN.get(r["span"], r["span"]), feature_en(r["feature"]), r["n"], f"{f(r['rho_partial'])} ({ci(r['ci_lo'], r['ci_hi'])})",
            f(r["p_fwer_550"], 2, False), f(r["pi"], 2, False), f(r["icc_halves"], 2, False),
            f"{f(r['rho_half1'])} / {f(r['rho_half2'])}", f"${min(exs):+.2f}$ to ${max(exs):+.2f}$" if exs else "--",
            " / ".join(f(w) for w in wis), f(r["rho_partial_RRB"]), tiers(r.get("validation", ""))]) + " \\\\")
    return r"""\begin{table}[p]
\caption{Post hoc and descriptive: the ten combinations with the largest $|\rho|$ in the feature level of the broad set, none of
which reached the family-wise line or the stability threshold, with the checks that the pre-specified rules reserve
for named features (Supplementary Note 2) applied to them after the fact. $\rho$ is the rank partial correlation
with the SA score controlling the eight covariates (95\% bootstrap interval over children); $p_{\mathrm{FW}}$ the
family-wise $p$ over the 550 combinations; $\pi$ the selection probability; ICC the agreement of the feature between the
first and second half of the activity; halves, the partial correlation in each half; ``without examiner'' the range
of the raw Spearman correlation with each examiner's children removed; ``within'' the raw correlation within each
examiner's children (E1, E2, E3: 28, 21 and 10 children, unstable); $\rho_{\mathrm{RRB}}$ the partial correlation
with the RRB score; evidence as in Table~\ref{tab:validity}. These are hypotheses for an independent sample, not
findings of this one.}
\label{tab:s_features_top}
\tiny
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llrlrrrllllc}
\hline
Activity & Feature & $n$ & $\rho$ (95\% CI) & $p_{\mathrm{FW}}$ & $\pi$ & ICC & Halves & Without examiner & Within E1 / E2 / E3 & $\rho_{\mathrm{RRB}}$ & Evidence \\
\hline
""" + "\n".join(body) + "\n" + r"""\hline
\end{tabular}
\end{table}
"""


def tab_s_stability(src: Path) -> str:
    rows = read_tsv(src / "stability.tsv")
    summ = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    spans = [s for s in TASK_EN if s not in ("activity_wise",) and any(r["span"] == s for r in rows)]
    feats = sorted({r["feature"] for r in rows if float(r["pi"]) >= 0.5}, key=feature_en)
    pi = {(r["span"], r["feature"]): float(r["pi"]) for r in rows}
    head = " & ".join(TASK_EN[s].split()[0] for s in spans)
    body = []
    for ft in feats:
        cells = []
        for s in spans:
            v = pi.get((s, ft))
            cells.append("--" if v is None else (f"\\textbf{{{v:.2f}}}" if v >= 0.75 else f"{v:.2f}"))
        body.append(feature_en(ft) + " & " + " & ".join(cells) + " \\\\")
    nulls = " & ".join(f"{summ['stability_per_span'][s]['null_max_pi_q95']:.2f}" for s in spans)
    return r"""\begin{table}[p]
\caption{Stability selection: the selection probability $\pi$ of every feature that reached $\pi \ge 0.5$ in at
least one span (100 half-samples per span, lasso path, at most $q = 5$ features; bold, $\pi \ge 0.75$, the stability
threshold). The last row gives, per span, the 95th percentile of the largest $\pi$ over all features under 500
permutations of the SA score.}
\label{tab:s_features_stability}
\tiny
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l""" + "r" * len(spans) + r"""}
\hline
Feature & """ + head + r""" \\
\hline
""" + "\n".join(body) + "\n" + r"""\hline
Null 95th percentile of $\max_j \pi_j$ & """ + nulls + r""" \\
\hline
\end{tabular}
\end{table}
"""


def tab_s_ablation(src: Path) -> str:
    rows = read_tsv(src / "ablation.tsv")
    order = ["all", "child_only", "examiner_only", "I_only", "without_child", "without_examiner", "without_I", "covariates_only",
             "without_child_M", "without_child_F", "without_child_V", "without_examiner_M", "without_examiner_F", "without_examiner_V"]
    label = {"all": "All seven blocks", "child_only": "Child's blocks only", "examiner_only": "Examiner's blocks only", "I_only": "Pair's block only",
             "without_child": "Without the child's blocks", "without_examiner": "Without the examiner's blocks", "without_I": "Without the pair's block",
             "covariates_only": "Covariates only"}
    spans = ["activity_wise", *[s for s in TASK_EN if s.startswith("task") and s != "tasks_union"]]
    by = {(r["span"], r["model"]): r for r in rows}
    body = []
    for m in order:
        cells = []
        for s in spans:
            r = by.get((s, m))
            cells.append("--" if r is None else f(r["rho_cv"]))
        body.append((label.get(m) or ("Without " + BLOCK_EN.get(m[len("without_"):], m))) + " & " + " & ".join(cells) + " \\\\")
    aw = [by[("activity_wise", m)] for m in order if ("activity_wise", m) in by]
    drops = "; ".join(f"{(label.get(r['model']) or r['model'])}: {f(r['drop_from_all'])} ({ci(*parse_ci(r['drop_ci']))})" for r in aw if r["model"] != "all")
    return r"""\begin{table}[p]
\caption{Ablation of the broad set: out-of-sample $\rho_{cv}$ of the nested-cross-validated ridge with blocks of features
removed or taken alone, per activity and for the activity-wise mean. Drops of the activity-wise model from the full
model, with paired bootstrap intervals over children: """ + drops + r""".}
\label{tab:s_features_ablation}
\tiny
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l""" + "r" * len(spans) + r"""}
\hline
Model & Mean & """ + " & ".join(TASK_EN[s].split()[0] for s in spans[1:]) + r""" \\
\hline
""" + "\n".join(body) + "\n" + r"""\hline
\end{tabular}
\end{table}
"""


def tab_s_sparse(src: Path) -> str:
    rows = read_tsv(src / "sparse_cv.tsv")
    summ = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    body = []
    for r in rows:
        lo, hi = parse_ci(r["ci"])
        dlo, dhi = parse_ci(r["diff_ci"])
        body.append(" & ".join([TASK_EN.get(r["span"], r["span"]), r["model"].replace("_", " "), f"{f(r['rho_cv'])} ({ci(lo, hi)})",
                                (f"{float(r['median_nnz']):g}" if r.get("median_nnz") else "--"), f"{f(r['diff_from_ridge'])} ({ci(dlo, dhi)})"]) + " \\\\")
    nl = summ["sparse"]["null_lasso_cv"]
    return r"""\begin{table}[p]
\caption{Sparse models against the ridge: least squares on the covariates followed by a lasso on the residualised
features (``lasso cv'', penalty by inner cross-validation; ``lasso max5'', at most five features), evaluated by the
nested cross-validation of the broad set. The difference from the ridge on the same folds has a paired bootstrap interval
over children. Reference for the activity-wise lasso-cv model: """ + f"{nl['n']:,}".replace(",", "{,}") + r""" permutations of the SA score gave a
mean $\rho_{cv}$ of $""" + f"{nl['mean']:+.3f}" + r"""$, a 95th percentile of $""" + f"{nl['q95']:.2f}" + r"""$ and one-sided $p = """ + f"{nl['p_one_sided']:.4f}" + r"""$
(not one of the hypotheses H1--H4).}
\label{tab:s_features_sparse}
\tiny
\begin{tabular}{llrrr}
\hline
Span & Model & $\rho_{cv}$ (95\% CI) & Median no.\ of features & Difference from ridge (95\% CI) \\
\hline
""" + "\n".join(body) + "\n" + r"""\hline
\end{tabular}
\end{table}
"""


def tab_s_first60(src: Path) -> str:
    summ = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    r60 = summ["ridge_first60"]
    body = []
    for s, v in r60.items():
        body.append(" & ".join([TASK_EN.get(s, s), str(v["n"]), f"{f(v['rho_cv'])} ({ci(*v['ci'])})"]) + " \\\\")
    return r"""\begin{table}[p]
\caption{The activity-wise ridge on the features of the first 60~s of each activity only (same frozen set, covariates
and folds), as a check of how much of an activity is needed. Activities shorter than 60~s for a child contribute no
row for that child.}
\label{tab:s_features_first60}
\tiny
\begin{tabular}{lrr}
\hline
Span & $n$ & $\rho_{cv}$ (95\% CI) \\
\hline
""" + "\n".join(body) + "\n" + r"""\hline
\end{tabular}
\end{table}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="map_features", help="folder under work/gen3_v1/")
    a = ap.parse_args()
    src = WORK / a.src
    OUT.mkdir(parents=True, exist_ok=True)
    named = read_tsv(src / "named_features.tsv") if (src / "named_features.tsv").read_text(encoding="utf-8").strip() else []
    (OUT / "tab_features.tex").write_text(tab_features(src) if named else "% no named feature in the pre-specified run; Table omitted\n", encoding="utf-8")
    (OUT / "tab_whose.tex").write_text(tab_whose(src), encoding="utf-8")
    (OUT / "tab_s_features_top.tex").write_text(tab_s_top(src), encoding="utf-8")
    (OUT / "tab_s_features_stability.tex").write_text(tab_s_stability(src), encoding="utf-8")
    (OUT / "tab_s_features_ablation.tex").write_text(tab_s_ablation(src), encoding="utf-8")
    (OUT / "tab_s_features_sparse.tex").write_text(tab_s_sparse(src), encoding="utf-8")
    (OUT / "tab_s_features_first60.tex").write_text(tab_s_first60(src), encoding="utf-8")
    print(f"feature tables written from {src}")


if __name__ == "__main__":
    main()
