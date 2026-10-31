"""Generate the LaTeX tables of the v2 manuscript that come from gen3 outputs (2026-10-25).

Writes into gen3/frontiers/paper/latex/v2/tables/:
  tab_validity.tex        main-text Table: the kinds of evidence per feature (Section "Measurement validity")
  tab_featureset.tex      Supplementary Table S3: the frozen feature set (config/feature_set_v2.json)
  tab_activities.tex      Supplementary Table S2: activities, children with a span, feature availability (tables/flow.json)
Numbers come from work/gen3_v1/validation/{speech_20.json (speech_12.json until 2026-10-29), reliability_59.json},
work/validation_transcripts_2026-10-30/headturn_anchor_check.tsv, work/gen3_v1/rating/ (when the
rating exists) and work/gen3_v1/tables/flow.json; a missing input leaves a TODO cell.
Run: gen3/venv/bin/python gen3/frontiers/paper/latex/v2/make_tables_v2.py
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
TASK_EN = {1: "Construction task", 2: "Make-believe play", 3: "Response to joint attention", 4: "Demonstration task",
           5: "Description of a picture", 6: "Telling a story from a book", 7: "Free play", 8: "Birthday party",
           9: "Snack", 10: "Anticipation of a routine with objects"}


def esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f2(x) -> str:
    return "TODO" if x is None else f"{x:.2f}"


def ci(d: dict | None, key: str = "icc", cik: str = "ci95") -> str:
    if not d:
        return "TODO"
    return f"{d[key]:.2f} ({d[cik][0]:.2f}--{d[cik][1]:.2f})"


def tab_validity() -> str:
    spd = load(WORK / "validation" / "speech_20.json") or {}   # 20 children with hand transcripts (2026-10-30)
    sp = spd.get("summary")
    n_sp = len({r["participant_id"] for r in spd.get("rows", [])})
    n_rows = len(spd.get("rows", []))
    fb = sp["first_bid_ja"] if sp else None
    fb_txt = (f"first bid in response to joint attention within 2~s in {int(round(fb['frac_within_2s'] * fb['n_both']))} of "
              f"{fb['n_ja_rows']} sessions (no automatic bid in {len(fb['only_one_source'])})") if fb else "TODO"
    import csv
    import numpy as np
    from scipy.stats import spearmanr
    anc = VALIDATION_TRANSCRIPTS_DIR / "headturn_anchor_check.tsv"
    anc_txt = "TODO"
    if anc.exists():
        A = list(csv.DictReader(open(anc, encoding="utf-8"), delimiter="\t"))
        parts = []
        for task, name in ((3, "joint attention"), (6, "book story")):
            zz = [(float(r["z_auto"]), float(r["z_manual"])) for r in A if int(r["task_id"]) == task
                  and np.isfinite(float(r["z_auto"])) and np.isfinite(float(r["z_manual"]))]
            parts.append(f"{name} $\\rho$ {spearmanr(*zip(*zz)).correlation:.2f} ($n = {len(zz)}$)")
        anc_txt = "with the first bid taken from the hand transcript instead, " + ", ".join(parts)
    rl = load(WORK / "validation" / "reliability_59.json")
    R = {r["metric"]: r for r in (rl or {}).get("rows", [])}
    rt = None
    for p in sorted((WORK / "rating").glob("agreement_*.json")) if (WORK / "rating").exists() else []:
        d = load(p) or {}
        if d.get("raters") and not d.get("smoke"):
            rt = next(iter(d["raters"].values()))          # one rater (A1); the file holds head_turn / trunk_tilt

    def rv(m, with_ci=False):
        r = R.get(m)
        if not r:
            return "TODO"
        return f"{r['value']:.2f} ({r['ci_lo']:.2f}--{r['ci_hi']:.2f})" if with_ci and r.get("ci_lo") == r.get("ci_lo") else f"{r['value']:.2f}"
    rows = [
        ("Silent fraction (V)", f"detector vs hand transcript; {n_sp} sessions, {n_rows} child--activity rows",
         f"ICC(A,1) {ci(sp.get('icc_silence_auto_all') if sp else None)}; 20-ms frames: precision {f2(sp['frames_auto_all']['precision']) if sp else 'TODO'}, recall {f2(sp['frames_auto_all']['recall']) if sp else 'TODO'}, $F_1$ {f2(sp['frames_auto_all']['f1']) if sp else 'TODO'}"),
        ("Attention-bid rate (V)", f"transcript vs hand transcript; {n_sp} sessions",
         f"bids per activity ICC(A,1) {ci(sp.get('icc_bids_count_all') if sp else None)}, per minute {ci(sp.get('icc_bids_per_min_all') if sp else None)}; bids matched within 2~s: precision {f2(sp['events_all']['precision']) if sp else 'TODO'}, recall {f2(sp['events_all']['recall']) if sp else 'TODO'} (response to joint attention {f2(sp['events_ja']['precision']) if sp else 'TODO'}, {f2(sp['events_ja']['recall']) if sp else 'TODO'}); {fb_txt}"),
        ("Head turn after a bid (I)", "InsightFace vs py-feat yaw, 59 children (reliability); one rater, 49 clips (validity)",
         f"frame $r$ {rv('head_yaw_frame_pearson_r')}, ICC(A,1) {rv('head_yaw_frame_icc_a1')}; head-turn $z$ ICC(A,1) {rv('head_turn_z_ja_icc_a1', True)}, $\\rho$ {rv('head_turn_z_ja_spearman')} ($n = 40$); {anc_txt}. Rater: "
         + (f"turned vs none, 40 clips with $z$ (32 vs 8): AUC {f2(rt['head_turn']['z']['auc_turned_vs_none']['auc'])} ($z$), {f2(rt['head_turn']['deg']['auc_turned_vs_none']['auc'])} (degrees); rule $z > 0$ vs rater $\\kappa$ {f2(rt['head_turn']['z']['binary_turned_vs_none']['machine_rule_vs_rater']['kappa'])}" if rt and 'auc_turned_vs_none' in rt['head_turn'].get('z', {}) else "TODO (rating pending)")),
        ("Large trunk tilt rate (M)", "17-point vs 133-point model, 59 children (reliability); one rater, 403 frames (validity)",
         f"frame $r$ {rv('trunk_angle_frame_pearson_r')}, ICC(A,1) {rv('trunk_angle_frame_icc_a1')}; rate per activity ICC(A,1) {rv('leaning_away_per_min_icc_a1[all activities]', True)}, demonstration task {rv('leaning_away_per_min_icc_a1[demonstration]')}; flag $\\kappa$ {rv('trunk_flag_gt20_kappa')}. Rater: "
         + (f"403 frames, 372 judged: $\\kappa$ {f2(rt['trunk_tilt']['machine_vs_rater']['kappa'])}, precision {f2(rt['trunk_tilt']['machine_vs_rater']['precision'])}, recall {f2(rt['trunk_tilt']['machine_vs_rater']['recall'])}, specificity {f2(rt['trunk_tilt']['machine_vs_rater']['specificity'])}" if rt else "TODO (rating pending)")),
        ("Looking at the partner (F, broad set only)", "GaT gaze flag", "not checked by hand (published accuracy only, Supplementary Data Sheet 2 (F2))"),
    ]
    body = "\n".join(f"{esc(a)} & {esc(b)} & {c} \\\\" for a, b, c in rows)
    return (r"""\begin{table}[t]
\caption{Evidence for the automatic measurements. ``Reliability'' is the agreement between two independent estimators of the
same quantity; it can be high even where both fail on the same frames. ``Validity'' is the agreement with human
judgement. ICC(A,1), two-way random-effects, absolute-agreement, single-measure intraclass correlation. Intervals are
95\% bootstrap intervals over children. The published benchmark accuracy of every model is in Supplementary Data
Sheet 2 (F2).}
\label{tab:validity}
\small
\begin{tabular}{p{2.8cm}p{4.0cm}p{8.6cm}}
\hline
Feature (family) & Comparison & Agreement \\
\hline
""" + body + r"""
\hline
\end{tabular}
\end{table}
""")


def tab_featureset() -> str:
    fs = load(FEATURE_SET_JSON)
    rows = [f"{esc(f['name'])} & {f['person']} & {f['family']} & {f['source']} & {esc(f['definition'])} \\\\" for f in fs["features"]]
    return (r"""\begin{table}[p]
\caption{The frozen feature set of the map (55 features; file \texttt{feature\_set\_v2.json}, checked by the analysis
code before it runs). Source ``mm'': the multimodal feature extractor; ``paper'': the four pre-specified features of
Section~\ref{sec:features}. The definitions are those of the frozen file (Japanese); med = median over frames,
p90 = 90th percentile, frac = fraction of frames, dP = probability of a response within the window minus its base rate.}
\label{tab:featureset}
\tiny
\begin{tabular}{p{4.2cm}llp{0.8cm}p{8.5cm}}
\hline
Feature & Person & Family & Source & Definition \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")


def _durations() -> dict:
    """Median (IQR) minutes per activity over the children with a span of at least 20 s, rounded half up (2026-10-29:
    flow.json stores Python's half-to-even rounding, which printed 7.25 as 7.2 against 7.3 in Table 1 of the main text;
    from outputs2/task_durations.csv, the spans summed per child and activity)."""
    import csv, statistics
    from decimal import Decimal, ROUND_HALF_UP
    r1 = lambda x: str(Decimal(repr(round(float(x), 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    with open(WORK / "outputs2" / "labels_min.csv", encoding="utf-8") as fh:
        pids = {r["participant_id"] for r in csv.DictReader(fh)}
    tot = {}
    with open(WORK / "outputs2" / "task_durations.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            pid, t = r["participant_id"].replace("-", "_"), int(r["task_id"])
            if pid in pids:
                tot[(pid, t)] = tot.get((pid, t), 0.0) + float(r["duration_sec"])
    out = {}
    for k in range(1, 11):
        m = sorted(v / 60 for (pid, t), v in tot.items() if t == k and v >= 20.0)
        q1, _, q3 = statistics.quantiles(m, n=4, method="inclusive")
        out[k] = (len(m), f"{r1(statistics.median(m))} ({r1(q1)}--{r1(q3)})")
    return out


def tab_activities() -> str:
    fl = load(WORK / "tables" / "flow.json")
    acts = (fl or {}).get("activities", {})
    dur = _durations()
    rows = []
    for k in range(1, 11):
        a = acts.get(str(k))
        if not a:
            rows.append(f"{k} & {TASK_EN[k]} & TODO & & & & & & \\\\")
            continue
        rows.append(f"{k} & {TASK_EN[k]} & {a['n_span_ge20s']} & {a['n_multi']} & {dur[k][1]} & "
                    f"{a['n_silence']} & {a['n_bids']} & {a['n_head_turn_z']} & {a['n_tilt']} \\\\")
    return (r"""\begin{table}[t]
\caption{The ten activities of Module 2 that were segmented, the number of the 59 children with a hand-marked span of at
least 20~s, the number whose activity was interrupted and resumed, the median (interquartile range) duration in
minutes over the children with such a span (Table~1 of the main text includes every child with the activity
segmented, one more each in response to joint attention, the demonstration task and the picture description), and the
number of children with a value for each pre-specified feature. The head turn is defined only where an
attention bid was detected and at least three reference windows exist.}
\label{tab:activities}
\small
\begin{tabular}{llrrlrrrr}
\hline
No. & Activity & Span & Resumed & Minutes & Silent fraction & Bid rate & Head turn & Trunk tilt \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_validity.tex").write_text(tab_validity(), encoding="utf-8")
    import make_tables_featureset_v2; make_tables_featureset_v2.main()   # English S3 (2026-10-26)
    (OUT / "tab_activities.tex").write_text(tab_activities(), encoding="utf-8")
    print("tables written to", OUT)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- markdown pipe tables -> LaTeX (supplement)
def md_tables(path: Path) -> list[tuple[str, list[str], list[list[str]]]]:
    """All pipe tables of a markdown file: (preceding heading, header cells, rows)."""
    out, heading, block = [], "", []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.startswith("#"):
            heading = line.lstrip("# ").strip()
        if line.startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        if block:
            if len(block) >= 3:
                out.append((heading, block[0], block[2:]))
            block = []
    if len(block) >= 3:
        out.append((heading, block[0], block[2:]))
    return out


def md_to_latex(path: Path, label_prefix: str, caption_prefix: str, skip_headings: tuple[str, ...] = ()) -> str:
    parts = []
    for k, (heading, header, rows) in enumerate(md_tables(path)):
        if any(s in heading for s in skip_headings):
            continue
        ncol = len(header)
        width = f"p{{{max(1.6, 15.5 / ncol):.1f}cm}}"
        body = "\n".join(" & ".join(esc(c.replace("【", "[").replace("】", "]")) for c in r[:ncol]) + r" \\" for r in rows)
        parts.append(r"\begin{table}[p]" + "\n" + rf"\caption{{{caption_prefix}: {esc(heading)}.}}" + "\n"
                     + rf"\label{{{label_prefix}{k}}}" + "\n" + r"\tiny" + "\n" + r"\begin{tabular}{" + width * ncol + "}" + "\n" + r"\hline" + "\n"
                     + " & ".join(esc(c) for c in header) + r" \\" + "\n" + r"\hline" + "\n" + body + "\n" + r"\hline" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n")
    return "\n".join(parts)


def main_supplement() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not (WORK / "tables" / "versions.md").exists() or not (WORK / "validation" / "published_accuracy.md").exists():
        # release: these two working tables were written by hand and are not produced by this repository; the
        # manuscript does not use tab_versions / tab_published (Supplementary Data Sheet 2, F2 replaces them)
        print("skipped tab_versions / tab_published (working tables not present)")
        return
    (OUT / "tab_versions.tex").write_text(
        md_to_latex(WORK / "tables" / "versions.md", "tab:sversions", "Software and models of the measurement pipeline (Japanese working table; to be translated)"),
        encoding="utf-8")
    (OUT / "tab_published.tex").write_text(
        md_to_latex(WORK / "validation" / "published_accuracy.md", "tab:spublished", "Published benchmark accuracy of the models (Japanese working table; to be translated)",
                    skip_headings=("出典",)),
        encoding="utf-8")
    print("supplement tables written")


if __name__ == "__main__":
    main_supplement()


# ---------------------------------------------------------------- supplementary tables from extra_v1.json and map/observed.json
def _ci(v, ci):
    return f"${v:+.2f}$ (${ci[0]:+.2f}$ to ${ci[1]:+.2f}$)"


def supp_from_extra() -> None:
    ex = load(WORK / "extra" / "extra_v1.json")
    tilt = load(WORK / "extra" / "tilt_threshold_v1.json")
    if not ex:
        return
    pair_en = {"txt_attention_bid_per_min@共同注意": "Attention-bid rate, joint attention",
               "ges_child_head_turn_z@共同注意": "Head turn after a bid, joint attention",
               "dyad_silence_frac_all@本": "Silent fraction, book story",
               "dyad_silence_frac_all@自由遊び": "Silent fraction, free play",
               "ges_child_leaning_away_per_min@実演": "Large trunk tilt rate, demonstration"}
    # S4 adjustments
    rows = []
    for k, e in ex["adjust"].items():
        rows.append(f"{pair_en[k]} & {_ci(e['none']['rho'], e['none']['ci'])} ({e['none']['n']}) & {_ci(e['recording']['rho'], e['recording']['ci'])} & "
                    f"{_ci(e['recording_length_age_sex_examiner_A1_E1']['rho'], e['recording_length_age_sex_examiner_A1_E1']['ci'])} ({e['recording_length_age_sex_examiner_A1_E1']['n']}) & "
                    f"{_ci(e['target_SA_minus_A7']['rho'], e['target_SA_minus_A7']['ci'])} \\\\")
    (OUT / "tab_s_adjust.tex").write_text(r"""\begin{table}[p]
\caption{Rank partial correlations of the five designated pairs with the SA score (95\% bootstrap intervals over
children; $n$ in parentheses where it differs): unadjusted; controlling the three recording conditions (audio noise
level, child's and examiner's shoulder width in pixels); controlling the recording conditions together with activity
duration, age, sex, the examiner (two indicators), language level (A-1) and overactivity (E-1); and, unadjusted, against
the SA score less item A-7.}
\label{tab:s_adjust}
\tiny
\begin{tabular}{lllll}
\hline
Pair & Unadjusted & Recording conditions & All controls & SA $-$ A-7 \\
\hline
""" + "\n".join(rows) + "\n" + r"""\hline
\end{tabular}
\end{table}
""", encoding="utf-8")
    # S10 boundary + S11 examiner + S12 tilt thresholds
    b = ex["boundary"]
    rows = [f"{pair_en[k]} & {_ci(b['shift_0'][k]['rho'], b['shift_0'][k]['ci'])} & {_ci(b['shift_m10'][k]['rho'], b['shift_m10'][k]['ci'])} & {_ci(b['shift_p10'][k]['rho'], b['shift_p10'][k]['ci'])} \\\\"
            for k in b["shift_0"]]
    (OUT / "tab_s_boundary.tex").write_text(r"""\begin{table}[p]
\caption{Sensitivity of the five designated pairs to the activity boundaries: every hand-marked boundary shifted by
$-10$~s and by $+10$~s, the features recomputed by the same code.}
\label{tab:s_boundary}
\tiny
\begin{tabular}{llll}
\hline
Pair & Boundaries as marked & $-10$~s & $+10$~s \\
\hline
""" + "\n".join(rows) + "\n" + r"""\hline
\end{tabular}
\end{table}
""", encoding="utf-8")
    rows = []
    for k, e in ex["examiner"].items():
        cells = " & ".join(f"${e[f'without_{x}']['rho']:+.2f}$ ({e[f'without_{x}']['n']}) / ${e[f'within_{x}']['rho']:+.2f}$ ({e[f'within_{x}']['n']})" for x in ("E1", "E2", "E3"))
        rows.append(f"{pair_en[k]} & ${e['all']:+.2f}$ & {cells} \\\\")
    (OUT / "tab_s_examiner.tex").write_text(r"""\begin{table}[p]
\caption{The five designated pairs with each examiner's children removed (``without'') and within each examiner's
children alone (``within''); $n$ in parentheses. Examiners are labelled E1--E3 in order of the number of children
assessed.}
\label{tab:s_examiner}
\tiny
\begin{tabular}{lrlll}
\hline
Pair & All & without E1 / within E1 & without E2 / within E2 & without E3 / within E3 \\
\hline
""" + "\n".join(rows) + "\n" + r"""\hline
\end{tabular}
\end{table}
""", encoding="utf-8")
    if tilt:
        t = tilt["tilt_threshold"]
        rows = [f"Rate of points above {k.split('_')[-1]} degrees & {_ci(v['rho'], v['ci'])} & {v['zero_frac']:.2f} \\\\" for k, v in t.items() if k.startswith("rate_gt")]
        rows.append(f"Any point above 20 degrees (binary) & {_ci(t['any_tilt_gt_20_binary']['rho'], t['any_tilt_gt_20_binary']['ci'])} & --- \\\\")
        (OUT / "tab_s_tilt.tex").write_text(r"""\begin{table}[p]
\caption{Sensitivity of the trunk tilt pair (demonstration task, $n = 52$) to the threshold: Spearman correlation with the
SA score of the rate of 0.25-s points whose trunk angle exceeds the threshold, with the fraction of children with a
zero rate, and of the binary ``any point above 20 degrees''.}
\label{tab:s_tilt}
\tiny
\begin{tabular}{lll}
\hline
Feature & $\rho$ (95\% CI) & Zero fraction \\
\hline
""" + "\n".join(rows) + "\n" + r"""\hline
\end{tabular}
\end{table}
""", encoding="utf-8")
    # S9 map cells with intervals
    o = load(WORK / "map" / "observed.json")
    if o:
        rows = [f"{esc(c['span'])} & {esc(c['block'])} & {c['n']} & {c['n_features']} & {_ci(c['rho_cv'], c['ci'])} \\\\" for c in o["cells"]]
        (OUT / "tab_s_map.tex").write_text(r"""\begin{table}[p]
\caption{Every entry of the broad set with its 95\% bootstrap interval: the out-of-sample Spearman correlation $\rho_{cv}$
between the SA score and the centred nested-cross-validated ridge prediction from one block of features (plus the
eight covariates) in one span; $n$ children and number of features in the block.}
\label{tab:s_map}
\tiny
\begin{tabular}{llrrl}
\hline
Span & Block & $n$ & Features & $\rho_{cv}$ (95\% CI) \\
\hline
""" + "\n".join(rows) + "\n" + r"""\hline
\end{tabular}
\end{table}
""", encoding="utf-8")
    print("supplementary tables from extra/map written")


if __name__ == "__main__":
    supp_from_extra()
