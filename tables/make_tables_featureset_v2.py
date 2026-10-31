"""Supplementary Table S3 in English: the frozen broad feature set, written so that every feature can be
reconstructed: (A) the base signals per person with their definitions and parameters, (B) the per-person features as
signal x statistic, (C) the ten features of the pair with their formulas, (D) the four pre-specified features.
Definitions follow gen3/scripts/mm_features.py (v2 of the extractor, the version the frozen set uses) and the frozen
file config/feature_set_v2.json. Run: gen3/venv/bin/python gen3/frontiers/paper/latex/v2/make_tables_featureset_v2.py
Writes v2/tables/tab_featureset.tex (replacing the table whose definitions were in Japanese).
"""

from __future__ import annotations

import json
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))   # release layout: paths come from pipeline/gen3_paths.py
from gen3_paths import ANALYSIS_DIR, FEATURE_SET_JSON, TABLES_OUT, VALIDATION_TRANSCRIPTS_DIR  # noqa: E402

FROZEN = FEATURE_SET_JSON                    # config/feature_set_v2.json
OUT = TABLES_OUT                             # $ADOS_ROOT/paper/tables

SIGNALS = [
    ("M", "Upper-body speed", "Median over the nose, shoulders, elbows and wrists of the displacement of the keypoint between frames 0.2~s apart, per second, in units of the person's median torso length (shoulder midpoint to hip midpoint); keypoints with confidence below 0.3 are dropped and at least three of the seven are needed. The $x$ coordinate is scaled by 4/3 before any distance (non-square pixels).", "YOLO11x-pose"),
    ("M", "Wrist speed", "Mean of the two wrists' speeds, defined as above.", "YOLO11x-pose"),
    ("M", "Wrist oscillation", "Per 4-s window (step 2~s), the share of the spectral power of the wrist position relative to the shoulder midpoint (in torso lengths, linearly detrended, Hann window) that lies in 2--6~Hz, over the power in 0.3--6~Hz; the larger of the two wrists; a window needs 90\\% of its frames valid.", "YOLO11x-pose"),
    ("M", "Trunk tilt", "Absolute angle from the vertical of the line from the shoulder midpoint to the hip midpoint (degrees).", "YOLO11x-pose"),
    ("F", "Face visible", "Whether a face was detected, among frames in which the body was detected.", "SCRFD"),
    ("F", "Smile", "Mean of the mouthSmileLeft and mouthSmileRight blendshapes (0 to 1); smiling means a value of at least 0.5.", "py-feat"),
    ("F", "Action-unit variability", "Mean over 19 action units (AU20 excluded) of the standard deviation over frames of the unit's intensity (at least 30 frames with all units).", "py-feat"),
    ("F", "Valence, arousal", "The model's valence and arousal per frame.", "py-feat"),
    ("F", "Head yaw speed", "Absolute rate of change of the head yaw angle, degrees per second.", "InsightFace"),
    ("F", "Looks at the partner", "1 when the gaze direction projected on the image plane lies within 30 degrees of the direction from the person's head centre to the partner's head centre (in-plane gaze length at least 0.3), 0 otherwise, undefined when the gaze or either head is missing.", "GaT, SCRFD"),
    ("V", "Turns", "The person's speech segments from the role detector after the fixed post-processing (Measurement pipeline). Talk fraction: speaking time over the span's duration. Utterances per minute: number of turn onsets per minute. Utterance length: turn duration in seconds.", "WavLM role detector"),
    ("V", "Pitch", "Fundamental frequency (confidence at least 0.5) in frames where only this person speaks, in semitones relative to 100~Hz; the range is the 90th minus the 10th percentile (at least 50 frames).", "SwiftF0"),
    ("V", "Loudness relative to the examiner (child only)", "Median RMS loudness (dB) in frames where only the child speaks minus the examiner's median in frames where only the examiner speaks; the variability ratio is the ratio of the two standard deviations (at least 50 frames each). Absolute loudness follows the recording and is not used.", "RMS, 25-ms windows"),
    ("V", "Laughter (child only)", "Mean probability of the laughter classes (Laughter, Giggle, Belly laugh, Baby laughter) in frames where only the child speaks (at least 25 frames).", "sound-event model"),
]

PERSON_FEATURES = [  # (feature suffix, signal, statistic, examiner too)
    ("M\\_upper\\_speed\\_med", "upper-body speed", "median", True), ("M\\_upper\\_speed\\_p90", "upper-body speed", "90th percentile", True),
    ("M\\_wrist\\_speed\\_med", "wrist speed", "median", True), ("M\\_wrist\\_speed\\_p90", "wrist speed", "90th percentile", True),
    ("M\\_wrist\\_osc\\_p90", "wrist oscillation", "90th percentile of windows", True), ("M\\_trunk\\_tilt\\_med", "trunk tilt", "median", True),
    ("F\\_face\\_visible\\_frac", "face visible", "fraction of frames", True), ("F\\_smile\\_med", "smile", "median", True),
    ("F\\_smile\\_frac", "smiling", "fraction of frames", True), ("F\\_au\\_variability", "action-unit variability", "as defined", True),
    ("F\\_valence\\_med", "valence", "median", True), ("F\\_arousal\\_med", "arousal", "median", True),
    ("F\\_head\\_yaw\\_speed\\_med", "head yaw speed", "median", True), ("F\\_look\\_partner\\_frac", "looks at the partner", "fraction of frames", True),
    ("V\\_talk\\_frac", "turns", "talk fraction", True), ("V\\_utt\\_per\\_min", "turns", "utterances per minute", True),
    ("V\\_utt\\_len\\_med", "turns", "median utterance length", True), ("V\\_f0\\_med\\_st", "pitch", "median", True),
    ("V\\_f0\\_range\\_st", "pitch", "range", True), ("V\\_loud\\_diff\\_db", "loudness relative to the examiner", "difference of medians", False),
    ("V\\_loud\\_sd\\_ratio", "loudness relative to the examiner", "ratio of standard deviations", False), ("V\\_laugh\\_mean", "laughter", "mean", False),
]

PAIR = [
    ("I\\_child\\_reply\\_dP", "Reply contingency of the child: $\\Delta P$ with triggers the ends of the examiner's turns and responses the onsets of the child's turns, window 2~s."),
    ("I\\_examiner\\_reply\\_dP", "Reply contingency of the examiner: the mirror image, window 2~s."),
    ("I\\_child\\_reply\\_gap\\_med", "Median gap from the end of an examiner turn to the onset of the next child turn, over gaps shorter than 5~s."),
    ("I\\_child\\_look\\_after\\_examiner\\_speech\\_dP", "$\\Delta P$ with triggers the onsets of the examiner's turns and responses the onsets of the child's looking at the partner (an onset needs 0.5~s of observed not-looking before it), window 3~s; a window counts only if the child's gaze is observed in at least half of it."),
    ("I\\_examiner\\_look\\_after\\_child\\_speech\\_dP", "The mirror image: the examiner's looking after the child's turn onsets, window 3~s."),
    ("I\\_child\\_smile\\_after\\_examiner\\_smile\\_dP", "$\\Delta P$ with triggers the onsets of the examiner's smiling and responses the onsets of the child's smiling, window 3~s."),
    ("I\\_examiner\\_smile\\_after\\_child\\_smile\\_dP", "The mirror image, window 3~s."),
    ("I\\_motion\\_sync\\_excess", "Movement synchrony in excess of chance: the two persons' upper-body speeds in 0.1-s bins; in each 10-s window (step 5~s) the largest $|r|$ (Pearson) over lags of $\\pm 3$~s, as Fisher's $z$; the mean over the windows of the span minus the same quantity with the examiner's series shifted by 60~s (mean of the two directions)."),
    ("I\\_mutual\\_gaze\\_excess", "$P(\\text{both look at each other}) - P(\\text{child looks}) \\cdot P(\\text{examiner looks})$ over the frames in which both flags are defined (at least 100)."),
    ("I\\_distance\\_med", "Median over frames of the distance between the two shoulder midpoints, divided by the mean of the two persons' median torso lengths."),
]

PAPER = [
    ("dyad\\_silence\\_frac\\_all", "Silent fraction (Section 2.6 of the main text)."),
    ("txt\\_attention\\_bid\\_per\\_min", "Attention-bid rate."),
    ("ges\\_child\\_head\\_turn\\_z", "Head turn after the first bid, $z$-scored within the child."),
    ("ges\\_child\\_leaning\\_away\\_per\\_min", "Large trunk tilt rate."),
]


def main() -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    names = [f["name"] for f in frozen["features"]]
    assert len(names) == 55, len(names)
    OUT.mkdir(parents=True, exist_ok=True)
    L = [r"""\begin{table}[p]
\caption{The frozen broad feature set (55 features; file \texttt{feature\_set\_v2.json}, whose list the analysis
code checks before it runs). (A) The base signals of each person, computed per frame from the measurement pipeline,
with their definitions and parameters. (B) The 41 features of the child and of the examiner: a base signal summarised
over the frames of the activity by the statistic shown (``med'' median, ``p90'' 90th percentile, ``frac'' fraction of
frames); the examiner's features are the same except the three marked child only. (C) The ten features of the pair.
$\Delta P$ is the contingency of one person's behaviour on the other's, defined in Supplementary Note 4 as the share of
triggers followed by a response within the window minus the share of time points in the activity followed by a
response within the same window. (D) The four pre-specified features of the main text. A feature is undefined in an
activity when its input is missing or below the minimum number of frames or events given here.}
\label{tab:featureset}
\tiny
\begin{tabular}{p{0.9cm}p{2.9cm}p{9.2cm}p{2.2cm}}
\hline
\multicolumn{4}{l}{\textbf{(A) Base signals per person}} \\
Family & Signal & Definition and parameters & Model \\
\hline"""]
    for fam, name, defn, model in SIGNALS:
        L.append(f"{fam} & {name} & {defn} & {model} \\\\")
    L.append(r"""\hline
\multicolumn{4}{l}{\textbf{(B) Features of the child and of the examiner (prefix \texttt{child\_} or \texttt{examiner\_})}} \\
Family & Feature & Signal, statistic & Examiner \\
\hline""")
    for suf, sig, stat, ex in PERSON_FEATURES:
        fam = suf[0]
        L.append(f"{fam} & \\texttt{{{suf}}} & {sig}, {stat} & {'yes' if ex else 'child only'} \\\\")
    L.append(r"""\hline
\multicolumn{4}{l}{\textbf{(C) Features of the pair (I)}} \\
Family & Feature & Definition & \\
\hline""")
    for name, defn in PAIR:
        L.append(f"I & \\texttt{{{name}}} & {defn} & \\\\")
    L.append(r"""\hline
\multicolumn{4}{l}{\textbf{(D) The four pre-specified features (Section 2.6 of the main text)}} \\
\hline""")
    for name, defn in PAPER:
        L.append(f" & \\texttt{{{name}}} & {defn} & \\\\")
    L.append(r"""\hline
\end{tabular}
\end{table}
""")
    (OUT / "tab_featureset.tex").write_text("\n".join(L), encoding="utf-8")
    n_b = len(PERSON_FEATURES) + sum(1 for *_, ex in PERSON_FEATURES if ex)
    print(f"wrote tab_featureset.tex: {len(SIGNALS)} signals, {n_b} person features, {len(PAIR)} pair, {len(PAPER)} paper = {n_b + len(PAIR) + len(PAPER)}")


if __name__ == "__main__":
    main()
