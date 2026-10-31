"""Recording-condition checks for the multimodal features (loudness and motion scale).

Two suspicions from the feature summary (2026-10-23):
  - loudness: the child's and the examiner's loudness correlate strongly across sessions (0.71 / 0.80),
    so it may measure the recording level rather than the voice;
  - motion: the examiner's wrist speed correlates with the child-examiner distance (0.82), so the
    normalisation by shoulder width may not remove the camera distance / zoom.
Per session this script computes the recording quantities, then Spearman correlations among them,
with the loudness / motion features, with the ADOS SA score, and the examiner / exam-year spread.

  noise_db           median loudness while neither role speaks (speech-role detector turns)
  child_snr_db       child loudness median - noise_db (likewise examiner_snr_db)
  child_minus_exam   child loudness median - examiner loudness median
  <role>_shoulder_px median shoulder width on the square-pixel grid (camera distance / zoom)

Inputs:  gen3/outputs/<ID>/mm/<ID>_mm_features_v1.json, roles/<ID>_roles_v2.npz,
         gen3/work/<ID>/audio_primitives/<ID>_loudness.npz, diarization turns, gen3/manifest/ados_labels_v1.tsv
Output:  gen3/outputs/evaluation/mm_estimate_v1/quality_check_<feature version>.{json,tsv},
         gen3/manifest/recording_conditions_v1.{tsv,json} (noise_db and both shoulder widths per session, the
         covariates of mm_estimate.py --adjust-recording; they do not depend on the feature version)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout

from scipy.stats import kruskal, spearmanr  # noqa: E402

import mm_features as MF  # noqa: E402
from gen3_common import provenance, write_json, write_text  # noqa: E402
from gen3_paths import MANIFEST_DIR, OUTPUTS_DIR, check_writable, participant_output_dir, participant_work_dir  # noqa: E402

OUT_DIR = OUTPUTS_DIR / "evaluation" / "mm_estimate_v1"   # quality_check_<feature version>.*
LABELS = MANIFEST_DIR / "ados_labels_v1.tsv"
RECORDING = MANIFEST_DIR / "recording_conditions_v1.tsv"
RECORDING_COLS = ("noise_db", "child_shoulder_px", "examiner_shoulder_px")


def session_row(pid: str, version: str) -> dict:
    f = json.loads((participant_output_dir(pid) / "mm" / f"{pid}_mm_features_{version}.json").read_text())
    feat = f["features"]["session"]
    L = np.load(participant_work_dir(pid) / "audio_primitives" / f"{pid}_loudness.npz")
    loud = L["level_dbfs"].astype(float)
    loud[~L["valid"]] = np.nan
    at = 0.01 * np.arange(len(loud))
    tr = MF.turns(pid)
    cm, em = MF.turn_mask(at, tr["child"]), MF.turn_mask(at, tr["examiner"])
    noise = float(np.nanmedian(loud[~cm & ~em]))
    R = np.load(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz")
    row = {"participant_id": pid, "noise_db": noise}
    for p in ("child", "examiner"):
        k = R[f"{p}_body_kpts"].astype(float)
        ok = (k[:, 5, 2] >= MF.KP_MIN) & (k[:, 6, 2] >= MF.KP_MIN)
        sw = np.hypot((k[ok, 5, 0] - k[ok, 6, 0]) * MF.X_SCALE, k[ok, 5, 1] - k[ok, 6, 1])
        row[f"{p}_shoulder_px"] = float(np.median(sw))
    keys = ("child_V_loud_sd_db", "examiner_V_loud_sd_db", "child_V_loud_med_db", "examiner_V_loud_med_db",
            "child_V_loud_diff_db", "child_V_loud_sd_ratio", "child_M_upper_speed_med", "child_M_wrist_speed_p90",
            "examiner_M_upper_speed_med", "examiner_M_wrist_speed_p90", "I_distance_med", "I_motion_sync_excess")
    for k in keys:
        if k in feat:
            row[k] = feat[k]
    return row


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--feature-version", default="v1")
    version = ap.parse_args().feature_version
    labels = {r["participant_id"]: r for r in csv.DictReader(open(LABELS, encoding="utf-8"), delimiter="\t")}
    pids = sorted(labels)
    rows = [session_row(p, version) for p in pids]
    with open(check_writable(RECORDING), "w", encoding="utf-8") as f:
        f.write("participant_id\t" + "\t".join(RECORDING_COLS) + "\n")
        for r in rows:
            f.write(r["participant_id"] + "\t" + "\t".join(f"{r[k]:.4f}" for k in RECORDING_COLS) + "\n")
    write_json(RECORDING.with_suffix(".json"), {
        "columns": {"noise_db": "median loudness [dBFS] while neither role speaks (speech-role detector turns)",
                    "child_shoulder_px": "median shoulder width of the child, square-pixel grid (camera distance / zoom)",
                    "examiner_shoulder_px": "the same for the examiner"},
        "provenance": provenance([], params={"script": "mm_quality_check.py", "n": len(rows)})})
    for r in rows:
        lab = labels[r["participant_id"]]
        r["sa"] = float(lab["sa"])
        r["examiner"] = lab["examiner"]
        r["exam_year"] = float(lab["exam_year"]) if lab["exam_year"] not in ("", "NA") else np.nan
    keys = [k for k in rows[0] if k not in ("participant_id", "examiner")]
    M = {k: np.array([r[k] for r in rows], float) for k in keys}
    corr = {}
    for a in keys:
        for b in keys:
            if a < b:
                ok = np.isfinite(M[a]) & np.isfinite(M[b])
                corr[f"{a}|{b}"] = float(spearmanr(M[a][ok], M[b][ok]).statistic)
    exams = np.array([r["examiner"] for r in rows])
    by_exam = {}
    for k in keys:
        groups = [M[k][(exams == e) & np.isfinite(M[k])] for e in sorted(set(exams))]
        by_exam[k] = {"medians": {e: float(np.median(g)) for e, g in zip(sorted(set(exams)), groups)},
                      "kruskal_p": float(kruskal(*groups).pvalue)}
    write_json(OUT_DIR / f"quality_check_{version}.json", {
        "rows": rows, "spearman": corr, "by_examiner": by_exam,
        "provenance": provenance([LABELS], params={"noise": "median loudness with no role speaking"})})
    focus = [k for k in ["noise_db", "child_V_loud_med_db", "examiner_V_loud_med_db", "child_V_loud_diff_db",
             "child_V_loud_sd_ratio", "child_V_loud_sd_db", "examiner_V_loud_sd_db", "child_shoulder_px",
             "examiner_shoulder_px", "child_M_upper_speed_med", "examiner_M_wrist_speed_p90", "I_distance_med",
             "I_motion_sync_excess"] if k in keys]
    lines = ["quantity\tvs_sa\tvs_noise_db\tvs_child_shoulder_px\tvs_examiner_shoulder_px\tvs_exam_year\texaminer_kruskal_p"]
    for k in focus:
        def c(o):
            if o == k:
                return "—"
            return f"{corr.get(f'{min(k, o)}|{max(k, o)}', float('nan')):+.2f}"
        lines.append(f"{k}\t{c('sa')}\t{c('noise_db')}\t{c('child_shoulder_px')}\t{c('examiner_shoulder_px')}\t"
                     f"{c('exam_year')}\t{by_exam[k]['kruskal_p']:.3f}")
    write_text(OUT_DIR / f"quality_check_{version}.tsv", "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
