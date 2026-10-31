"""Agreement of child speech features computed from manual and from automatic speech regions (case 4, plan v1).

Plan: docs/preregistration/case4_feature_agreement_v1.md (features F1-F7, BRIDGE 0.3 s, ICC(A,1) and ICC(C,1),
bootstrap over IDs). Manual regions: the manual utterances (child; adult = examiner + parent) of
outputs/<ID>/reference/<ID>_manual_labels_v1.json. Automatic regions: the role detector's turns
outputs/<ID>/diarization/<ID>_<system>.json (cross-validated: the model used for an ID never saw it).
Utterances: regions of one role in time order, joined when the gap is < BRIDGE (overlaps are joined too).
Outputs: gen3/outputs/evaluation/feature_agreement_<system>.tsv (per ID: manual and automatic value of each feature)
and .json (agreement per feature with 95% bootstrap intervals, provenance). Prints aggregate values only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_common import provenance, write_json, write_text  # noqa: E402
from gen3_paths import OUTPUTS_DIR, labelled_ids, participant_output_dir, reference_dir  # noqa: E402

BRIDGE = 0.3      # s, utterance joining
GAP_MAX = 5.0     # s, |child onset - preceding adult end| kept for F5
RESPONSE = 2.0    # s, window after an adult utterance for F7
N_BOOT = 2000
FEATURES = {
    "F1_child_minutes": "子どもの発話時間（分）",
    "F2_child_share": "子どもの発話の割合",
    "F3_child_utts_per_min": "子どもの発話の頻度（1 分あたり）",
    "F4_child_utt_median_s": "子どもの発話の長さの中央値（s）",
    "F5_gap_median_s": "子どもの応答の間の中央値（s）",
    "F6_child_overlap_share": "子どもの発話の重なりの割合",
    "F7_response_rate": "大人の発話の後 2 s 以内の子どもの応答率",
}


def utterances(regions: list[tuple[float, float]], T: float) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted((max(0.0, s), min(T, e)) for s, e in regions):
        if e <= s:
            continue
        if out and s - out[-1][1] < BRIDGE:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Total time in both of two sorted lists of disjoint intervals."""
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        tot += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def features(child: list[tuple[float, float]], adult: list[tuple[float, float]], T: float) -> dict:
    c = sum(e - s for s, e in child)
    a = sum(e - s for s, e in adult)
    a_start = np.array([s for s, _ in adult])
    a_end = np.array([e for _, e in adult])
    c_start = np.array([s for s, _ in child])
    gaps = []
    for s, _ in child:
        before = a_start < s
        if before.any():
            g = s - a_end[before].max()
            if abs(g) <= GAP_MAX:
                gaps.append(g)
    responded = [bool(((c_start >= e) & (c_start <= e + RESPONSE)).any()) for e in a_end]
    return {
        "F1_child_minutes": c / 60,
        "F2_child_share": c / (c + a) if c + a > 0 else np.nan,
        "F3_child_utts_per_min": len(child) / (T / 60),
        "F4_child_utt_median_s": float(np.median([e - s for s, e in child])) if child else np.nan,
        "F5_gap_median_s": float(np.median(gaps)) if gaps else np.nan,
        "F6_child_overlap_share": overlap(child, adult) / c if c > 0 else np.nan,
        "F7_response_rate": float(np.mean(responded)) if responded else np.nan,
    }


def icc(x: np.ndarray) -> tuple[float, float]:
    """ICC(A,1) and ICC(C,1) of an (n subjects, k raters) table (McGraw & Wong 1996)."""
    n, k = x.shape
    m, ri, cj = x.mean(), x.mean(1), x.mean(0)
    msr = k * ((ri - m) ** 2).sum() / (n - 1)
    msc = n * ((cj - m) ** 2).sum() / (k - 1)
    mse = ((x - ri[:, None] - cj[None, :] + m) ** 2).sum() / ((n - 1) * (k - 1))
    return (float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)),
            float((msr - mse) / (msr + (k - 1) * mse)))


def agreement(man: np.ndarray, auto: np.ndarray) -> dict:
    a, c = icc(np.stack([man, auto], 1))
    return {"icc_a1": a, "icc_c1": c, "r": float(np.corrcoef(man, auto)[0, 1]),
            "mean_manual": float(man.mean()), "mean_auto": float(auto.mean()),
            "mean_diff": float((auto - man).mean()), "rel_diff": float((auto - man).mean() / man.mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--system", default="wavlm_role_v1")
    args = ap.parse_args()
    ids = sorted(labelled_ids())
    rows, inputs = [], []
    for pid in ids:
        ref_path = reference_dir(pid) / f"{pid}_manual_labels_v1.json"
        hyp_path = participant_output_dir(pid) / "diarization" / f"{pid}_{args.system}.json"
        ref, hyp = json.loads(ref_path.read_text()), json.loads(hyp_path.read_text())
        T = sum(p["video"]["n_frames"] / p["video"]["fps"] for p in ref["timeline"]["parts"])
        man = {r: utterances([(u["start"], u["end"]) for u in ref["utterances"]
                              if (u["speaker"] == "child") == (r == "child")], T) for r in ("child", "adult")}
        auto = {r: utterances([(t["start"], t["end"]) for t in hyp["speaker_diarization"] if t["speaker"] == r], T)
                for r in ("child", "adult")}
        rows.append({"pid": pid, "session_min": T / 60,
                     "manual": features(man["child"], man["adult"], T),
                     "auto": features(auto["child"], auto["adult"], T)})
        inputs += [ref_path, hyp_path]

    result = {}
    for f in FEATURES:
        man = np.array([r["manual"][f] for r in rows])
        auto = np.array([r["auto"][f] for r in rows])
        ok = ~(np.isnan(man) | np.isnan(auto))
        man, auto = man[ok], auto[ok]
        est = agreement(man, auto)
        boots = np.random.default_rng(0).integers(0, len(man), (N_BOOT, len(man)))
        with np.errstate(all="ignore"):
            bs = [agreement(man[b], auto[b]) for b in boots]
        ci = {k: [float(np.nanpercentile([b[k] for b in bs], 2.5)), float(np.nanpercentile([b[k] for b in bs], 97.5))]
              for k in ("icc_a1", "icc_c1", "r", "rel_diff")}
        result[f] = {"name": FEATURES[f], "n": int(ok.sum()), **est, "ci95": ci}

    header = ["pid", "session_min"] + [f"{f}_{s}" for f in FEATURES for s in ("manual", "auto")]
    lines = ["\t".join(header)] + ["\t".join([r["pid"], f"{r['session_min']:.2f}"] + [
        f"{r[s][f]:.4f}" for f in FEATURES for s in ("manual", "auto")]) for r in rows]
    out = OUTPUTS_DIR / "evaluation" / f"feature_agreement_{args.system}"
    write_text(out.with_suffix(".tsv"), "\n".join(lines) + "\n")
    write_json(out.with_suffix(".json"), {
        "system": args.system, "plan": "docs/preregistration/case4_feature_agreement_v1.md", "ids": ids,
        "agreement": result, "provenance": provenance(inputs, params={
            "bridge_s": BRIDGE, "gap_max_s": GAP_MAX, "response_window_s": RESPONSE, "n_boot": N_BOOT, "seed": 0})})
    print(f"{'feature':26s} {'n':>3s} {'ICC(A,1)':>20s} {'ICC(C,1)':>8s} {'r':>6s} {'manual':>8s} {'auto':>8s} {'diff%':>6s}")
    for f, v in result.items():
        lo, hi = v["ci95"]["icc_a1"]
        print(f"{f:26s} {v['n']:3d} {v['icc_a1']:6.3f} [{lo:5.2f},{hi:5.2f}] {v['icc_c1']:8.3f} {v['r']:6.3f} "
              f"{v['mean_manual']:8.3f} {v['mean_auto']:8.3f} {100 * v['rel_diff']:6.1f}")


if __name__ == "__main__":
    main()
