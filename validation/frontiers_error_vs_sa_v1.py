"""Is the measurement error related to the SA score? (supervisor_virtual_review_v2.md section 4, Major D)

Per child, three error measures of the automatic measurements against human judgement, correlated with the SA score:
  (a) silence  mean over the child's activity rows of (automatic silent fraction - hand-transcript silent fraction),
               and its absolute value; 12 transcribed children (validation/speech_12.json rows)
  (b) bids     automatic bid count / hand-transcript bid count, summed over the child's rows (a 1-to-1 event match is not
               stored per child, so the count ratio stands in for recall); 12 children
  (c) tilt     share of the child's rated frames on which the machine's tilt flag and the rater's answer disagree
               (403 frames, rater A1, '?' excluded); kappa reported only where both classes occur for the child
Spearman rho with the SA score and a 95 % percentile bootstrap over children (10,000). Reading rule fixed before the run:
|rho| >= 0.4 with an interval excluding 0 -> "the error tracks the SA score" (limitation); otherwise "no relation detected".

Usage (repo root): gen3/venv/bin/python gen3/scripts/frontiers_error_vs_sa_v1.py [--n-transcribed 20]
Outputs: gen3/frontiers/work/gen3_v1/robustness/error_vs_sa.{json,md} (12 transcribed children, the default), or
         error_vs_sa_<n>.{json,md} for validation/speech_<n>.json (20 children after the 2026-10-30 delivery)
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_common import provenance  # noqa: E402
from gen3_paths import ANALYSIS_DIR, GEN3_ROOT, MANIFEST_DIR  # noqa: E402

VERSION = "error_vs_sa_v1"
WORK = ANALYSIS_DIR
SPEECH = WORK / "validation" / "speech_12.json"
RATING = WORK / "rating" / "agreement_A1.tsv"
LABELS = MANIFEST_DIR / "ados_labels_v1.tsv"
OUT = WORK / "robustness"
NBOOT = 10000
RULE_ABS_RHO = 0.4


def rho_ci(x: np.ndarray, y: np.ndarray, seed: int = 1) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    r = float(spearmanr(x, y)[0]) if n >= 4 else float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(NBOOT):
        ix = rng.integers(0, n, n)
        if len(set(x[ix])) < 2 or len(set(y[ix])) < 2:
            continue
        vals.append(spearmanr(x[ix], y[ix])[0])
    vals = np.array(vals, float)
    lo, hi = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (float("nan"), float("nan"))
    tracks = bool(abs(r) >= RULE_ABS_RHO and (lo > 0 or hi < 0))
    return {"n": int(n), "rho": r, "ci": [lo, hi], "reading": "the error tracks the SA score" if tracks else "no relation detected"}


def main() -> None:
    global SPEECH
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-transcribed", type=int, default=12, help="use validation/speech_<n>.json")
    args = ap.parse_args()
    SPEECH = WORK / "validation" / f"speech_{args.n_transcribed}.json"
    name = "error_vs_sa" if args.n_transcribed == 12 else f"error_vs_sa_{args.n_transcribed}"
    labels = {r["participant_id"]: r for r in csv.DictReader(open(LABELS, encoding="utf-8"), delimiter="\t")}
    sa = {p: float(r["sa"]) for p, r in labels.items() if r.get("sa") not in ("", None)}
    sp = json.load(open(SPEECH, encoding="utf-8"))
    rows = sp["rows"]
    by = defaultdict(list)
    for r in rows:
        by[r["participant_id"]].append(r)
    res = {"version": VERSION, "rule": f"|rho| >= {RULE_ABS_RHO} and 95% interval excluding 0 -> tracks SA", "children": {}, "metrics": {}}
    pids = sorted(p for p in by if p in sa)
    sil_diff, sil_abs, bid_ratio, y = [], [], [], []
    for p in pids:
        rs = by[p]
        d = [float(r["silence_auto_all"]) - float(r["silence_manual"]) for r in rs
             if r.get("silence_auto_all") not in ("", None) and r.get("silence_manual") not in ("", None)]
        bm = sum(float(r["bids_manual"]) for r in rs if r.get("bids_manual") not in ("", None))
        ba = sum(float(r["bids_auto"]) for r in rs if r.get("bids_auto") not in ("", None))
        sil_diff.append(float(np.mean(d)) if d else np.nan)
        sil_abs.append(float(np.mean(np.abs(d))) if d else np.nan)
        bid_ratio.append(ba / bm if bm > 0 else np.nan)
        y.append(sa[p])
        res["children"][p] = {"rows": len(rs), "silence_diff_mean": sil_diff[-1], "silence_absdiff_mean": sil_abs[-1],
                              "bids_auto_over_manual": bid_ratio[-1], "sa": sa[p]}
    y = np.array(y, float)
    res["metrics"]["silence_diff_vs_sa"] = rho_ci(np.array(sil_diff, float), y, 1)
    res["metrics"]["silence_absdiff_vs_sa"] = rho_ci(np.array(sil_abs, float), y, 2)
    res["metrics"]["bids_ratio_vs_sa"] = rho_ci(np.array(bid_ratio, float), y, 3)
    # (c) tilt disagreement per child
    frames = defaultdict(list)
    for r in csv.DictReader(open(RATING, encoding="utf-8"), delimiter="\t"):
        if r["kind"] != "trunk_tilt" or r["answer_A1"] not in ("0", "1") or r["machine_flag"] in ("", None):
            continue
        frames[r["participant_id"]].append((int(float(r["machine_flag"])), int(r["answer_A1"])))
    tp, dis, kap, ysa = [], [], [], []
    for p, fr in sorted(frames.items()):
        if p not in sa or len(fr) < 3:
            continue
        m = np.array([a for a, _ in fr]); h = np.array([b for _, b in fr])
        dis.append(float(np.mean(m != h))); ysa.append(sa[p]); tp.append(p)
        po = float(np.mean(m == h)); pe = float(np.mean(m) * np.mean(h) + (1 - np.mean(m)) * (1 - np.mean(h)))
        kap.append((po - pe) / (1 - pe) if pe < 1 else np.nan)
        res["children"].setdefault(p, {})["tilt_frames"] = len(fr)
        res["children"][p]["tilt_disagreement"] = dis[-1]
        res["children"][p]["tilt_kappa"] = kap[-1]
    res["metrics"]["tilt_disagreement_vs_sa"] = rho_ci(np.array(dis, float), np.array(ysa, float), 4)
    res["metrics"]["tilt_kappa_vs_sa"] = rho_ci(np.array(kap, float), np.array(ysa, float), 5)
    res["metrics"]["tilt_kappa_vs_sa"]["note"] = "kappa undefined for children whose frames are all one class; those are excluded"
    res["n_speech_children"] = len(pids)
    res["n_tilt_children"] = len(tp)
    res["sa_range_speech_children"] = [float(y.min()), float(y.max())] if len(y) else None
    res["provenance"] = provenance([SPEECH, RATING, LABELS], params={"version": VERSION, "nboot": NBOOT, "rule_abs_rho": RULE_ABS_RHO})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    L = [f"# Measurement error versus the SA score ({VERSION})", "",
         f"- speech: {len(pids)} transcribed children (SA {res['sa_range_speech_children']}); tilt: {len(tp)} children with rated frames",
         f"- rule (fixed before the run): {res['rule']}", ""]
    for k, v in res["metrics"].items():
        L.append(f"- {k}: n {v['n']}, rho {v['rho']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] -> {v['reading']}" + (f" ({v['note']})" if "note" in v else ""))
    (OUT / f"{name}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
