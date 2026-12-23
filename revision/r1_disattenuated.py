"""First review round (December 2026): cross-activity agreement corrected for within-activity reliability
(rules fixed before the run). The SA score is not read.

For the silent fraction and the trunk tilt rate, for each pair of the four activities of the five pairs:
  r_ab  = Spearman between activities a and b (children with both values; checked against the paper's pairwise.csv)
  rel_a = split-half reliability of the feature in activity a: Spearman between the odd and even 30-s blocks
          ($ADOS_ROOT/analysis/r1/{odd,even}), stepped up by Spearman-Brown 2r / (1 + r)
  corrected r_ab = r_ab / sqrt(rel_a * rel_b); per feature, the mean over the 6 pairs.
95% intervals: 10,000 bootstrap resamples of children (seed 20261215); r_ab and the reliabilities are recomputed in
each resample.

Reads: $ADOS_ROOT/analysis/features (the paper's feature tables), $ADOS_ROOT/analysis/r1/{odd,even}/features
  (revision/r1_extract.sh), $ADOS_ROOT/analysis/outputs2/feature_similarity_speakerfree/pairwise.csv (pairs/run_all.sh).
Writes: $ADOS_ROOT/analysis/r1/r1_disattenuated.json
Usage: .venv-pipeline/bin/python revision/r1_disattenuated.py

Adapted on 2026-12-15 from the study's copy (sha256 f6c73cfdfa62c490...): the paths now come from $ADOS_ROOT
(pipeline/gen3_paths.py); the computation is unchanged.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
from gen3_paths import ANALYSIS_DIR, INPUTS_DIR  # noqa: E402

os.environ["ADOS_CONFIG"] = str(INPUTS_DIR / "analysis_r1_odd.yaml")
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "analysis"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import frontiers_extra_v1 as E  # noqa: E402

FEATS = {"dyad_silence_frac_all": "silent fraction", "ges_child_leaning_away_per_min": "trunk tilt rate"}
ACTS = [3, 4, 6, 7]
ACT_EN = {3: "joint attention", 4: "demonstration", 6: "book story", 7: "free play"}
NBOOT, SEED = 10000, 20261215
OUT = ANALYSIS_DIR / "r1" / "r1_disattenuated.json"


def rho(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(spearmanr(a[ok], b[ok])[0])


def sb(r: float) -> float:
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan


def stats(X: np.ndarray, O: np.ndarray, V: np.ndarray) -> dict:
    """X, O, V: (children, 4 activities) full, odd-block and even-block values."""
    rel = [sb(rho(O[:, j], V[:, j])) for j in range(len(ACTS))]
    pairs = {}
    for i, j in combinations(range(len(ACTS)), 2):
        r = rho(X[:, i], X[:, j])
        c = r / np.sqrt(rel[i] * rel[j]) if rel[i] > 0 and rel[j] > 0 else np.nan
        pairs[(ACTS[i], ACTS[j])] = (r, c)
    return {"rel": rel, "pairs": pairs,
            "mean_r": float(np.nanmean([v[0] for v in pairs.values()])),
            "mean_corrected": float(np.nanmean([v[1] for v in pairs.values()]))}


def main() -> None:
    pids = [str(x) for x in yaml.safe_load(E.COHORT.read_text(encoding="utf-8"))["participant_ids"]]
    full = E.load_features(ANALYSIS_DIR / "features")
    odd = E.load_features(ANALYSIS_DIR / "r1" / "odd" / "features")
    even = E.load_features(ANALYSIS_DIR / "r1" / "even" / "features")
    paper = {}
    with open(ANALYSIS_DIR / "outputs2" / "feature_similarity_speakerfree" / "pairwise.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            paper[(r["feature"], int(r["task_a"]), int(r["task_b"]))] = float(r["rho"])
    res = {"plan": "rules fixed before the run (Supplementary Material)", "nboot": NBOOT, "seed": SEED, "features": {}}
    rng = np.random.default_rng(SEED)
    for f, name in FEATS.items():
        X, O, V = (E.matrix(d, pids, f, ACTS) for d in (full, odd, even))
        obs = stats(X, O, V)
        check = {f"{a}-{b}": [round(v[0], 6), round(paper[(f, a, b)], 6)] for (a, b), v in obs["pairs"].items()}
        # tolerance 1e-3, not 1e-6 (fixed before the run): pairwise.csv was made with pandas, whose float parser
        # reads e.g. '14.399999999999999' as 14.4, which changes a few ties of the tilt rate in the demonstration task
        if any(abs(x - y) > 1e-3 for x, y in check.values()):
            raise SystemExit(f"{f}: observed pairwise rho differs from the paper's pairwise.csv: {check}")
        boots_mean, boots_pair = [], {k: [] for k in obs["pairs"]}
        n = len(pids)
        for _ in range(NBOOT):
            ix = rng.integers(0, n, n)
            s = stats(X[ix], O[ix], V[ix])
            boots_mean.append(s["mean_corrected"])
            for k, v in s["pairs"].items():
                boots_pair[k].append(v[1])
        ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
        res["features"][name] = {
            "reliability_split_half": {ACT_EN[a]: obs["rel"][i] for i, a in enumerate(ACTS)},
            "pairs": {f"{ACT_EN[a]} x {ACT_EN[b]}": {"n": int((np.isfinite(X[:, ACTS.index(a)]) & np.isfinite(X[:, ACTS.index(b)])).sum()),
                                                      "r": v[0], "corrected": v[1], "ci_corrected": ci(boots_pair[(a, b)])}
                      for (a, b), v in obs["pairs"].items()},
            "mean_r": obs["mean_r"], "mean_corrected": obs["mean_corrected"], "ci_mean_corrected": ci(boots_mean),
            "check_pairwise_vs_paper": check,
            "reading": "different quantity beyond measurement error" if ci(boots_mean)[1] < 1 else "cannot exclude measurement error"}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
