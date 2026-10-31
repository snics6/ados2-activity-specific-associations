"""One-sided statistics for the five designated pairs (2026-10-29; the user's decision of that day: the pairs whose sign
was fixed before the measurements are tested one-sided, with matching one-sided 95% bounds, while comparisons without
a pre-specified direction stay two-sided).

Nothing is re-estimated; the same data, seeds and resamples as the manuscript's numbers are reused:
  * the one-sided permutation p and its BH q within the five (already in work/gen3_v1/paper/numbers.json, "primary":
    p_one, q) -- the frozen design of code/2_analysis/scripts2/run_exp2_speakerfree.py was one-sided from the start;
  * one-sided 95% bounds: the bootstrap of code/2_analysis/src2/ados_pre/confirm.py boot_ci (copied below, seed
    SEED_BOOT + sum(ord(key)), 10,000 resamples), read at the 5th percentile for a pair with a positive sign and at the
    95th for a negative sign. The script first reproduces the manuscript's two-sided interval exactly from the same
    resamples, so that the one-sided bound comes from the identical bootstrap distribution;
  * q16: the BH adjustment over the sixteen pairs of the 4 x 4 grid, with the one-sided p of the five designated pairs
    and the two-sided p of the eleven mismatched pairs (which have no pre-specified sign), the latter taken from
    work/gen3_v1/paper/results/round1/bh16.csv;
  * q_exam: the permutation of the SA scores within each examiner's children of code/2_analysis/paper/round2_calcs.py
    (copied below; seed 20261015, the same order of pairs and draws), counted one-sided in the derived direction. The
    two-sided count from the same draws is checked against results/round2/examiner_perm.csv.
Copied code: confirm.py boot_ci and the within-examiner loop of round2_calcs.py (both 2026-10-29); the score file is
read through ados_ffm.data.read_score_columns by column name only, and examiner names are replaced by A/B/C at once,
as in round1_adjustments.load_scores.

Usage (repo root):
  ADOS_CONFIG=$ADOS_ROOT/inputs/analysis.yaml python analysis/onesided_designated_v2.py
Output: <out_dir of the configuration>/paper/results/onesided_v2/designated_onesided.{csv,json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1] / "pairs"          # release layout: the manuscript's analysis code
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402
from ados_ffm.data import read_score_columns  # noqa: E402

SEED_BOOT, N_BOOT = 20260910, 10000          # code/2_analysis/src2/ados_pre/design.py
SEED_EXAM, N_PERM = 20261015, 10000          # code/2_analysis/paper/round2_calcs.py
OUT = C.RESULTS / "onesided_v2"


def bh(p: np.ndarray) -> np.ndarray:
    return stats.false_discovery_control(np.asarray(p, float), method="bh")


def boot_dist(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """confirm.boot_ci without the final percentiles: the bootstrap distribution of Spearman's rho."""
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.full(N_BOOT, np.nan)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        xb, yb = x[idx], y[idx]
        if np.unique(xb).size < 3 or np.unique(yb).size < 3:
            continue
        out[b] = stats.spearmanr(xb, yb).statistic
    return out[np.isfinite(out)]


def spearman(x, y) -> float:
    return float(np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1])


def examiners(pids: set[str]) -> pd.Series:
    df = read_score_columns(["ID", "検査者"], dtype={"ID": str}).rename(columns={"ID": "pid", "検査者": "name"})
    df["pid"] = df["pid"].astype(str).str.strip().str.replace("-", "_", regex=False)
    df = df[df["pid"].isin(pids)]
    code = {name: "ABC"[i] for i, name in enumerate(df["name"].value_counts().index)}
    return df.assign(examiner=df["name"].map(code)).set_index("pid")["examiner"]   # names are dropped here


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    num = json.loads(C.NUMBERS.read_text(encoding="utf-8"))
    prim = num["primary"]
    pts = pd.read_csv(C.OUTPUTS2 / "exp2_speakerfree" / "points.csv", dtype={"participant_id": str})
    rows = []
    for c in prim:
        d = pts[(pts.task == c["task"]) & (pts.feature == c["feature"])]
        x, y = d["x"].to_numpy(float), d["y"].to_numpy(float)
        dist = boot_dist(x, y, SEED_BOOT + sum(ord(ch) for ch in f"SA_{c['task']}_{c['feature']}"))
        lo2, hi2 = np.percentile(dist, [2.5, 97.5])
        if not (np.isclose(lo2, c["ci_lo"], atol=1e-12) and np.isclose(hi2, c["ci_hi"], atol=1e-12)):
            raise SystemExit(f"two-sided interval not reproduced for {c['task']} {c['feature']}: {lo2} {hi2}")
        b5, b95 = np.percentile(dist, [5, 95])
        rows.append({"task": c["task"], "feature": c["feature"], "sign": c["sign"], "n": c["n"], "rho": c["rho"],
                     "ci2_lo": lo2, "ci2_hi": hi2, "bound1": b5 if c["sign"] > 0 else b95,
                     "p_one": c["p_one"], "q_one": c["q"]})
    df = pd.DataFrame(rows)
    if not np.allclose(bh(df["p_one"]), df["q_one"]):
        raise SystemExit("q in numbers.json is not the BH of p_one")

    # q16: designated one-sided, mismatched two-sided
    g = pd.read_csv(C.RESULTS / "round1" / "bh16.csv")
    p16 = []
    for r in g.itertuples():
        if r.matched:
            p16.append(float(df[(df.task == r.task) & (df.feature == r.feature)]["p_one"].iloc[0]))
        else:
            p16.append(float(r.p_two_sided))
    g["p_used"] = p16
    g["q16_mixed"] = bh(np.array(p16))
    df = df.merge(g[g.matched][["task", "feature", "q16_mixed"]], on=["task", "feature"])

    # q_exam: within-examiner permutation, same draws as round2_calcs.py
    cpts = pd.read_csv(C.OUTPUTS2 / "exp2_control_speakerfree" / "points.csv", dtype={"participant_id": str})
    lab = pd.read_csv(C.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str}).set_index("participant_id")
    ex = examiners(set(lab.index))
    sc = lab[["SA"]].join(ex)
    rng = np.random.default_rng(SEED_EXAM)
    ref = pd.read_csv(C.RESULTS / "round2" / "examiner_perm.csv")
    pex1 = {}
    for c in prim:                                    # the order of round2_calcs.py (numbers.json "primary")
        d = cpts[(cpts.task == c["task"]) & (cpts.feature == c["feature"])].set_index("participant_id")[["x"]]
        d = d.join(sc, how="inner")
        x, y, e = d["x"].to_numpy(), d["SA"].to_numpy(), d["examiner"].to_numpy()
        obs = spearman(x, y)
        groups = [np.flatnonzero(e == k) for k in ("A", "B", "C")]
        k2 = k1 = 0
        yp = y.copy()
        for _ in range(N_PERM):
            for gi in groups:
                yp[gi] = y[gi][rng.permutation(len(gi))]
            r = spearman(x, yp)
            k2 += abs(r) >= abs(obs) - 1e-12
            k1 += c["sign"] * r >= c["sign"] * obs - 1e-12
        p2 = (k2 + 1) / (N_PERM + 1)
        want = ref[(ref.task == c["task"]) & (ref.feature == c["feature"])]["p_within_examiner"].iloc[0]
        if not np.isclose(p2, want, atol=1e-12):
            raise SystemExit(f"within-examiner two-sided p not reproduced for {c['task']} {c['feature']}: {p2} vs {want}")
        pex1[(c["task"], c["feature"])] = (k1 + 1) / (N_PERM + 1)
    df["p_exam_one"] = [pex1[(t, f)] for t, f in zip(df.task, df.feature)]
    df["q_exam_one"] = bh(df["p_exam_one"])

    # power of the one-sided test (Fisher's z, as in the Methods): rho = 0.28 with n = 59, and the rho for power 0.80
    se = 1 / np.sqrt(59 - 3)
    power = float(stats.norm.cdf(np.arctanh(0.28) / se - stats.norm.isf(0.05)))
    rho80 = float(np.tanh((stats.norm.isf(0.05) + stats.norm.isf(0.20)) * se))
    df.to_csv(OUT / "designated_onesided.csv", index=False)
    meta = {"rows": df.to_dict(orient="records"), "power_one_sided_rho028_n59": power, "rho_power080_one_sided_n59": rho80,
            "se_fisher_n59": float(se), "q16_mixed_all": g[["task", "feature", "matched", "p_used", "q16_mixed"]].to_dict(orient="records")}
    (OUT / "designated_onesided.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(df.round(4).to_string(index=False))
    print(f"one-sided power for rho 0.28 at n 59: {power:.3f}; rho for power 0.80: {rho80:.3f}")


if __name__ == "__main__":
    main()
