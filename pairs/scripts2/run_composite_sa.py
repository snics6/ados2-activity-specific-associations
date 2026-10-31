#!/usr/bin/env python
"""A unit-weight composite of the five designated cells, against the SA score.

The companion to scripts2/run_ols_sa.py.  That one fits five weights on 59
children, which is what a reader objects to: with five free parameters and one
of the five measures missing for 22 children, the fitted numbers are hard to
defend.  This one estimates nothing.  Each designated cell is turned into a
within-sample percentile, the head turn is flipped so that all five point the
way the frozen design says they should, and a child's score is the mean of
whichever cells that child has.  No weights, no imputation, no model selection.

Percentiles, rather than z-scores, because the rest of the paper is rank-based.

    python -u scripts2/run_composite_sa.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ados_config  # noqa: E402

from run_ols_sa import DESIGNATED5, build  # noqa: E402  (same data path as the OLS)

OUT = ados_config.OUTPUTS2 / "composite_sa"
SEED = 20260922
N_PERM = 10000
N_BOOT = 10000

# The sign the ADOS-2 protocol fixes for each designated cell: +1 if more of the
# measure should go with a higher SA total, -1 if less.
SIGN = {
    "txt_attention_bid_per_min": +1,
    "ges_child_head_turn_z": -1,
    "ges_child_leaning_away_per_min": +1,
    "dyad_silence_frac_all": +1,
}
JA = {
    "txt_attention_bid_per_min": "呼びかけ語の数",
    "ges_child_head_turn_z": "呼びかけ直後の頭の振れ",
    "ges_child_leaning_away_per_min": "子の体を引く",
    "dyad_silence_frac_all": "沈黙の割合",
}
TASK_JA = {3: "共同注意", 4: "実演", 6: "本のストーリーの説明", 7: "自由遊び"}


def oriented_percentile(col: np.ndarray, sign: int) -> np.ndarray:
    """Rank the children who have the value, on 0..1, pointing the designated way."""
    out = np.full(len(col), np.nan)
    seen = ~np.isnan(col)
    if seen.sum() == 0:
        return out
    pct = (stats.rankdata(col[seen]) - 0.5) / seen.sum()
    out[seen] = pct if sign > 0 else 1.0 - pct
    return out


def composite(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the cells a child actually has, and how many that was."""
    have = ~np.isnan(p)
    n = have.sum(axis=1)
    score = np.full(len(p), np.nan)
    ok = n > 0
    score[ok] = np.nanmean(p[ok], axis=1)
    return score, n


def evaluate(score: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    """rho, a one-sided permutation p in the designated direction, and a bootstrap CI."""
    m = ~np.isnan(score)
    s, yy = score[m], y[m]
    rho = float(stats.spearmanr(s, yy).statistic)
    null = np.array([stats.spearmanr(s, rng.permutation(yy)).statistic for _ in range(N_PERM)])
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(s), len(s))
        if len(np.unique(yy[i])) < 3:
            continue
        boot.append(stats.spearmanr(s[i], yy[i]).statistic)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": int(m.sum()),
        "rho": round(rho, 4),
        "p_perm_onesided": round(float((null >= rho).mean()), 5),
        "perm_null_p95": round(float(np.percentile(null, 95)), 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x, y = build()
    yv = y.to_numpy(dtype=float)
    pids = np.asarray(y.index)

    cells = [(f"{name}__task{t:02d}", name, t) for name, t in DESIGNATED5]
    raw = np.column_stack([x[c].to_numpy(dtype=float) for c, _n, _t in cells])
    pct = np.column_stack([oriented_percentile(raw[:, j], SIGN[n]) for j, (_c, n, _t) in enumerate(cells)])

    score, ncell = composite(pct)
    no_head = [j for j, (_c, n, _t) in enumerate(cells) if n != "ges_child_head_turn_z"]
    score4, ncell4 = composite(pct[:, no_head])

    rng = np.random.default_rng(SEED)
    rows = []

    def add(label: str, s: np.ndarray, note: str = "") -> None:
        r = evaluate(s, yv, rng)
        r["model"] = label
        r["note"] = note
        rows.append(r)

    add("事前指定5セルの合成得点", score, "主たる解析．全59名")
    add("同上・4セル以上ある人だけ", np.where(ncell >= 4, score, np.nan), "欠測の多い人を除いた頑健性")
    add("同上・5セルすべて揃う人だけ", np.where(ncell == 5, score, np.nan), "補完も平均もしていない")
    add("頭の振れを外した4セルの合成得点", score4, "頭の振れの欠測を避けた版")
    for j, (c, n, t) in enumerate(cells):
        add(f"（参考）単独：{JA[n]}×{TASK_JA[t]}", pct[:, j], "1セルだけ")

    # Is the missingness itself telling us something?  If children with a higher
    # SA total lost more cells, the composite would be reading the sensing
    # failures rather than the behaviour.
    miss = [{
        "変数": f"{JA[n]}×{TASK_JA[t]}",
        "観測": int((~np.isnan(raw[:, j])).sum()),
        "観測のSA中央値": float(np.median(yv[~np.isnan(raw[:, j])])),
        "欠測": int(np.isnan(raw[:, j]).sum()),
        "欠測のSA中央値": (float(np.median(yv[np.isnan(raw[:, j])])) if np.isnan(raw[:, j]).any() else None),
        "p(Mann-Whitney)": (round(float(stats.mannwhitneyu(yv[~np.isnan(raw[:, j])], yv[np.isnan(raw[:, j])]).pvalue), 4)
                            if np.isnan(raw[:, j]).any() else None),
    } for j, (_c, n, t) in enumerate(cells)]
    rho_n, p_n = stats.spearmanr(ncell, yv)

    pd.DataFrame(rows)[["model", "n", "rho", "ci_lo", "ci_hi", "p_perm_onesided",
                        "perm_null_p95", "note"]].to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(miss).to_csv(OUT / "missingness.csv", index=False)
    pd.DataFrame({"participant_id": pids, "SA": yv, "合成得点": np.round(score, 4),
                  "使えたセル数": ncell, "合成得点(頭の振れ抜き)": np.round(score4, 4),
                  **{f"百分位_{JA[n]}×{TASK_JA[t]}": np.round(pct[:, j], 4)
                     for j, (_c, n, t) in enumerate(cells)}}).to_csv(
        OUT / "per_participant.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(
        {"seed": SEED, "n_perm": N_PERM, "n_boot": N_BOOT, "models": rows,
         "missingness": miss, "cells_vs_SA": {"rho": round(float(rho_n), 4), "p": round(float(p_n), 4)},
         "cells_per_child": {int(k): int(v) for k, v in
                             zip(*np.unique(ncell, return_counts=True))}},
        ensure_ascii=False, indent=1), encoding="utf-8")

    for r in rows:
        print("%-34s n=%2d  rho=%+.3f [%+.3f, %+.3f]  p=%.4f" %
              (r["model"], r["n"], r["rho"], r["ci_lo"], r["ci_hi"], r["p_perm_onesided"]))
    print("使えたセル数と SA の相関 rho=%+.3f (p=%.3f)" % (rho_n, p_n))
    print("書き出し先:", OUT)


if __name__ == "__main__":
    main()
