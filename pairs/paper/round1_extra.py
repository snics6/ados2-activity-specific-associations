#!/usr/bin/env python3
"""査読ラウンド1の確定リスト K1・K4 の計算．

- K1 4×4 の16組を1つの族として Benjamini–Hochberg 補正した q（本文 4.4 節で30組の族と並べる）．
     p は outputs2/exp2_control_speakerfree/cells.csv の両側の並べ替え p（表2・S5 と同じ値）．
- K4 課題間の一致 ICC(3,1)（課題ごとに順位にしてから計算．4課題すべてに値のある子どもだけ）の 95% 区間．
     子どもを復元抽出して計算し直す百分位区間（1万回，種 20261014）．定義は
     scripts2/report_feature_task_similarity.py の icc31_on_ranks と同じで，点推定が表1の値と一致することを確かめる．
- 図4（調整した相関の図）のための，年齢と課題の長さを同時に統制した偏順位相関の 95% 区間．点推定は numbers.json の
     rho_both と同じ手順（paper/collect_numbers.py）で，一致を確かめる．区間はほかの値を変えないよう別の乱数の系列（種 20261015）で求める．

    python paper/round1_extra.py

出力：results/round1/bh16.csv，results/round1/icc_ci.csv，results/round1/partial_age_dur.csv（結果.md に追記はしない）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402
OUT = C.RESULTS / "round1"
SEED, NBOOT = 20261014, 10000
TASKS = (3, 4, 6, 7)


def icc31_on_ranks(a: np.ndarray) -> float:
    a = pd.DataFrame(a).rank(axis=0).to_numpy(dtype=float)
    n, k = a.shape
    grand = a.mean()
    ms_rows = k * ((a.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    ms_cols = n * ((a.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    ss_tot = ((a - grand) ** 2).sum()
    ss_err = ss_tot - ms_rows * (n - 1) - ms_cols * (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    if ms_err <= 0:
        return float("nan")
    return float((ms_rows - ms_err) / (ms_rows + (k - 1) * ms_err))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    num = json.loads(C.NUMBERS.read_text(encoding="utf-8"))

    cells = pd.read_csv(C.OUTPUTS2 / "exp2_control_speakerfree/cells.csv")
    assert len(cells) == 16
    cells["q_bh16"] = false_discovery_control(cells["p_two_sided"].to_numpy(), method="bh")
    cells[["feature", "task", "task_ja", "matched", "n", "rho", "p_two_sided", "q_bh16"]].to_csv(OUT / "bh16.csv", index=False)
    d = cells[cells["matched"]]
    print("16組の族：指定5組の q は %.3f〜%.3f，0.05 未満は %d 組（16組全体で %d 組）"
          % (d.q_bh16.min(), d.q_bh16.max(), (d.q_bh16 < 0.05).sum(), (cells.q_bh16 < 0.05).sum()))

    pts = pd.read_csv(C.OUTPUTS2 / "exp2_control_speakerfree/points.csv", dtype={"participant_id": str})
    ref = {s["feature"]: s["icc"] for s in num["similarity"]}
    rng = np.random.default_rng(SEED)
    rows = []
    for feat, icc_ref in ref.items():
        m = pts[pts.feature == feat].pivot_table(index="participant_id", columns="task", values="x")
        m = m.reindex(columns=list(TASKS)).dropna()
        a = m.to_numpy(dtype=float)
        icc = icc31_on_ranks(a)
        if abs(icc - icc_ref) > 1e-9:
            raise SystemExit(f"{feat}: ICC {icc} が表1の {icc_ref} と合わない")
        n = len(a)
        boots = [icc31_on_ranks(a[rng.integers(0, n, n)]) for _ in range(NBOOT)]
        boots = np.array([b for b in boots if np.isfinite(b)])
        rows.append({"feature": feat, "n_complete": n, "icc": icc, "ci_lo": float(np.percentile(boots, 2.5)),
                     "ci_hi": float(np.percentile(boots, 97.5)), "n_boot_finite": len(boots)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "icc_ci.csv", index=False)
    print(res.round(3).to_string(index=False))

    # 年齢と課題の長さを同時に統制した偏順位相関とその区間（図4）
    from scipy.stats import rankdata
    lab = pd.read_csv(C.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str}).set_index("participant_id")
    dur = pd.read_csv(C.OUTPUTS2 / "task_durations.csv", dtype={"participant_id": str})
    dur["participant_id"] = dur["participant_id"].str.replace("-", "_", regex=False)
    dsum = dur.groupby(["participant_id", "task_id"])["duration_sec"].sum()
    prim = pd.read_csv(C.OUTPUTS2 / "exp2_speakerfree/points.csv", dtype={"participant_id": str})
    ja2id = {"共同注意": 3, "実演": 4, "本のストーリーの説明": 6, "自由遊び": 7}
    prim["task"] = prim["task_ja"].map(ja2id)

    def part(x, y, *ctrl):
        Z = np.column_stack([rankdata(c) for c in ctrl] + [np.ones(len(x))])
        r = lambda a: a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
        return float(np.corrcoef(r(rankdata(x)), r(rankdata(y)))[0, 1])

    rng2 = np.random.default_rng(SEED + 1)
    out = []
    for c in num["primary"]:
        t, f = int(c["task"]), c["feature"]
        d = prim[(prim.task == t) & (prim.feature == f)]
        a = d["participant_id"].map(lab["age_days"]).to_numpy(dtype=float)
        u = np.array([dsum.get((pid, t), np.nan) for pid in d["participant_id"]], dtype=float)
        ok = ~np.isnan(a) & ~np.isnan(u)
        x, y, a, u = d["x"].to_numpy(float)[ok], d["y"].to_numpy(float)[ok], a[ok], u[ok]
        r = part(x, y, a, u)
        if abs(r - c["rho_both"]) > 1e-9:
            raise SystemExit(f"{t} {f}: {r} が numbers.json の rho_both {c['rho_both']} と合わない")
        n = len(x)
        bs = [part(x[i], y[i], a[i], u[i]) for i in (rng2.integers(0, n, n) for _ in range(NBOOT))]
        bs = np.array([b for b in bs if np.isfinite(b)])
        out.append({"task": t, "feature": f, "n": n, "rho_age_dur": r,
                    "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5))})
    pd.DataFrame(out).to_csv(OUT / "partial_age_dur.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
